"""Unit and integration tests for Markov-Grounding-DINO (Route 3 + Route 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder, compute_layer_dynamics
from src.markov_decoder.losses import AMCDecoderLoss
from src.markov_temporal.visibility_hmm import MultiTrackHMMManager, VisibilityConditionedHMM
from src.pomdp_router.router import ActionType, POMDPActiveRouter
from src.utils.datasets import YoloDetectionDataset


def _make_synthetic_trajectory(
    bsz: int = 2,
    num_layers: int = 6,
    num_queries: int = 32,
    text_len: int = 12,
    d_model: int = 256,
) -> DecoderTrajectory:
    torch.manual_seed(0)
    init_ref = torch.rand(bsz, num_queries, 4).clamp(0.05, 0.95)
    init_ref[..., 2:] = init_ref[..., 2:].clamp(0.02, 0.4)

    # Simulate progressive box refinement across 6 layers
    layer_boxes = []
    cur = init_ref
    for l in range(num_layers):
        cur = (cur + 0.02 * torch.randn_like(cur) / (l + 1)).clamp(0.02, 0.98)
        layer_boxes.append(cur)
    layer_boxes_t = torch.stack(layer_boxes, dim=1)

    layer_logits = torch.randn(bsz, num_layers, num_queries, text_len)
    layer_hidden = torch.randn(bsz, num_layers, num_queries, d_model)
    token_mask = torch.ones(bsz, text_len, dtype=torch.bool)
    token_mask[:, -2:] = False

    return DecoderTrajectory(
        layer_logits=layer_logits,
        layer_boxes=layer_boxes_t,
        layer_hidden_states=layer_hidden,
        init_reference_points=init_ref,
        text_token_mask=token_mask,
    )


def test_amc_decoder_halting_observability_and_param_budget() -> None:
    traj = _make_synthetic_trajectory(bsz=2, num_layers=6, num_queries=32, text_len=12, d_model=256)
    amc = AMCDecoder(d_model=256, hidden_dim=64, enable_transient_refiner=True, refiner_hidden_dim=128)

    trainable_params = sum(p.numel() for p in amc.parameters() if p.requires_grad)
    assert trainable_params < 500_000, f"Expected lightweight < 0.5M params, got {trainable_params}"

    out = amc(traj)
    assert out.final_boxes.shape == (2, 32, 4)
    assert out.final_logits.shape == (2, 32, 12)
    assert out.observability.shape == (2, 32)
    assert out.halting_dist.shape == (2, 6, 32)
    assert out.dynamics_features.shape == (2, 6, 32, 6)

    # Halting distribution must sum to 1 across decoder layers
    halting_sums = out.halting_dist.sum(dim=1)
    assert torch.allclose(halting_sums, torch.ones_like(halting_sums), atol=1e-5)

    # Observability strictly in (0, 1) and expected exit layer in [1, 6]
    assert (out.observability > 0.0).all() and (out.observability < 1.0).all()
    assert (out.expected_exit_layer >= 1.0 - 1e-4).all() and (out.expected_exit_layer <= 6.0 + 1e-4).all()


def test_amc_decoder_loss_and_gradient_flow() -> None:
    traj = _make_synthetic_trajectory(bsz=2, num_layers=6, num_queries=32, text_len=12, d_model=256)
    amc = AMCDecoder(d_model=256, hidden_dim=64, enable_transient_refiner=True, refiner_hidden_dim=128)
    criterion = AMCDecoderLoss(ponder_lambda_prior=0.45, ponder_beta=0.05)

    gt_boxes = [
        torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.3, 0.05, 0.05]], dtype=torch.float32),
        torch.tensor([[0.7, 0.6, 0.15, 0.25]], dtype=torch.float32),
    ]

    out = amc(traj)
    losses = criterion(out, traj, gt_boxes)
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()

    gate_grads = [p.grad for p in amc.gate.parameters() if p.grad is not None]
    refiner_grads = [p.grad for p in amc.refiner.parameters() if p.grad is not None]
    assert len(gate_grads) > 0 and any(g.abs().sum().item() > 0 for g in gate_grads)
    assert len(refiner_grads) > 0 and any(g.abs().sum().item() > 0 for g in refiner_grads)


    # Also verify AMP autocast safety (simulates Colab T4 FP16 training loop)
    amc.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_amp = amc(traj)
        losses_amp = criterion(out_amp, traj, gt_boxes)
    assert torch.isfinite(losses_amp["total_loss"])
    losses_amp["total_loss"].backward()


def test_visibility_conditioned_hmm_occlusion_resilience() -> None:
    hmm = VisibilityConditionedHMM(
        eps_10=0.02,
        eps_01=0.02,
        init_present_prior=0.5,
        unobservable_entropy_threshold=0.62,
    )

    # 3 clear frames where helmet is clearly present (O_t = 0.95, V_t = 0.95)
    belief = 0.5
    for _ in range(3):
        belief, ent, label = hmm.update(belief, obs_prob=0.95, observability=0.95)
    assert label == "Present"
    assert belief > 0.95

    # Now 3 heavily occluded frames where raw detector erroneously outputs O_t = 0.05,
    # but Route 3 signals low observability V_t = 0.05.
    for _ in range(3):
        belief, ent, label = hmm.update(belief, obs_prob=0.05, observability=0.05)
    assert label == "Present", "HMM should resist noisy occluded frames when V_t is low"
    assert belief > 0.80

    # Prolonged total occlusion (40 frames without observation) -> belief decays to Unobservable
    for _ in range(40):
        belief, ent, label = hmm.predict_only(belief)
    assert label == "Unobservable"
    assert ent >= 0.62


def test_multi_track_hmm_manager_and_secondary_fusion() -> None:
    mgr = MultiTrackHMMManager(VisibilityConditionedHMM(), iou_threshold=0.3)

    # Frame 1: two people detected
    boxes_f1 = np.array([[10, 10, 110, 210], [300, 50, 340, 120]], dtype=np.float32)
    tracks = mgr.step(boxes_f1, obs_probs=np.array([0.92, 0.52]), observabilities=np.array([0.92, 0.20]))
    assert len(tracks) == 2
    assert tracks[0].state_label == "Present"
    assert tracks[1].state_label == "Unobservable"

    # Secondary Active Zoom-in observation resolves uncertain track 2
    resolved = mgr.incorporate_secondary_observation(tracks[1].track_id, obs_prob=0.94, observability=0.88)
    assert resolved.state_label == "Present"
    assert resolved.belief_present > 0.85


def test_pomdp_active_router_decisions() -> None:
    router = POMDPActiveRouter(
        cost_accept=0.0,
        cost_zoom_in=0.12,
        cost_vlm_verify=0.35,
        eig_weight=1.0,
        small_area_threshold=0.015,
    )

    # 1. Confident target -> Accept
    d_accept = router.decide(belief_present=0.97, observability=0.95, norm_box_area=0.05)
    assert d_accept.action == ActionType.ACCEPT

    # 2. Uncertain distant small target -> Active Zoom-in
    d_zoom = router.decide(belief_present=0.52, observability=0.20, norm_box_area=0.004)
    assert d_zoom.action == ActionType.ACTIVE_ZOOM_IN

    # 3. Uncertain large occluded target -> VLM Verify
    d_vlm = router.decide(belief_present=0.50, observability=0.15, norm_box_area=0.15)
    assert d_vlm.action == ActionType.VLM_VERIFY

    # Crop bounds safety check
    crop = router.compute_zoom_crop_box((5, 5, 25, 35), image_width=1280, image_height=720)
    assert crop[0] >= 0 and crop[1] >= 0 and crop[2] <= 1280 and crop[3] <= 720
    assert crop[2] > crop[0] and crop[3] > crop[1]


def test_real_mm_grounding_dino_6layer_extractor_integration() -> None:
    """Verify LLMDetBackboneExtractor works directly with HuggingFace MMGroundingDinoForObjectDetection."""
    from transformers import MMGroundingDinoConfig, MMGroundingDinoForObjectDetection

    tiny_cfg = MMGroundingDinoConfig(
        backbone_config={
            "model_type": "swin",
            "image_size": 128,
            "patch_size": 4,
            "embed_dim": 16,
            "depths": [1, 1, 1, 1],
            "num_heads": [1, 2, 4, 8],
            "window_size": 4,
            "out_indices": [2, 3, 4],
        },
        text_config={
            "model_type": "bert",
            "vocab_size": 100,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
        },
        d_model=32,
        encoder_layers=1,
        decoder_layers=6,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_queries=16,
        num_feature_levels=4,
        max_text_len=16,
    )
    model = MMGroundingDinoForObjectDetection(tiny_cfg)
    extractor = LLMDetBackboneExtractor(model=model, processor=None, freeze=True)

    # Confirm all base weights are frozen
    assert all(not p.requires_grad for p in extractor.parameters())

    pixel_values = torch.randn(1, 3, 128, 128)
    input_ids = torch.randint(1, 50, (1, 10))
    attention_mask = torch.ones(1, 10, dtype=torch.long)

    traj = extractor(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
    assert traj.layer_logits.shape == (1, 6, 16, 16)
    assert traj.text_token_mask.shape == (1, 16)
    assert traj.layer_boxes.shape == (1, 6, 16, 4)
    assert traj.layer_hidden_states.shape == (1, 6, 16, 32)

    # Feed real 6-layer trajectory (with -inf padded token columns!) into both AMCDecoder and UniversalAMCDecoder
    amc = AMCDecoder(d_model=32, hidden_dim=32, enable_transient_refiner=True, refiner_hidden_dim=32)
    amc_out = amc(traj)
    assert amc_out.final_boxes.shape == (1, 16, 4)
    assert amc_out.observability.shape == (1, 16)

    from src.markov_decoder.universal_amc import UniversalAMCDecoder
    u_amc = UniversalAMCDecoder(hidden_dim=32)
    u_out = u_amc(traj)
    assert torch.isfinite(u_out.final_logits).all(), "UniversalAMCDecoder produced NaN/Inf on real -inf padded logits!"
    assert torch.isfinite(u_out.final_boxes).all()
    assert torch.isfinite(u_out.objectness_Q).all()
    assert torch.isfinite(u_out.evidence_weight_W).all()


def test_openvision_construction_ppe_dataset_loader() -> None:
    root = Path("D:/openvision/data/construction_ppe/raw/construction-ppe")
    if not root.exists():
        return
    ds = YoloDetectionDataset(root, split="val", max_samples=5)
    assert len(ds) == 5
    sample = ds[0]
    assert sample.image.mode == "RGB"
    assert sample.boxes_cxcywh.ndim == 2 and sample.boxes_cxcywh.shape[1] == 4
    assert len(sample.class_names) == 12


def test_phase1_cached_trajectory_collate_and_auroc() -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from phase1_train_amc_decoder import (
        CachedSampleTrajectory,
        collate_cached_batch,
        compute_binary_auroc,
        evaluate_amc_on_val_cache,
    )

    auroc = compute_binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert abs(auroc - 1.0) < 1e-6

    items = [
        CachedSampleTrajectory(
            layer_logits=torch.randn(6, 16, 8, dtype=torch.float16),
            layer_boxes=torch.rand(6, 16, 4, dtype=torch.float16).clamp(0.05, 0.95),
            layer_hidden_states=torch.randn(6, 16, 32, dtype=torch.float16),
            init_reference_points=torch.rand(16, 4, dtype=torch.float16).clamp(0.05, 0.95),
            text_token_mask=torch.ones(8, dtype=torch.bool),
            gt_boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32),
        )
        for _ in range(3)
    ]
    traj, gt_list = collate_cached_batch(items, device="cpu")
    assert traj.layer_logits.shape == (3, 6, 16, 8)
    assert len(gt_list) == 3

    amc = AMCDecoder(d_model=32, hidden_dim=32, enable_transient_refiner=True, refiner_hidden_dim=32)
    criterion = AMCDecoderLoss()
    metrics = evaluate_amc_on_val_cache(amc, items, criterion, batch_size=2, device="cpu", score_threshold=0.01)
    assert "auroc_observability_V" in metrics and np.isfinite(metrics["val_total_loss"])


def test_focal_calibration_phrase_matching_and_coco_ap() -> None:
    import sys

    from src.markov_temporal.visibility_hmm import calibrate_focal_score

    # Center threshold maps strictly to 0.50; >0.30 maps >0.50; <0.30 maps <0.50
    assert abs(calibrate_focal_score(0.30, center_threshold=0.30) - 0.50) < 1e-6
    assert calibrate_focal_score(0.45, center_threshold=0.30) > 0.80
    assert calibrate_focal_score(0.22, center_threshold=0.30) < 0.30

    # Verify phrase boundary matching distinguishes 'helmet' from 'no_helmet'
    class DummyTokenizer:
        cls_token_id = 101
        sep_token_id = 102
        vocab = {"helmet": 10, "no": 20, ".": 1012}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self.vocab[w] for w in text.split()]

    # Sequence: [CLS] no helmet . helmet . [SEP]
    input_ids = torch.tensor([[101, 20, 10, 1012, 10, 1012, 102]], dtype=torch.long)
    # Give high logit (+4.0) to standalone 'helmet' at index 4, low (-4.0) to 'no helmet' at indices 1,2
    logits = torch.full((2, 7), -4.0)
    logits[:, 4] = 4.0
    probs = LLMDetBackboneExtractor.aggregate_phrase_scores(
        logits, input_ids, DummyTokenizer(), ["helmet", "no_helmet"]
    )
    assert probs.shape == (2, 2)
    assert (probs[:, 0] > 0.95).all(), "'helmet' must match standalone span, not 'no helmet'"
    assert (probs[:, 1] < 0.05).all(), "'no_helmet' must match 'no helmet' span"

    # Verify COCO 101-point AP evaluator
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_ablation_map import DetEntry, GTEntry, compute_coco_ap_for_class

    gts = {0: [GTEntry(box_xyxy=np.array([0.1, 0.1, 0.3, 0.3]), area=0.04)]}
    dets = [DetEntry(image_idx=0, score=0.9, box_xyxy=np.array([0.1, 0.1, 0.3, 0.3]))]
    ap = compute_coco_ap_for_class(dets, gts, iou_thr=0.5)
    assert ap is not None and abs(ap - 1.0) < 1e-6


def test_open_vocab_semantic_calibrator_and_focal_loss() -> None:
    """Verify zero-init startup, parameter budget, and semantic disambiguation gradient flow."""
    traj_base = _make_synthetic_trajectory(bsz=2, num_layers=6, num_queries=24, text_len=16, d_model=64)
    enc_text = torch.randn(2, 10, 64)  # T_enc < T_logits (simulates max_text_len padding)
    traj = DecoderTrajectory(
        layer_logits=traj_base.layer_logits,
        layer_boxes=traj_base.layer_boxes,
        layer_hidden_states=traj_base.layer_hidden_states,
        init_reference_points=traj_base.init_reference_points,
        text_token_mask=traj_base.text_token_mask,
        encoder_text_hidden_state=enc_text,
    )

    amc_plain = AMCDecoder(d_model=64, hidden_dim=32, refiner_hidden_dim=64, enable_semantic_calibrator=False)
    amc_sem = AMCDecoder(d_model=64, hidden_dim=32, refiner_hidden_dim=64, enable_semantic_calibrator=True)
    # Copy shared gate weights so halting expectation matches at step 0
    amc_sem.gate.load_state_dict(amc_plain.gate.state_dict())

    out_plain = amc_plain(traj)
    out_sem = amc_sem(traj)
    # Because semantic_query_net[-1] is zero-initialized, step-0 logits must match identically
    assert torch.allclose(out_plain.final_logits, out_sem.final_logits, atol=1e-6)

    # Full 256-D parameter budget must stay < 0.20M (< 0.12% of 172M frozen backbone)
    amc_256 = AMCDecoder(d_model=256, hidden_dim=64, refiner_hidden_dim=128, enable_semantic_calibrator=True)
    params_256 = sum(p.numel() for p in amc_256.parameters() if p.requires_grad)
    assert params_256 < 200_000, f"Expected < 200k trainable params, got {params_256}"

    criterion = AMCDecoderLoss(cls_loss_weight=2.0)
    gt_boxes = [
        torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]], dtype=torch.float32),
        torch.tensor([[0.6, 0.6, 0.2, 0.2]], dtype=torch.float32),
    ]
    gt_tok_masks = [
        torch.tensor(
            [[0, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        ),
        torch.tensor([[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32),
    ]
    eval_tok_masks = [
        torch.tensor([False, True, False, True, False, True, False, False, False, False]),
        torch.tensor([False, True, False, True, False, True, False, False, False, False]),
    ]

    losses = criterion(
        out_sem,
        traj,
        gt_boxes,
        gt_token_masks_list=gt_tok_masks,
        eval_token_mask_list=eval_tok_masks,
    )
    assert torch.isfinite(losses["total_loss"]) and float(losses["loss_cls"].item()) > 0.0
    losses["total_loss"].backward()
    sem_grad = amc_sem.refiner.semantic_query_net[-1].weight.grad
    assert sem_grad is not None and float(sem_grad.abs().sum().item()) > 0.0


def test_coco_odinw_hardhatworkers_dataset_loader() -> None:
    """Verify CocoDetectionDataset and resolve_odinw_split_annotation on synthetic ODinW layout."""
    import json
    import tempfile
    from PIL import Image
    from src.utils.datasets import CocoDetectionDataset, resolve_odinw_split_annotation

    with tempfile.TemporaryDirectory() as tmp:
        raw_valid = Path(tmp) / "HardHatWorkers" / "raw" / "valid"
        raw_valid.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 480), color=(120, 130, 140)).save(raw_valid / "worker_001.jpg")

        coco_json = {
            "images": [{"id": 10, "file_name": "worker_001.jpg", "width": 640, "height": 480}],
            "categories": [
                {"id": 0, "name": "workers"},
                {"id": 1, "name": "head"},
                {"id": 2, "name": "helmet"},
                {"id": 3, "name": "person"},
            ],
            "annotations": [
                {"id": 1, "image_id": 10, "category_id": 2, "bbox": [160, 60, 64, 48], "iscrowd": 0},
                {"id": 2, "image_id": 10, "category_id": 1, "bbox": [320, 120, 64, 48], "iscrowd": 0},
            ],
        }
        ann_path = raw_valid / "annotations_without_background.json"
        ann_path.write_text(json.dumps(coco_json), encoding="utf-8")

        found = resolve_odinw_split_annotation(tmp, "valid")
        assert found == ann_path

        ds = CocoDetectionDataset(found, class_names_override=["head", "helmet", "person"])
        assert len(ds) == 1
        assert ds.class_names == ["head", "helmet", "person"]
        sample = ds[0]
        assert sample.class_ids.tolist() == [1, 0]  # helmet -> 1, head -> 0
        assert sample.boxes_cxcywh.shape == (2, 4)
        assert (sample.boxes_cxcywh >= 0.0).all() and (sample.boxes_cxcywh <= 1.0).all()


def test_side_by_side_video_composer_and_flicker_monitor() -> None:
    """Verify 1920x648 H.264-safe dual-panel composition, dashed occlusion rendering, and video export."""
    import tempfile
    import cv2
    from scripts.render_side_by_side_videos import (
        BaselineFlickerMonitor,
        compose_comparison_frame,
        render_left_baseline_panel,
        render_right_markov_panel,
        transcode_to_h264_if_available,
    )
    from src.markov_temporal.visibility_hmm import TrackBeliefState

    mon = BaselineFlickerMonitor()
    box = np.array([[100.0, 80.0, 140.0, 125.0]], dtype=np.float32)
    mon.step(box, ["HELMET"])
    mon.step(box + 6.0, ["NO HELMET"])  # Small motion + flip
    flips, rate = mon.step(box + 10.0, ["HELMET"])  # Flip back
    assert flips == 2 and abs(rate - 1.0) < 1e-6

    frame_bgr = np.full((720, 1280, 3), 110, dtype=np.uint8)
    left = render_left_baseline_panel(frame_bgr, box, ["NO HELMET"], np.array([0.34], dtype=np.float32))
    tracks = [
        TrackBeliefState(
            track_id=1,
            box_xyxy=np.array([100.0, 80.0, 140.0, 125.0], dtype=np.float32),
            belief_present=0.95,
            last_observability=0.84,
            state_label="Present",
            age_since_seen=0,
            total_frames=5,
        ),
        TrackBeliefState(
            track_id=2,
            box_xyxy=np.array([420.0, 150.0, 470.0, 210.0], dtype=np.float32),
            belief_present=0.53,
            last_observability=0.09,
            state_label="Unobservable",
            age_since_seen=2,
            total_frames=6,
        ),
    ]
    right = render_right_markov_panel(frame_bgr, tracks, zoom_crops=[(600, 200, 820, 420)], vlm_track_ids={2})
    composed = compose_comparison_frame(
        left,
        right,
        video_name="05_backview_doorway_occlusion_12s.mp4",
        timestamp_sec=4.2,
        left_stats={"num_boxes": 1, "flips": 2, "flicker_rate": 0.4},
        right_stats={"num_tracks": 2, "committed_flips": 0, "committed_rate": 0.0, "tristate_rate": 0.05, "total_zooms": 3},
    )
    assert composed.shape == (648, 1920, 3)

    with tempfile.TemporaryDirectory() as td:
        raw_p = Path(td) / "_raw.mp4"
        fin_p = Path(td) / "compare_out.mp4"
        vw = cv2.VideoWriter(str(raw_p), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1920, 648))
        vw.write(composed)
        vw.write(composed)
        vw.release()
        transcode_to_h264_if_available(raw_p, fin_p)
        assert fin_p.is_file() and fin_p.stat().st_size > 0


def test_universal_amc_scale_invariance_and_orthogonal_QW() -> None:
    """Verify category-agnostic UniversalAMCDecoder (<25K params), Q_i scale blindness, and W_i occlusion loss."""
    from src.markov_decoder.universal_amc import UniversalAMCDecoder, UniversalAMCLoss

    u_amc = UniversalAMCDecoder(hidden_dim=48, sigma_grid=0.012)
    n_params = sum(p.numel() for p in u_amc.parameters() if p.requires_grad)
    assert n_params < 25_000, f"Expected ultra-compact <25K universal params, got {n_params}"

    # Construct two trajectories with zero step jitter: query 0 is tiny (0.015x0.015), query 1 is large (0.30x0.30)
    boxes = torch.zeros((1, 6, 2, 4), dtype=torch.float32)
    boxes[:, :, 0, :] = torch.tensor([0.20, 0.20, 0.015, 0.015])
    boxes[:, :, 1, :] = torch.tensor([0.70, 0.70, 0.300, 0.300])
    init_ref = boxes[:, 0].clone()
    logits = torch.full((1, 6, 2, 6), -3.0)
    logits[:, :, :, 1] = 2.0
    mask = torch.ones((1, 6), dtype=torch.bool)

    traj = DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=None,
        init_reference_points=init_ref,
        text_token_mask=mask,
    )
    out = u_amc(traj)
    # Because Q_i excludes log_footprint and uses NWD, stationary tiny and large objects have identical Q_i!
    assert torch.allclose(out.objectness_Q[0, 0], out.objectness_Q[0, 1], atol=1e-5)

    criterion = UniversalAMCLoss(sigma_grid=0.012, occlusion_prob=1.0)
    u_amc.train()
    out_tr = u_amc(traj)
    gt_boxes = [torch.tensor([[0.20, 0.20, 0.015, 0.015], [0.70, 0.70, 0.30, 0.30]])]
    gt_tok = [torch.tensor([[0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=torch.float32)]
    ev_tok = [torch.tensor([False, True, True, True, False, False])]
    losses = criterion(u_amc, out_tr, traj, gt_boxes, gt_token_masks_list=gt_tok, eval_token_mask_list=ev_tok)
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()
    assert u_amc.raw_beta_Q.grad is not None


def test_universal_open_vocab_continuous_log_odds_tracker() -> None:
    """Verify arbitrary open-vocab tracking, distant small target voting, Visual Re-ID, and occlusion hold."""
    from src.markov_temporal.universal_tracker import UniversalOpenVocabTracker

    prompts = ["dog", "frisbee", "backpack", "car"]
    tracker = UniversalOpenVocabTracker(class_names=prompts, tau_mem_sec=2.5, max_zooms_per_track=1)

    emb_dog = np.zeros((256,), dtype=np.float32)
    emb_dog[0] = 1.0

    # Distant 14x14 target ('frisbee' idx=1) moving 12px/frame with moderate evidence W=0.42
    for step_i in range(4):
        bx = np.array([[100.0 + step_i * 12.0, 150.0, 114.0 + step_i * 12.0, 164.0]], dtype=np.float32)
        probs = np.array([[0.04, 0.42, 0.03, 0.02]], dtype=np.float32)
        trs = tracker.step(
            boxes_xyxy=bx,
            class_probs=probs,
            objectness_Q=np.array([0.85], dtype=np.float32),
            evidence_W=np.array([0.42], dtype=np.float32),
            query_embeddings=emb_dog[None, :],
            dt_sec=0.125,
        )
        assert len(trs) == 1 and trs[0].track_id == 1
        assert trs[0].category_label == "frisbee"
        assert not trs[0].is_occluded_coasting

    assert trs[0].confidence > 0.88

    # Frame 5: Heavily occluded noisy glimpse (wrong class 'backpack'=0.30, but very low W=0.06)
    bx_occ = np.array([[148.0, 150.0, 162.0, 164.0]], dtype=np.float32)
    probs_noisy = np.array([[0.05, 0.12, 0.30, 0.05]], dtype=np.float32)
    trs_noisy = tracker.step(
        boxes_xyxy=bx_occ,
        class_probs=probs_noisy,
        objectness_Q=np.array([0.60], dtype=np.float32),
        evidence_W=np.array([0.06], dtype=np.float32),
        query_embeddings=emb_dog[None, :],
        dt_sec=0.125,
    )
    assert trs_noisy[0].category_label == "frisbee", "Low W_t must protect accumulated log-odds from occlusion noise"

    # Frame 6: Total occlusion (0 detections) -> smooth coasting
    trs_coast = tracker.step(
        boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
        class_probs=np.zeros((0, 4), dtype=np.float32),
        objectness_Q=np.zeros((0,), dtype=np.float32),
        evidence_W=np.zeros((0,), dtype=np.float32),
        dt_sec=0.125,
    )
    assert len(trs_coast) == 1 and trs_coast[0].is_occluded_coasting and trs_coast[0].category_label == "frisbee"


def test_route1_markov_active_wbf_consensus_and_rois() -> None:
    """Verify 6-layer Markov divergence Macro-ROI selection and coverage-normalized Bayesian WBF."""
    from src.active_perception.markov_tta_wbf import (
        ViewDetection,
        cross_view_bayesian_wbf,
        select_markov_macro_rois,
    )

    # 1. Uncertain small cluster in top-left quadrant -> must select a Macro-ROI covering top-left
    layer_boxes = torch.zeros((6, 20, 4), dtype=torch.float32)
    layer_boxes[:, :, :] = torch.tensor([0.20, 0.22, 0.04, 0.04])
    layer_boxes[3, :10, :2] += 0.03  # Layer-4 -> Layer-6 spatial jitter on top-left cluster
    phrase_probs = torch.full((20, 3), 0.01)
    phrase_probs[:10, 0] = 0.25  # Uncertain non-background cluster

    rois = select_markov_macro_rois(layer_boxes, phrase_probs, max_rois=2, roi_frac=0.54, min_cluster_energy=0.65)
    assert len(rois) >= 1
    rx1, ry1, rx2, ry2 = rois[0]
    assert rx1 <= 0.20 <= rx2 and ry1 <= 0.22 <= ry2

    # 2. Cross-view WBF: consensus object (seen in Global+Flip+ROI) must outrank single-view hallucination
    view_regions = [(0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.54, 0.54)]
    view_weights = [1.0, 0.95, 0.90]
    dets = {
        0: [
            # Consensus true small object inside ROI (Global 0.40 + Flip 0.42 + ROI 0.72)
            ViewDetection(np.array([0.15, 0.15, 0.21, 0.21], dtype=np.float32), 0.40, 0, 1.0, 0.85),
            ViewDetection(np.array([0.152, 0.148, 0.212, 0.208], dtype=np.float32), 0.42, 1, 0.95, 0.88),
            ViewDetection(np.array([0.151, 0.151, 0.209, 0.209], dtype=np.float32), 0.72, 2, 0.90, 0.94),
            # Single-view hallucination outside ROI (Global 0.45 ONLY, absent in Flip!)
            ViewDetection(np.array([0.75, 0.75, 0.85, 0.85], dtype=np.float32), 0.45, 0, 1.0, 0.60),
        ]
    }
    boxes, scores, cids, w_arr = cross_view_bayesian_wbf(dets, view_regions, view_weights)
    assert len(scores) == 2
    # Consensus object (Q_WBF ~= 0.508, W ~= 0.89) must beat single-view hallucination (Q_WBF ~= 0.231, W ~= 0.31)
    assert scores[0] > 0.45 and scores[1] < 0.26
    assert w_arr[0] > 0.80 and w_arr[1] < 0.40


def test_video_closed_loop_disambiguation_tiers() -> None:
    """Verify Tier 1 low-conf Re-ID recovery, Tier 2 priority ROI merging, and Tier 3 hysteresis/border exit."""
    from src.active_perception.markov_tta_wbf import merge_priority_and_spatial_rois
    from src.markov_temporal.universal_tracker import UniversalOpenVocabTracker

    # --- Tier 2: merge_priority_and_spatial_rois ---
    p_rois = [(0.10, 0.10, 0.56, 0.56), (0.12, 0.12, 0.58, 0.58), (0.0, 0.0, 0.05, 0.05)]  # 2nd dup, 3rd too small
    s_rois = [(0.50, 0.48, 0.98, 0.96), (0.05, 0.50, 0.55, 0.98)]
    merged = merge_priority_and_spatial_rois(p_rois, s_rois, max_rois=2)
    assert len(merged) == 2
    assert merged[0] == (0.10, 0.10, 0.56, 0.56)
    assert merged[1] == (0.50, 0.48, 0.98, 0.96)
    assert merge_priority_and_spatial_rois([], s_rois, max_rois=2) == list(s_rois)

    # --- Tier 1: Low-confidence Re-ID recovery & never spawning from low-conf ---
    tracker = UniversalOpenVocabTracker(class_names=["person", "bicycle", "cone"], tau_mem_sec=2.5, max_coast_sec=1.0)
    emb_person = np.zeros((256,), dtype=np.float32)
    emb_person[3] = 1.0
    emb_other = np.zeros((256,), dtype=np.float32)
    emb_other[9] = 1.0

    # Establish track 1 over 2 high-conf frames
    for i in range(2):
        bx = np.array([[200.0 + i * 5.0, 180.0, 240.0 + i * 5.0, 260.0]], dtype=np.float32)
        probs = np.array([[0.55, 0.04, 0.02]], dtype=np.float32)
        tracker.step(bx, probs, np.array([0.85], dtype=np.float32), np.array([0.80], dtype=np.float32), emb_person[None, :], dt_sec=0.125)

    # Frame 3: high-conf empty; low-conf has matching target + unrelated decoy (should recover track 1, NOT spawn decoy!)
    low_bx = np.array([[210.0, 180.0, 250.0, 260.0], [500.0, 300.0, 560.0, 380.0]], dtype=np.float32)
    low_probs = np.array([[0.15, 0.03, 0.02], [0.02, 0.16, 0.02]], dtype=np.float32)
    low_embs = np.stack([emb_person, emb_other], axis=0)
    trs = tracker.step(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        dt_sec=0.125,
        low_boxes_xyxy=low_bx,
        low_class_probs=low_probs,
        low_objectness_Q=np.array([0.15, 0.16], dtype=np.float32),
        low_evidence_W=np.array([0.50, 0.40], dtype=np.float32),
        low_query_embeddings=low_embs,
        frame_size_hw=(720, 1280),
    )
    assert len(trs) == 1, "Low-confidence detections must NEVER spawn new tracks"
    assert trs[0].missed_frames == 0 and trs[0].is_low_conf_recovered
    assert trs[0].category_label == "person"

    # Frame 4: orthogonal embedding at the exact same location must NOT recover track 1
    trs_rej = tracker.step(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        dt_sec=0.125,
        low_boxes_xyxy=low_bx[:1],
        low_class_probs=low_probs[:1],
        low_objectness_Q=np.array([0.15], dtype=np.float32),
        low_evidence_W=np.array([0.50], dtype=np.float32),
        low_query_embeddings=emb_other[None, :],
        frame_size_hw=(720, 1280),
    )
    assert len(trs_rej) == 1
    assert trs_rej[0].missed_frames == 1
    assert trs_rej[0].is_brief_bridge and not trs_rej[0].is_confirmed_occluded
    assert not trs_rej[0].is_low_conf_recovered

    # --- Tier 2: Priority relook ROI generation ---
    relook = tracker.get_priority_relook_rois(frame_size_hw=(720, 1280), max_rois=2, dt_sec=0.125)
    assert len(relook) == 1
    rx1, ry1, rx2, ry2 = relook[0]
    assert 0.0 <= rx1 < rx2 <= 1.0 and 0.0 <= ry1 < ry2 <= 1.0
    assert rx1 <= (230.0 / 1280.0) <= rx2 and ry1 <= (220.0 / 720.0) <= ry2

    # --- Tier 3: Brief bridge -> confirmed occlusion after 3 consecutive misses ---
    # Give track 4 seen frames so allowed_miss > 3
    tracker.tracks[trs_rej[0].track_id].seen_frames = 4
    empty_args = (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )
    trs_m2 = tracker.step(*empty_args, dt_sec=0.125, frame_size_hw=(720, 1280))
    assert trs_m2[0].missed_frames == 2 and trs_m2[0].is_brief_bridge and not trs_m2[0].is_confirmed_occluded
    trs_m3 = tracker.step(*empty_args, dt_sec=0.125, frame_size_hw=(720, 1280))
    assert trs_m3[0].missed_frames == 3 and not trs_m3[0].is_brief_bridge and trs_m3[0].is_confirmed_occluded

    # --- Tier 3: Immediate border-exit cleanup ---
    edge_tracker = UniversalOpenVocabTracker(class_names=["person"])
    edge_bx = np.array([[0.0, 200.0, 20.0, 280.0]], dtype=np.float32)  # center x = 10 < 0.015 * 1280 = 19.2
    edge_tracker.step(edge_bx, np.array([[0.6]], dtype=np.float32), np.array([0.8], dtype=np.float32), np.array([0.8], dtype=np.float32), dt_sec=0.125)
    trs_edge = edge_tracker.step(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 1), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        dt_sec=0.125,
        frame_size_hw=(720, 1280),
    )
    assert len(trs_edge) == 0, "Track exiting image border must be dropped immediately"


def test_v2_unified_spatiotemporal_markov_pomdp_and_3way_renderer() -> None:
    """Verify V2 pure continuous-time Markov POMDP filter, unified grid fusion, and 3-way composer."""
    from scripts.compare_three_way_paper_v1_v2 import compose_three_way_frame, render_v2_panel
    from src.active_perception.markov_tta_wbf import select_markov_macro_rois
    from src.markov_v2.spatiotemporal_pomdp import UnifiedMarkovPOMDPTracker

    # 1. Unified temporal grid feeds directly into select_markov_macro_rois without changing V1 (extra_grid=None)
    layer_boxes = torch.full((6, 10, 4), 0.5, dtype=torch.float32)
    layer_boxes[:, :, 2:] = 0.04
    phrase_probs = torch.full((10, 2), 0.01)  # Zero spatial uncertainty
    assert select_markov_macro_rois(layer_boxes, phrase_probs, max_rois=2) == []

    temp_grid = np.zeros((6, 8), dtype=np.float32)
    temp_grid[1, 6] = 1.5  # Strong temporal uncertainty in top-right cell
    rois_st = select_markov_macro_rois(layer_boxes, phrase_probs, max_rois=1, extra_grid=temp_grid)
    assert len(rois_st) == 1
    assert rois_st[0][0] <= (6.5 / 8.0) <= rois_st[0][2]
    assert rois_st[0][1] <= (1.5 / 6.0) <= rois_st[0][3]

    # 2. Verbatim labels ('head' stays 'head', never renamed), single-pass low-Q update, natural decay pruning
    tracker = UnifiedMarkovPOMDPTracker(
        class_names=["helmet", "head"],
        tau_mem_sec=0.8,
        birth_min_Q=0.22,
        obs_min_Q=0.08,
        display_min_posterior=0.48,
        prune_min_posterior=0.34,
    )
    emb = np.zeros((256,), dtype=np.float32)
    emb[5] = 1.0
    bx = np.array([[300.0, 180.0, 360.0, 260.0]], dtype=np.float32)

    # Frame 1 & 2: born from high-Q 'head'
    for _ in range(2):
        tracker.step(
            bx,
            np.array([[0.03, 0.52]], dtype=np.float32),
            np.array([0.52], dtype=np.float32),
            np.array([0.85], dtype=np.float32),
            emb[None, :],
            dt_sec=0.125,
        )
    vis = tracker.visible_entities()
    assert len(vis) == 1 and vis[0].category_label == "head"

    # Frame 3: single-pass low-Q observation (0.14 < birth_min_Q) keeps entity alive; decoy never spawns!
    bx_pair = np.array([[302.0, 180.0, 362.0, 260.0], [700.0, 300.0, 760.0, 380.0]], dtype=np.float32)
    tracker.step(
        bx_pair,
        np.array([[0.03, 0.14], [0.16, 0.02]], dtype=np.float32),
        np.array([0.14, 0.16], dtype=np.float32),
        np.array([0.60, 0.60], dtype=np.float32),
        np.stack([emb, emb], axis=0),
        dt_sec=0.125,
    )
    assert len(tracker.entities) == 1 and tracker.visible_entities()[0].missed_frames == 0

    # Pure Markov decay expires entity naturally without border hacks
    empty = (np.zeros((0, 4), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.float32))
    tracker.step(*empty, dt_sec=0.125)
    tgrid = tracker.compute_temporal_uncertainty_grid((720, 1280), dt_sec=0.125)
    assert tgrid.shape == (6, 8) and float(tgrid.sum()) > 0.0

    for _ in range(10):
        tracker.step(*empty, dt_sec=0.125)
    assert len(tracker.entities) == 0, "Entity must expire cleanly via exponential Markov decay"

    # 3. 3-way composer sanity check
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    p1 = render_v2_panel(frame, [], panel_w=640, panel_h=360)
    comp = compose_three_way_frame(
        p1, p1, p1,
        title_text="test",
        left_hdr=("Paper", "sub"),
        mid_hdr=("V1", "sub"),
        right_hdr=("V2", "sub"),
    )
    assert comp.shape == (468, 1920, 3)
