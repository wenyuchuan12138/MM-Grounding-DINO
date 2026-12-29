"""Unit tests for Step 1 Pure 3-State Latent-State HMM Decoder."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hmm_decoder import LatentHMMConfig, LatentHMMDecoder


def test_hmm_transition_matrix_and_posterior_normalization() -> None:
    cfg = LatentHMMConfig()
    cfg.validate()
    hmm = LatentHMMDecoder(cfg)

    row_sums = hmm.log_A.exp().sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(3), atol=1e-5)

    layer_boxes = torch.rand(6, 12, 4).clamp(0.05, 0.90)
    layer_probs = torch.rand(6, 12, 5).clamp(0.0, 1.0)
    out = hmm.forward_filter(layer_boxes, layer_probs)

    assert out.state_posteriors.shape == (6, 12, 3)
    assert torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones(6, 12), atol=1e-5)
    assert torch.allclose(out.layer_weights.sum(dim=0), torch.ones(12), atol=1e-5)
    assert torch.isfinite(out.boxes_cxcywh).all() and torch.isfinite(out.phrase_probs).all()


def test_hmm_separates_converged_object_from_oscillating_hallucination() -> None:
    hmm = LatentHMMDecoder()

    # Query 0: stable high-confidence object across layers 1..6
    # Query 1: low-confidence wildly oscillating hallucination
    boxes = torch.zeros(6, 2, 4)
    probs = torch.full((6, 2, 3), 0.01)

    boxes[:, 0, :] = torch.tensor([0.50, 0.50, 0.12, 0.16])
    probs[:, 0, 1] = torch.tensor([0.38, 0.45, 0.52, 0.58, 0.60, 0.61])

    osc_xy = torch.tensor([[0.2, 0.2], [0.8, 0.1], [0.1, 0.7], [0.7, 0.8], [0.3, 0.2], [0.9, 0.5]])
    boxes[:, 1, :2] = osc_xy
    boxes[:, 1, 2:] = 0.05
    probs[:, 1, 0] = torch.tensor([0.04, 0.06, 0.03, 0.05, 0.02, 0.04])

    out = hmm.forward_filter(boxes, probs)
    alpha_obj_s2 = float(out.state_posteriors[-1, 0, 2].item())
    alpha_bg_s0 = float(out.state_posteriors[-1, 1, 0].item())
    assert alpha_obj_s2 > 0.75, f"Expected converged object s2 > 0.75, got {alpha_obj_s2:.3f}"
    assert alpha_bg_s0 > 0.60, f"Expected oscillating background s0 > 0.60, got {alpha_bg_s0:.3f}"


def test_hmm_belief_gated_box_resists_sudden_layer6_drift() -> None:
    hmm = LatentHMMDecoder()

    # Layers 1..5 firmly converged at cx=0.50; Layer 6 suffers a sudden drift to cx=0.68
    boxes = torch.zeros(6, 1, 4)
    probs = torch.full((6, 1, 2), 0.01)
    boxes[:5, 0, :] = torch.tensor([0.50, 0.50, 0.15, 0.15])
    boxes[5, 0, :] = torch.tensor([0.68, 0.50, 0.15, 0.15])
    probs[:5, 0, 0] = 0.58
    probs[5, 0, 0] = 0.42

    b_p6, p_p6 = hmm.decode_paper_layer6(boxes, probs)
    b_avg, p_avg = hmm.decode_naive_layer_avg(boxes, probs, layers=(3, 4, 5))
    out = hmm.forward_filter(boxes, probs)

    drift_p6 = abs(float(b_p6[0, 0].item()) - 0.50)
    drift_avg = abs(float(b_avg[0, 0].item()) - 0.50)
    drift_hmm = abs(float(out.boxes_cxcywh[0, 0].item()) - 0.50)

    assert b_p6.shape == (1, 4) and p_p6.shape == (1, 2)
    assert b_avg.shape == (1, 4) and p_avg.shape == (1, 2)
    assert drift_hmm < drift_avg < drift_p6, (
        f"Expected HMM drift ({drift_hmm:.4f}) < naive avg ({drift_avg:.4f}) < layer6 ({drift_p6:.4f})"
    )


def test_neural_hmm_zero_init_nan_safety_and_gradient_flow() -> None:
    from src.backbone.llmdet_extractor import DecoderTrajectory
    from src.hmm_decoder import NeuralHMMLoss, NeuralLatentHMMDecoder, select_hmm_s1_macro_rois

    model = NeuralLatentHMMDecoder(d_model=256, hidden_dim=64)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 20_000 < n_params < 80_000, f"Expected pure Neural-HMM ~42K params, got {n_params}"

    B, L, Q, T, Te = 2, 6, 16, 12, 10
    logits = torch.randn(B, L, Q, T)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, Te:] = False
    logits[:, :, :, Te:] = float("-inf")
    boxes = torch.rand(B, L, Q, 4).clamp(0.1, 0.9)
    hidden = torch.randn(B, L, Q, 256)

    traj = DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=hidden,
        init_reference_points=boxes[:, 0],
        text_token_mask=mask,
    )

    model.eval()
    out = model(traj)
    assert torch.isfinite(out.state_posteriors).all()
    assert torch.isfinite(out.smoothed_posteriors).all()
    assert torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
    assert torch.allclose(out.smoothed_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
    # Exact Forward-Backward boundary identity: gamma^(L) == alpha^(L)
    assert torch.allclose(out.smoothed_posteriors[:, -1], out.state_posteriors[:, -1], atol=1e-5)
    assert torch.allclose(out.transition_matrix.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(out.converged_belief, out.state_posteriors[:, -1, :, 2], atol=1e-6)
    assert torch.allclose(out.transient_belief, out.state_posteriors[:, -1, :, 1], atol=1e-6)
    assert 0.0 < float(model.get_cal_beta().item()) < 0.32
    # Conservative stabilization keeps Layer-6 untouched when gamma5 <= 0.85
    low_g5 = out.smoothed_posteriors[:, -2, :, 2] <= 0.85
    if low_g5.any():
        assert torch.allclose(out.stabilized_boxes[low_g5], boxes[:, -1][low_g5], atol=1e-5)

    # Gentle calibration with beta=0.0 must leave probabilities strictly unchanged
    raw_p = torch.rand(Q, 4)
    assert torch.allclose(model.calibrate_phrase_probs(raw_p, out.converged_belief[0], beta=0.0), raw_p, atol=1e-6)

    # Gradient flow through strict 1-to-1 Hungarian NeuralHMMLoss + Pairwise AP Ranking Loss
    model.train()
    out_tr = model(traj)
    gt_boxes = [boxes[0, -1, :2].clone(), boxes[1, -1, :1].clone()]
    gt_toks = [torch.zeros(2, T), torch.zeros(1, T)]
    gt_toks[0][0, 1] = 1.0
    gt_toks[0][1, 3] = 1.0
    gt_toks[1][0, 2] = 1.0
    ev_toks = [mask[0].clone(), mask[1].clone()]

    criterion = NeuralHMMLoss()
    losses = criterion(model, out_tr, traj, gt_boxes, gt_toks, ev_toks)
    assert torch.isfinite(losses["total_loss"]) and "loss_ranking" in losses
    losses["total_loss"].backward()

    assert model.log_A_raw.grad is not None and float(model.log_A_raw.grad.abs().sum()) > 0.0
    assert model.emit_head[-1].weight.grad is not None and float(model.emit_head[-1].weight.grad.abs().sum()) > 0.0

    # s1-driven adaptive-scale POMDP ROI selection: tiny cluster zooms tighter (<0.46), medium stays wider (>=0.52)
    syn_boxes = torch.zeros(6, 12, 4)
    syn_boxes[:, :4, :] = torch.tensor([0.20, 0.25, 0.025, 0.025])  # top-left tiny s1 cluster
    syn_boxes[:, 4:8, :] = torch.tensor([0.80, 0.80, 0.05, 0.05])  # bottom-right s2 cluster
    syn_boxes[:, 8:, :] = torch.tensor([0.80, 0.20, 0.05, 0.05])  # top-right s0 cluster
    syn_post = torch.zeros(6, 12, 3)
    syn_post[:, :4, 1] = 0.85; syn_post[:, :4, 0] = 0.10; syn_post[:, :4, 2] = 0.05
    syn_post[:, 4:8, 2] = 0.95; syn_post[:, 4:8, 1] = 0.03; syn_post[:, 4:8, 0] = 0.02
    syn_post[:, 8:, 0] = 0.95; syn_post[:, 8:, 1] = 0.03; syn_post[:, 8:, 2] = 0.02

    rois_tiny = select_hmm_s1_macro_rois(syn_boxes, syn_post, max_rois=2, roi_frac=0.54, min_cluster_energy=0.45, adaptive_scale=True)
    assert len(rois_tiny) == 1
    rx1, ry1, rx2, ry2 = rois_tiny[0]
    assert rx1 <= 0.20 <= rx2 and ry1 <= 0.25 <= ry2
    assert (rx2 - rx1) < 0.46, f"Expected tight zoom (<0.46) for tiny cluster, got {rx2 - rx1:.3f}"

    syn_boxes[:, :4, 2:] = 0.12  # medium s1 cluster -> wider ROI (>=0.52)
    rois_med = select_hmm_s1_macro_rois(syn_boxes, syn_post, max_rois=2, roi_frac=0.54, min_cluster_energy=0.45, adaptive_scale=True)
    assert len(rois_med) == 1 and (rois_med[0][2] - rois_med[0][0]) >= 0.52


def test_ctmc_video_hmm_matrix_exp_occlusion_and_2d_grid() -> None:
    import numpy as np
    from scripts.render_neural_hmm_videos import compose_hmm_frame, render_baseline_pure_panel, render_ctmc_hmm_panel
    from src.hmm_decoder import CTMCHMMVideoTracker, select_hmm_s1_macro_rois

    tracker = CTMCHMMVideoTracker(class_names=["helmet", "head"])
    # 1. Exact CTMC matrix exponential A(dt) must be row-stochastic and match identity at dt=0
    A0 = tracker.transition_matrix(0.0)
    Adt = tracker.transition_matrix(0.125)
    assert np.allclose(A0, np.eye(3), atol=1e-6)
    assert np.allclose(Adt.sum(axis=-1), np.ones(3), atol=1e-6)
    assert (Adt >= 0.0).all()

    # 2. Establish verbatim 'head' entity (never renamed) over 3 frames
    bx = np.array([[220.0, 140.0, 270.0, 200.0]], dtype=np.float32)
    emb = np.zeros((256,), dtype=np.float32)
    emb[2] = 1.0
    for _ in range(3):
        tracker.step(
            bx,
            np.array([[0.03, 0.55]], dtype=np.float32),
            np.array([0.55], dtype=np.float32),
            np.array([0.90], dtype=np.float32),
            emb[None, :],
            dt_sec=0.125,
        )
    vis = tracker.visible_entities()
    assert len(vis) == 1 and vis[0].category_label == "head"
    assert vis[0].visible_prob > vis[0].occluded_prob
    # Realistic calibrated display score (comparable to baseline 0.55, never saturates to fake 1.00!)
    assert 0.40 < vis[0].display_score < 0.70, f"Expected realistic display_score, got {vis[0].display_score:.3f}"

    # 2a. Zero-lag startup: a brand-new clear object (Q=0.30, W=0.50) must render IMMEDIATELY on Frame 1
    fresh_tracker = CTMCHMMVideoTracker(class_names=["helmet", "head"])
    fresh_tracker.step(
        bx,
        np.array([[0.30, 0.02]], dtype=np.float32),
        np.array([0.30], dtype=np.float32),
        np.array([0.50], dtype=np.float32),
        dt_sec=0.125,
    )
    fresh_vis = fresh_tracker.visible_entities()
    assert len(fresh_vis) == 1 and 0.22 < fresh_vis[0].display_score < 0.35

    # 2b. Weak noise detection (Q=0.16, W=0.35) must NOT spawn a new track
    noise_bx = np.array([[600.0, 300.0, 820.0, 680.0]], dtype=np.float32)
    tracker.step(
        noise_bx,
        np.array([[0.16, 0.02]], dtype=np.float32),
        np.array([0.16], dtype=np.float32),
        np.array([0.35], dtype=np.float32),
        dt_sec=0.125,
    )
    assert len(tracker.entities) == 1, "Weak low-Q noise must not spawn a track"

    # 2c. Same-class containment (full-body wrapping head) & overlapping double box must deduplicate
    full_body_bx = np.array([[150.0, 100.0, 360.0, 520.0]], dtype=np.float32)  # wraps bx completely
    overlap_head_bx = np.array([[220.0, 165.0, 270.0, 225.0]], dtype=np.float32)  # high IoU with bx
    tracker.step(
        np.concatenate([bx, full_body_bx, overlap_head_bx], axis=0),
        np.array([[0.03, 0.55], [0.02, 0.30], [0.02, 0.32]], dtype=np.float32),
        np.array([0.55, 0.30, 0.32], dtype=np.float32),
        np.array([0.90, 0.70, 0.70], dtype=np.float32),
        dt_sec=0.125,
    )
    assert len(tracker.entities) == 1, "Nested full-body and overlapping same-class duplicates must be removed"

    # 3. Temporary non-detection shifts belief into s1 (occluded) and projects onto the shared 2D-HMM grid
    empty = (np.zeros((0, 4), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.float32))
    tracker.step(*empty, dt_sec=0.125)
    ent = next(iter(tracker.entities.values()))
    assert ent.occluded_prob > 0.22
    tgrid = tracker.get_occluded_s1_grid((720, 1280), dt_sec=0.125)
    assert tgrid.shape == (6, 8) and float(tgrid.sum()) > 0.0

    # Shared s1 grid triggers Macro-ROI even when depth s1 is zero
    z_boxes = torch.full((6, 4, 4), 0.5)
    z_boxes[:, :, 2:] = 0.04
    z_post = torch.zeros(6, 4, 3)
    z_post[:, :, 0] = 1.0
    assert select_hmm_s1_macro_rois(z_boxes, z_post, max_rois=1) == []
    rois_2d = select_hmm_s1_macro_rois(z_boxes, z_post, max_rois=1, extra_s1_grid=2.0 * tgrid)
    assert len(rois_2d) == 1

    # 4. Sustained absence naturally raises P(s0) above prune threshold and removes entity
    for _ in range(15):
        tracker.step(*empty, dt_sec=0.125)
    assert len(tracker.entities) == 0

    # 5. Frame composer sanity check
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    lp = render_baseline_pure_panel(frame, bx, ["head"], np.array([0.45], np.float32), ["helmet", "head"])
    rp = render_ctmc_hmm_panel(frame, vis, macro_rois=rois_2d)
    comp = compose_hmm_frame(lp, rp, "demo.mp4", 1.2, {"boxes": 1, "flips": 0, "rate": 0.0}, {"entities": 1, "flips": 0, "rate": 0.0, "avg_views": 3.5}, ["helmet", "head"])
    assert comp.shape == (648, 1920, 3)


def test_parameter_matched_mlp_baselines_parity_and_loss_compatibility() -> None:
    from src.backbone.llmdet_extractor import DecoderTrajectory
    from src.hmm_decoder import (
        MemorylessLayerMLPDecoder,
        NeuralHMMLoss,
        NeuralLatentHMMDecoder,
        PlainConcatMLPDecoder,
    )

    hmm = NeuralLatentHMMDecoder(d_model=256, hidden_dim=64)
    mem_mlp = MemorylessLayerMLPDecoder(d_model=256, hidden_dim=64)
    cat_mlp = PlainConcatMLPDecoder(d_model=256, proj_dim=36, mlp_hidden=46, num_layers=6)

    p_hmm = sum(p.numel() for p in hmm.parameters() if p.requires_grad)
    p_mem = sum(p.numel() for p in mem_mlp.parameters() if p.requires_grad)
    p_cat = sum(p.numel() for p in cat_mlp.parameters() if p.requires_grad)

    assert p_hmm == 42_960, f"Expected Neural-HMM 42,960 params, got {p_hmm}"
    assert abs(p_mem - p_hmm) <= 20, f"Expected Memoryless-MLP within 20 params of HMM, got {p_mem} vs {p_hmm}"
    assert abs(p_cat - p_hmm) <= 100, f"Expected Concat-6L-MLP within 100 params of HMM, got {p_cat} vs {p_hmm}"
    assert not hasattr(mem_mlp, "log_A_raw") and not hasattr(cat_mlp, "log_A_raw")

    B, L, Q, T = 2, 6, 14, 10
    logits = torch.randn(B, L, Q, T)
    logits[:, :, :, 8:] = float("-inf")
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, 8:] = False
    boxes = torch.rand(B, L, Q, 4).clamp(0.1, 0.9)
    hidden = torch.randn(B, L, Q, 256)
    traj = DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=hidden,
        init_reference_points=boxes[:, 0],
        text_token_mask=mask,
    )

    gt_boxes = [boxes[0, -1, :2].clone(), boxes[1, -1, :1].clone()]
    gt_toks = [torch.zeros(2, T), torch.zeros(1, T)]
    gt_toks[0][0, 1] = 1.0
    gt_toks[0][1, 3] = 1.0
    gt_toks[1][0, 2] = 1.0
    ev_toks = [mask[0].clone(), mask[1].clone()]
    criterion = NeuralHMMLoss()

    for m in (mem_mlp, cat_mlp):
        m.train()
        out = m(traj)
        assert out.state_posteriors.shape == (B, L, Q, 3)
        assert torch.isfinite(out.state_posteriors).all()
        assert torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
        losses = criterion(m, out, traj, gt_boxes, gt_toks, ev_toks)
        assert torch.isfinite(losses["total_loss"]) and float(losses["loss_prior_kl"].item()) == 0.0
        losses["total_loss"].backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
        assert grad_norm > 0.0

    # End-to-end mock evaluation & 3-panel plot smoke test for scripts/ablate_markov_vs_mlp.py
    import tempfile
    from types import SimpleNamespace
    from PIL import Image
    from scripts.ablate_markov_vs_mlp import _summarize_diag, eval_benchmark_markov_vs_mlp, save_markov_vs_mlp_figure
    from src.hmm_decoder import (
        Concat6LMLP18Decoder,
        CoxianInhomogeneousHMMDecoder,
        HomogeneousMarkov18Decoder,
        MemorylessMLP18Decoder,
        NeuralHMMPOMDPDetector,
        PhysicalTrajectoryHMMLoss,
    )
    from src.hmm_decoder.neural_hmm import _sanitize_logits

    # Verify _sanitize_logits works for BOTH batched (1, 6, 14, 10) and unbatched (6, 14, 10)
    assert _sanitize_logits(logits, mask).shape == (B, L, Q, T)
    assert _sanitize_logits(logits[0], mask[0]).shape == (L, Q, T)

    # Verify Route A 9-phase Coxian Inhomogeneous HMM & matched 18-D baselines parameter parity & exact probability laws
    mem18 = MemorylessMLP18Decoder()
    cat18 = Concat6LMLP18Decoder()
    homo18 = HomogeneousMarkov18Decoder()
    cox18 = CoxianInhomogeneousHMMDecoder()

    p_mem18 = sum(p.numel() for p in mem18.parameters() if p.requires_grad)
    p_cat18 = sum(p.numel() for p in cat18.parameters() if p.requires_grad)
    p_homo18 = sum(p.numel() for p in homo18.parameters() if p.requires_grad)
    p_cox18 = sum(p.numel() for p in cox18.parameters() if p.requires_grad)

    # Coxian Dynamic-HMM must NOT use more parameters than the ~42.8K MLP/HMM baselines!
    assert 41_500 <= p_cox18 <= p_cat18 <= 43_500, f"Unexpected param counts: cox={p_cox18}, cat={p_cat18}"
    assert 41_500 <= p_mem18 <= 43_500 and 41_500 <= p_homo18 <= 43_500

    phys_crit = PhysicalTrajectoryHMMLoss()
    for m18 in (mem18, cat18, homo18, cox18):
        m18.train()
        o18 = m18(traj)
        assert o18.state_posteriors.shape == (B, L, Q, 3)
        assert o18.smoothed_posteriors.shape == (B, L, Q, 3)
        assert torch.allclose(o18.state_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
        assert torch.allclose(o18.smoothed_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
        assert torch.allclose(o18.smoothed_posteriors[:, -1], o18.state_posteriors[:, -1], atol=1e-5)
        l_dict = phys_crit(m18, o18, traj, gt_boxes, gt_toks, ev_toks)
        assert torch.isfinite(l_dict["total_loss"])
        l_dict["total_loss"].backward()

    out_cox_t, step_macro = cox18.forward_with_transitions(traj)
    assert step_macro.shape == (B, L - 1, Q, 3, 3)
    assert torch.allclose(step_macro.sum(dim=-1), torch.ones(B, L - 1, Q, 3), atol=1e-5)

    class _DummyExtractor:
        def __init__(self) -> None:
            self.processor = SimpleNamespace(tokenizer=None)

        def prepare_inputs(self, images, labels, device="cpu"):
            n = len(images) if isinstance(images, list) else 1
            return {
                "pixel_values": torch.zeros(n, 3, 64, 64),
                "input_ids": torch.ones(n, 10, dtype=torch.long),
            }

        def __call__(self, pixel_values, input_ids, **kwargs):
            n = pixel_values.shape[0]
            lg = torch.randn(n, 6, 12, 10)
            lg[:, :, :, 8:] = float("-inf")
            mk = torch.ones(n, 10, dtype=torch.bool)
            mk[:, 8:] = False
            bx = torch.rand(n, 6, 12, 4).clamp(0.15, 0.85)
            hd = torch.randn(n, 6, 12, 256)
            return DecoderTrajectory(lg, bx, hd, bx[:, 0], mk)

        def aggregate_phrase_scores(self, layer_logits, input_ids, tokenizer, text_labels):
            return torch.sigmoid(torch.nan_to_num(layer_logits[:, : len(text_labels)], neginf=-20.0))

        def match_label_token_spans(self, input_ids, tokenizer, class_names):
            return [[1, 2], [4, 5]][: len(class_names)]

    dummy_ext = _DummyExtractor()
    dummy_ds = [
        SimpleNamespace(
            image=Image.new("RGB", (120, 120), (128, 128, 128)),
            boxes_cxcywh=torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32),
            class_ids=torch.tensor([0], dtype=torch.long),
        ),
        SimpleNamespace(
            image=Image.new("RGB", (120, 120), (90, 110, 130)),
            boxes_cxcywh=torch.tensor([[0.3, 0.4, 0.15, 0.15]], dtype=torch.float32),
            class_ids=torch.tensor([1], dtype=torch.long),
        ),
    ]
    cat_det = NeuralHMMPOMDPDetector(dummy_ext, cat18, device="cpu", max_macro_rois=1, belief_beta=None)  # type: ignore[arg-type]
    cox_det = NeuralHMMPOMDPDetector(dummy_ext, cox18, device="cpu", max_macro_rois=1, belief_beta=None)  # type: ignore[arg-type]
    m_res, d_acc = eval_benchmark_markov_vs_mlp(
        "DummyBench", dummy_ds, ["cat", "dog"], dummy_ext, mem18, cat18, homo18, cox18, cat_det, cox_det, "cpu"  # type: ignore[arg-type]
    )
    assert "coxian_dynamic_hmm_pomdp" in m_res and "concat_6l_mlp_pomdp" in m_res
    diag_sum = {k: _summarize_diag(v) for k, v in d_acc.items()}
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "ablation.png"
        save_markov_vs_mlp_figure({"benchmarks": {"DummyBench (Test)": m_res}, "three_state_diagnostics": diag_sum}, png)
        assert png.exists() and png.stat().st_size > 1000
