"""Unit tests for Where to Trust and Where to Look (DepthSharedTriStateHead + 0-HFlip SelectiveZoom)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from scripts.train_and_eval_tristate_zoom import (
    count_trainable_params,
    eval_benchmark_pareto,
    save_tristate_pareto_figure,
)
from src.active_perception.markov_tta_wbf import ViewDetection
from src.backbone.llmdet_extractor import DecoderTrajectory
from src.tristate_calibrator import (
    DepthSharedTriStateHead,
    SelectiveZoomDetector,
    TriStateTrajectoryLoss,
    extract_clean_tristate_22d,
    scale_aware_cross_view_wbf,
    select_s1_zoom_rois,
)


def _make_traj(B: int = 2, L: int = 6, Q: int = 16, T: int = 8, D: int = 256) -> DecoderTrajectory:
    g = torch.Generator().manual_seed(2026)
    boxes = torch.rand((B, L, Q, 4), generator=g) * 0.35 + 0.30
    boxes[..., 2:] = 0.08  # small/medium boxes eligible for zoom
    boxes[:, :, 0] = torch.tensor([0.32, 0.34, 0.07, 0.07])
    boxes[:, :, 1] = torch.tensor([0.33, 0.35, 0.07, 0.07])
    logits = torch.randn((B, L, Q, T), generator=g) - 2.5
    logits[:, :, 0, 1] = 2.0
    logits[:, :, 1, 1] = 1.0
    hidden = torch.randn((B, L, Q, D), generator=g)
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[:, -2:] = False
    logits[:, :, :, -2:] = float("-inf")
    ids = torch.tensor([[101, 2132, 1012, 4450, 1012, 2711, 0, 0]]).expand(B, -1).clone()
    return DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=hidden,
        init_reference_points=boxes[:, 0],
        text_token_mask=mask,
        input_ids=ids,
    )


def test_tristate_head_params_simplex_and_o256_phi22_invariance() -> None:
    head = DepthSharedTriStateHead(d_model=256)
    n_p = count_trainable_params(head)
    assert n_p == 22557, f"Expected 22,557 trainable params, got {n_p}"

    traj = _make_traj()
    out = head(traj)
    assert out.state_posteriors.shape == (2, 6, 16, 3)
    assert out.stabilized_boxes.shape == (2, 16, 4)
    assert torch.isfinite(out.state_posteriors).all()
    assert torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones((2, 6, 16)), atol=1e-5)

    # Verify phi22 is 100% O(256)-invariant AND cross-class overlap immune ('person' doesn't suppress 'head')
    q_orth, _ = torch.linalg.qr(torch.randn(256, 256))
    t_rot = DecoderTrajectory(
        layer_logits=traj.layer_logits.clone(),
        layer_boxes=traj.layer_boxes.clone(),
        layer_hidden_states=torch.matmul(traj.layer_hidden_states, q_orth),
        init_reference_points=traj.init_reference_points.clone(),
        text_token_mask=traj.text_token_mask.clone(),
        input_ids=traj.input_ids.clone() if traj.input_ids is not None else None,
    )
    _, _, _, phi_a = extract_clean_tristate_22d(traj)
    _, _, _, phi_b = extract_clean_tristate_22d(t_rot)
    assert float((phi_a - phi_b).abs().max().item()) < 1e-5

    # Cross-class overlap immunity check
    t1 = _make_traj(B=1, L=6, Q=8, T=8, D=256)
    t1.layer_logits.fill_(-4.5)
    t1.layer_logits[:, :, 0, 1] = -1.0  # 'head'
    t1.layer_boxes[:, :, 0] = torch.tensor([0.50, 0.50, 0.16, 0.16])
    t1.layer_boxes[:, :, 2] = torch.tensor([0.10, 0.10, 0.10, 0.10])
    t1.layer_logits[:, :, 2, 5] = 2.6   # 'person'

    t2 = DecoderTrajectory(
        layer_logits=t1.layer_logits.clone(),
        layer_boxes=t1.layer_boxes.clone(),
        layer_hidden_states=t1.layer_hidden_states.clone(),
        init_reference_points=t1.init_reference_points.clone(),
        text_token_mask=t1.text_token_mask.clone(),
        input_ids=t1.input_ids.clone() if t1.input_ids is not None else None,
    )
    t2.layer_boxes[:, :, 2] = torch.tensor([0.50, 0.50, 0.17, 0.17])
    _, _, _, p1 = extract_clean_tristate_22d(t1)
    _, _, _, p2 = extract_clean_tristate_22d(t2)
    assert torch.allclose(p1[0, -1, 0, 19:], p2[0, -1, 0, 19:], atol=1e-6)


def test_tristate_loss_and_0hflip_scale_aware_wbf_bugfix() -> None:
    traj = _make_traj()
    head = DepthSharedTriStateHead(d_model=256)
    crit = TriStateTrajectoryLoss()
    gt_b = [torch.tensor([[0.32, 0.34, 0.07, 0.07]]), torch.tensor([[0.50, 0.50, 0.15, 0.15]])]
    gt_t = [torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(2)]
    ev_t = [torch.tensor([False, True, False, True, False, True, False, False]) for _ in range(2)]

    out = head(traj)
    losses = crit(head, out, traj, gt_b, gt_t, ev_t)
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()
    assert sum(float(p.grad.norm().item()) for p in head.parameters() if p.grad is not None) > 0.0

    # Critical regression test for 0-HFlip WBF bug fix:
    # An object OUTSIDE ROI view_id=1 MUST keep 100% of its global score (view_id=1 is a crop, NOT HFlip!).
    outside_det = ViewDetection(box_xyxy=np.array([0.75, 0.75, 0.92, 0.92], dtype=np.float32), score=0.60, view_id=0, view_weight=1.0, stability=0.9)
    tiny_roi_det = ViewDetection(box_xyxy=np.array([0.18, 0.18, 0.21, 0.21], dtype=np.float32), score=0.50, view_id=1, view_weight=0.95, stability=0.9)
    boxes, scores, cids = scale_aware_cross_view_wbf(
        per_class_view_dets={0: [outside_det, tiny_roi_det]},
        view_regions=[(0.0, 0.0, 1.0, 1.0), (0.05, 0.05, 0.50, 0.50)],
        view_weights=[1.0, 0.95],
    )
    assert len(scores) == 2
    # Outside box MUST retain exact 0.6000 score (not halved to 0.307 by v_id<=1 bug!)
    assert abs(float(scores[0]) - 0.60) < 1e-5
    # Newly discovered tiny ROI box (area = 0.0009 << 0.005) gets optical-observability rescue (> 0.30, vs 0.243 naive!)
    assert float(scores[1]) > 0.30


@dataclass
class _MockSample:
    image: Image.Image
    boxes_cxcywh: torch.Tensor
    class_ids: torch.Tensor


class _MockExtractor:
    def __init__(self) -> None:
        self.processor = type("P", (), {"tokenizer": None})()

    def prepare_inputs(self, images: Any, class_names: Any, device: str = "cpu") -> dict[str, torch.Tensor]:
        bsz = len(images) if isinstance(images, list) else 1
        return {
            "pixel_values": torch.zeros((bsz, 3, 64, 64), device=device),
            "input_ids": torch.tensor([[101, 2132, 1012, 4450, 1012, 2711, 0, 0]], dtype=torch.long, device=device).expand(bsz, -1).clone(),
        }

    def __call__(self, **kwargs: Any) -> DecoderTrajectory:
        bsz = int(kwargs["pixel_values"].shape[0])
        return _make_traj(B=bsz, L=6, Q=16, T=8, D=256)

    def aggregate_phrase_scores(
        self, logits_q_t: torch.Tensor, input_ids: torch.Tensor, tokenizer: Any, text_labels: Sequence[str]
    ) -> torch.Tensor:
        probs = torch.sigmoid(torch.nan_to_num(logits_q_t, neginf=-20.0))
        return probs[:, 1 : 1 + len(text_labels)]


def test_selective_zoom_1x_fast_exit_crop_cache_and_pareto_plot() -> None:
    ext = _MockExtractor()
    head = DepthSharedTriStateHead(d_model=256).eval()

    # Force high threshold -> must fast-exit at exact 1.00x (1 view)
    det_1x = SelectiveZoomDetector(ext, head, device="cpu", max_rois=1, min_cluster_energy=999.0)
    res_fast = det_1x.detect(Image.new("RGB", (128, 128)), ["head", "helmet"])
    assert res_fast.num_views_run == 1 and len(res_fast.zoom_rois) == 0

    # Force low threshold -> triggers s1 zoom crop (0 HFlip) and populates shared crop cache
    lite = SelectiveZoomDetector(ext, head, device="cpu", max_rois=1, min_cluster_energy=0.05)
    full = SelectiveZoomDetector(ext, head, device="cpu", max_rois=2, min_cluster_energy=0.05)
    rois = select_s1_zoom_rois(_make_traj(B=1).layer_boxes[0], head(_make_traj(B=1)).state_posteriors[0], min_cluster_energy=0.05)
    assert len(rois) >= 1

    # Verify Unexplained-s1 Gating:
    # 1) Same-class duplicate shadow inside a locked s2 large object MUST NOT trigger wasted zoom!
    boxes_s = torch.full((6, 4, 4), 0.50)
    boxes_s[-1, 0] = torch.tensor([0.50, 0.50, 0.40, 0.40])  # Large solved dog (area=0.16)
    boxes_s[-1, 1] = torch.tensor([0.48, 0.48, 0.12, 0.12])  # Small duplicate dog ear inside box 0 (area=0.0144)
    post_s = torch.tensor([[[0.90, 0.05, 0.05]] * 4] * 6, dtype=torch.float32)
    post_s[-1, 0] = torch.tensor([0.05, 0.10, 0.85])  # Locked s2=0.85!
    post_s[-1, 1] = torch.tensor([0.05, 0.88, 0.07])  # High s1=0.88 duplicate shadow!
    probs_same = torch.tensor([[0.82, 0.02], [0.45, 0.02], [0.01, 0.01], [0.01, 0.01]])  # Both class 0 ('dog')
    assert len(select_s1_zoom_rois(boxes_s, post_s, phrase_probs=probs_same, min_cluster_energy=0.30)) == 0

    # 2) Different-class unresolved small object ('helmet' class 1) inside solved large 'person' (class 0) MUST STILL ZOOM!
    probs_diff = torch.tensor([[0.82, 0.02], [0.02, 0.25], [0.01, 0.01], [0.01, 0.01]])  # Box 0='person', Box 1='helmet'!
    assert len(select_s1_zoom_rois(boxes_s, post_s, phrase_probs=probs_diff, min_cluster_energy=0.30)) == 1

    ds = [
        _MockSample(
            image=Image.new("RGB", (128, 128)),
            boxes_cxcywh=torch.tensor([[0.32, 0.34, 0.07, 0.07]]),
            class_ids=torch.tensor([0], dtype=torch.long),
        )
        for _ in range(3)
    ]
    m, d = eval_benchmark_pareto("MockDom", ds, ["head", "helmet"], ext, head, lite, full, "cpu")
    assert set(m.keys()) == {"paper_layer6", "tristate_1x", "tristate_lite_zoom", "tristate_full_zoom"}

    summary = {
        "trainable_params": 22557,
        "benchmarks": {"COCO-80 (Paper Table 3)": m, "ODinW-HardHat (Paper Tab.14)": m},
        "diagnostics": {"COCO-80 (Paper Table 3)": d, "ODinW-HardHat (Paper Tab.14)": d},
    }
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "tristate_zoom_pareto.png"
        save_tristate_pareto_figure(summary, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000


if __name__ == "__main__":
    test_tristate_head_params_simplex_and_o256_phi22_invariance()
    test_tristate_loss_and_0hflip_scale_aware_wbf_bugfix()
    test_selective_zoom_1x_fast_exit_crop_cache_and_pareto_plot()
    print("All TriState-Zoom tests passed!")
