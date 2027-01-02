"""Unit tests for Symmetry-Invariant 1-to-1 Localization Quality Calibration (SR-GeoIoU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image
import torch

from scripts.train_and_eval_geo_iou import count_trainable_params, eval_benchmark_geo_iou, save_geo_iou_figure
from src.backbone.llmdet_extractor import DecoderTrajectory
from src.hmm_decoder.neural_hmm import _sanitize_logits
from src.iou_calibrator import (
    ContinuousIoUQualityLoss,
    GeoIoUResidualHead,
    GeoIoUTinyHead,
    SRGeoIoUHead,
    extract_geometric_competition_24d,
    extract_self_ratio_26d,
    stabilize_converged_boxes_l56,
)


def _make_synthetic_trajectory(B: int = 2, L: int = 6, Q: int = 16, T: int = 8, D: int = 256) -> DecoderTrajectory:
    g = torch.Generator().manual_seed(2026)
    boxes = torch.rand((B, L, Q, 4), generator=g) * 0.4 + 0.3
    boxes[:, -1, 0] = torch.tensor([0.50, 0.50, 0.24, 0.24])
    boxes[:, -2, 0] = torch.tensor([0.50, 0.50, 0.24, 0.24])
    boxes[:, -1, 1] = torch.tensor([0.51, 0.50, 0.24, 0.24])

    logits = torch.randn((B, L, Q, T), generator=g) - 2.5
    logits[:, :, 0, 1] = 2.0
    logits[:, :, 1, 1] = 1.1
    hidden = torch.randn((B, L, Q, D), generator=g)
    hidden[:, -1, 0] = hidden[:, -2, 0] * 0.98
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[:, -2:] = False
    logits[:, :, :, -2:] = float("-inf")
    input_ids = torch.tensor([[101, 2132, 1012, 4450, 1012, 2711, 0, 0]]).expand(B, -1).clone()
    return DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=hidden,
        init_reference_points=boxes[:, 0],
        text_token_mask=mask,
        input_ids=input_ids,
    )


def test_exact_param_counts_and_nan_safety() -> None:
    tiny = GeoIoUTinyHead()
    res = GeoIoUResidualHead(d_model=256)
    sr = SRGeoIoUHead()
    assert count_trainable_params(tiny) == 2318, f"Expected 2318, got {count_trainable_params(tiny)}"
    assert count_trainable_params(res) == 12531, f"Expected 12531, got {count_trainable_params(res)}"
    assert count_trainable_params(sr) == 2394, f"Expected 2394, got {count_trainable_params(sr)}"

    traj = _make_synthetic_trajectory()
    for m in (tiny, res, sr):
        u = m(traj)
        assert u.shape == (2, 16) and torch.isfinite(u).all()
        assert ((u > 0.0) & (u < 1.0)).all()

    b_lock = stabilize_converged_boxes_l56(traj, sr(traj))
    assert b_lock.shape == (2, 16, 4) and torch.isfinite(b_lock).all()

    x24, _, _ = extract_geometric_competition_24d(traj)
    x26 = extract_self_ratio_26d(traj)
    assert float(x24[0, 0, 20].item()) == 0.0 and float(x24[0, 1, 20].item()) > 0.80
    assert float(x26[0, 0, 22].item()) == 0.0 and float(x26[0, 1, 22].item()) > 0.80


def test_sr_geo_iou_o256_scale_cross_class_and_delimiter_invariances() -> None:
    torch.manual_seed(42)
    sr = SRGeoIoUHead().eval()
    traj = _make_synthetic_trajectory(B=2, L=6, Q=12, T=8, D=256)

    # 1. Exact O(256) orthogonal rotation invariance
    q_orth, _ = torch.linalg.qr(torch.randn(256, 256))
    traj_rot = DecoderTrajectory(
        layer_logits=traj.layer_logits.clone(),
        layer_boxes=traj.layer_boxes.clone(),
        layer_hidden_states=torch.matmul(traj.layer_hidden_states, q_orth),
        init_reference_points=traj.init_reference_points.clone(),
        text_token_mask=traj.text_token_mask.clone(),
        input_ids=traj.input_ids.clone() if traj.input_ids is not None else None,
    )
    with torch.no_grad():
        u_orig = sr(traj)
        u_rot = sr(traj_rot)
    assert float((u_orig - u_rot).abs().max().item()) < 1e-5

    # 2. Cross-class co-occurrence immunity: placing a high-scoring 'person' (tok=5, logit=+2.5)
    #    directly overlapping 'head' (tok=1, logit=-1.1) MUST NOT trigger duplicate suppression on 'head'!
    t_iso = _make_synthetic_trajectory(B=1, L=6, Q=8, T=8, D=256)
    t_iso.layer_logits.fill_(-4.5)
    t_iso.layer_logits[:, :, 0, 1] = -1.1  # Low-score OOD 'head' (~0.25)
    t_iso.layer_boxes[:, :, 0] = torch.tensor([0.50, 0.50, 0.20, 0.20])
    t_iso.layer_boxes[:, :, 2] = torch.tensor([0.10, 0.10, 0.08, 0.08])  # Far away 'person'
    t_iso.layer_logits[:, :, 2, 5] = 2.5   # High-score 'person' (~0.92)

    t_co = DecoderTrajectory(
        layer_logits=t_iso.layer_logits.clone(),
        layer_boxes=t_iso.layer_boxes.clone(),
        layer_hidden_states=t_iso.layer_hidden_states.clone(),
        init_reference_points=t_iso.init_reference_points.clone(),
        text_token_mask=t_iso.text_token_mask.clone(),
        input_ids=t_iso.input_ids.clone() if t_iso.input_ids is not None else None,
    )
    t_co.layer_boxes[:, :, 2] = torch.tensor([0.50, 0.50, 0.21, 0.21])  # Directly overlapping 'head'!
    f_iso = extract_self_ratio_26d(t_iso)
    f_co = extract_self_ratio_26d(t_co)
    # Same-class competition channels [22:26] on query 0 ('head') must remain 100% untouched (0.0 diff)!
    assert torch.allclose(f_iso[0, 0, 22:], f_co[0, 0, 22:], atol=1e-6)

    # 3. OOD 4x multiplicative confidence drop stability + padding invariance
    p_clean = torch.sigmoid(_sanitize_logits(t_iso.layer_logits, t_iso.text_token_mask))
    p_ood = (0.25 * p_clean).clamp(1e-6, 1.0 - 1e-6)
    t_ood = DecoderTrajectory(
        layer_logits=torch.log(p_ood / (1.0 - p_ood)),
        layer_boxes=t_iso.layer_boxes.clone(),
        layer_hidden_states=torch.matmul(t_iso.layer_hidden_states, q_orth),
        init_reference_points=t_iso.init_reference_points.clone(),
        text_token_mask=t_iso.text_token_mask.clone(),
        input_ids=t_iso.input_ids.clone() if t_iso.input_ids is not None else None,
    )
    with torch.no_grad():
        diff_ood = abs(float(sr(t_iso)[0, 2].item()) - float(sr(t_ood)[0, 2].item()))
    assert diff_ood < 0.02, f"Expected <0.02 OOD confidence-drop sensitivity, got {diff_ood}"

    pad_logits = torch.full((2, 6, 12, 32), float("-inf"))
    pad_mask = torch.zeros((2, 32), dtype=torch.bool)
    pad_ids = torch.zeros((2, 32), dtype=torch.long)
    traj_padded = DecoderTrajectory(
        layer_logits=torch.cat([traj.layer_logits, pad_logits], dim=-1),
        layer_boxes=traj.layer_boxes.clone(),
        layer_hidden_states=traj.layer_hidden_states.clone(),
        init_reference_points=traj.init_reference_points.clone(),
        text_token_mask=torch.cat([traj.text_token_mask, pad_mask], dim=-1),
        input_ids=torch.cat([traj.input_ids, pad_ids], dim=-1) if traj.input_ids is not None else None,
    )
    with torch.no_grad():
        assert float((u_orig - sr(traj_padded)).abs().max().item()) < 1e-6


def test_continuous_iou_loss_gradient_flow_and_ratio_preserving_calibration() -> None:
    traj = _make_synthetic_trajectory(B=2, L=6, Q=16, T=8, D=256)
    gt_boxes = [torch.tensor([[0.50, 0.50, 0.24, 0.24]]), torch.tensor([[0.45, 0.45, 0.20, 0.20]])]
    gt_tok = [torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(2)]
    ev_tok = [torch.tensor([False, True, False, True, False, True, False, False]) for _ in range(2)]

    criterion = ContinuousIoUQualityLoss(winner_min_iou=0.45)
    for model in (GeoIoUTinyHead(), GeoIoUResidualHead(d_model=256), SRGeoIoUHead()):
        model.train()
        u_hat = model(traj)
        losses = criterion(model, u_hat, traj, gt_boxes, gt_tok, ev_tok)
        assert torch.isfinite(losses["total_loss"])
        losses["total_loss"].backward()
        grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0

        probs = torch.tensor([[0.60, 0.15, 0.03], [0.40, 0.20, 0.05]])
        u_sample = torch.tensor([0.92, 0.12])
        cal = model.calibrate_probs(probs, u_sample)
        assert torch.allclose(probs[:, 0] / probs[:, 1], cal[:, 0] / cal[:, 1], atol=1e-5)


@dataclass
class _MockSample:
    image: Image.Image
    boxes_cxcywh: torch.Tensor
    class_ids: torch.Tensor


class _MockExtractor:
    def __init__(self) -> None:
        self.processor = type("P", (), {"tokenizer": None})()

    def prepare_inputs(self, image: Any, class_names: list[str], device: str = "cpu") -> dict[str, torch.Tensor]:
        return {
            "pixel_values": torch.zeros((1, 3, 32, 32), device=device),
            "input_ids": torch.tensor([[101, 2132, 1012, 4450, 1012, 2711, 0, 0]], dtype=torch.long, device=device),
        }

    def __call__(self, **kwargs: Any) -> DecoderTrajectory:
        return _make_synthetic_trajectory(B=1, L=6, Q=16, T=8, D=256)

    def aggregate_phrase_scores(
        self, logits_q_t: torch.Tensor, input_ids: torch.Tensor, tokenizer: Any, text_labels: list[str]
    ) -> torch.Tensor:
        probs = torch.sigmoid(torch.nan_to_num(logits_q_t, neginf=-20.0))
        return probs[:, 1 : 1 + len(text_labels)]


def test_end_to_end_mock_eval_and_figure() -> None:
    ds = [
        _MockSample(
            image=Image.new("RGB", (64, 64)),
            boxes_cxcywh=torch.tensor([[0.50, 0.50, 0.24, 0.24]]),
            class_ids=torch.tensor([0], dtype=torch.long),
        )
        for _ in range(3)
    ]
    tiny = GeoIoUTinyHead().eval()
    res = GeoIoUResidualHead(d_model=256).eval()
    sr = SRGeoIoUHead().eval()
    m, d = eval_benchmark_geo_iou("MockDomain", ds, ["head", "helmet"], _MockExtractor(), tiny, res, "cpu", sr_head=sr)
    assert set(m.keys()) == {
        "paper_layer6",
        "geo_iou_residual_1x",
        "geo_iou_tiny_1x",
        "sr_geo_iou_1x",
        "sr_geo_iou_boxlock_1x",
    }
    assert "sr_geo_iou_quality_buckets" in d

    summary = {
        "params": {"paper_layer6": 0, "geo_iou_residual": 12531, "geo_iou_tiny": 2318, "sr_geo_iou": 2394},
        "benchmarks": {"COCO-80 (Paper Table 3)": m, "ODinW-HardHat (Paper Tab.14)": m},
        "diagnostics": {"COCO-80 (Paper Table 3)": d, "ODinW-HardHat (Paper Tab.14)": d},
    }
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "geo_iou_ablation.png"
        save_geo_iou_figure(summary, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000


if __name__ == "__main__":
    test_exact_param_counts_and_nan_safety()
    test_sr_geo_iou_o256_scale_cross_class_and_delimiter_invariances()
    test_continuous_iou_loss_gradient_flow_and_ratio_preserving_calibration()
    test_end_to_end_mock_eval_and_figure()
    print("All SR-GeoIoU symmetry-invariance tests passed!")
