"""Unit tests for Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibrators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image
import torch

from scripts.train_and_eval_geo_iou import count_trainable_params, eval_benchmark_geo_iou, save_geo_iou_figure
from src.backbone.llmdet_extractor import DecoderTrajectory
from src.iou_calibrator import (
    ContinuousIoUQualityLoss,
    GeoIoUResidualHead,
    GeoIoUTinyHead,
    extract_geometric_competition_24d,
)


def _make_synthetic_trajectory(B: int = 2, L: int = 6, Q: int = 16, T: int = 8, D: int = 256) -> DecoderTrajectory:
    g = torch.Generator().manual_seed(2026)
    boxes = torch.rand((B, L, Q, 4), generator=g) * 0.4 + 0.3
    # Make query 0 & query 1 overlap at Layer 6 (duplicate test), with query 0 higher-scoring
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
    return DecoderTrajectory(
        layer_logits=logits,
        layer_boxes=boxes,
        layer_hidden_states=hidden,
        init_reference_points=boxes[:, 0],
        text_token_mask=mask,
    )


def test_exact_param_counts_and_nan_safety() -> None:
    tiny = GeoIoUTinyHead()
    res = GeoIoUResidualHead(d_model=256)
    assert count_trainable_params(tiny) == 2318, f"Expected 2318 params, got {count_trainable_params(tiny)}"
    assert count_trainable_params(res) == 12531, f"Expected 12531 params, got {count_trainable_params(res)}"

    traj = _make_synthetic_trajectory()
    u_tiny = tiny(traj)
    u_res = res(traj)
    assert u_tiny.shape == (2, 16) and u_res.shape == (2, 16)
    assert torch.isfinite(u_tiny).all() and torch.isfinite(u_res).all()
    assert ((u_tiny > 0.0) & (u_tiny < 1.0)).all()
    assert ((u_res > 0.0) & (u_res < 1.0)).all()

    # Verify duplicate IoU feature (#20: dom_iou) is > 0.80 for dominated query 1 and 0.0 for dominant query 0
    x24, _, _ = extract_geometric_competition_24d(traj)
    assert float(x24[0, 0, 20].item()) == 0.0
    assert float(x24[0, 1, 20].item()) > 0.80


def test_exact_o256_orthogonal_rotation_and_padding_invariance() -> None:
    torch.manual_seed(42)
    tiny = GeoIoUTinyHead().eval()
    traj = _make_synthetic_trajectory(B=2, L=6, Q=12, T=8, D=256)

    # 1. Random orthogonal rotation R in O(256) applied to all hidden states
    q_orth, _ = torch.linalg.qr(torch.randn(256, 256))
    rot_hidden = torch.matmul(traj.layer_hidden_states, q_orth)
    traj_rot = DecoderTrajectory(
        layer_logits=traj.layer_logits.clone(),
        layer_boxes=traj.layer_boxes.clone(),
        layer_hidden_states=rot_hidden,
        init_reference_points=traj.init_reference_points.clone(),
        text_token_mask=traj.text_token_mask.clone(),
    )
    with torch.no_grad():
        u_orig = tiny(traj)
        u_rot = tiny(traj_rot)
    max_rot_diff = float((u_orig - u_rot).abs().max().item())
    assert max_rot_diff < 1e-5, f"GeoIoUTinyHead violated O(256) invariance: max diff = {max_rot_diff}"

    # 2. Appending 64 masked padding tokens (T_valid=8 vs T_padded=72 invariance)
    pad_logits = torch.full((2, 6, 12, 64), float("-inf"))
    pad_mask = torch.zeros((2, 64), dtype=torch.bool)
    traj_padded = DecoderTrajectory(
        layer_logits=torch.cat([traj.layer_logits, pad_logits], dim=-1),
        layer_boxes=traj.layer_boxes.clone(),
        layer_hidden_states=traj.layer_hidden_states.clone(),
        init_reference_points=traj.init_reference_points.clone(),
        text_token_mask=torch.cat([traj.text_token_mask, pad_mask], dim=-1),
    )
    with torch.no_grad():
        u_pad = tiny(traj_padded)
    max_pad_diff = float((u_orig - u_pad).abs().max().item())
    assert max_pad_diff < 1e-6, f"Token padding changed predictions: max diff = {max_pad_diff}"

    # 3. Appending low-confidence background queries (< 0.05) preserves active queries' features (K=180 vs Q=900)
    bg_logits = torch.full((2, 6, 20, 8), -6.0)
    bg_boxes = torch.full((2, 6, 20, 4), 0.50)
    bg_hidden = torch.randn(2, 6, 20, 256)
    traj_more_q = DecoderTrajectory(
        layer_logits=torch.cat([traj.layer_logits, bg_logits], dim=2),
        layer_boxes=torch.cat([traj.layer_boxes, bg_boxes], dim=2),
        layer_hidden_states=torch.cat([traj.layer_hidden_states, bg_hidden], dim=2),
        init_reference_points=torch.cat([traj.init_reference_points, bg_boxes[:, 0]], dim=1),
        text_token_mask=traj.text_token_mask.clone(),
    )
    with torch.no_grad():
        u_more_q = tiny(traj_more_q)[:, :12]
    max_q_diff = float((u_orig - u_more_q).abs().max().item())
    assert max_q_diff < 1e-5, f"Low-score background queries altered active features: max diff = {max_q_diff}"


def test_continuous_iou_loss_gradient_flow_and_ratio_preserving_calibration() -> None:
    traj = _make_synthetic_trajectory(B=2, L=6, Q=16, T=8, D=256)
    gt_boxes = [torch.tensor([[0.50, 0.50, 0.24, 0.24]]), torch.tensor([[0.45, 0.45, 0.20, 0.20]])]
    gt_tok = [torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]) for _ in range(2)]
    ev_tok = [torch.tensor([False, True, True, True, True, True, False, False]) for _ in range(2)]

    criterion = ContinuousIoUQualityLoss()
    for model in (GeoIoUTinyHead(), GeoIoUResidualHead(d_model=256)):
        model.train()
        u_hat = model(traj)
        losses = criterion(model, u_hat, traj, gt_boxes, gt_tok, ev_tok)
        assert torch.isfinite(losses["total_loss"])
        losses["total_loss"].backward()
        grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0

        # Inter-class ratio preservation check
        probs = torch.tensor([[0.60, 0.15, 0.03], [0.40, 0.20, 0.05]])
        u_sample = torch.tensor([0.92, 0.12])
        cal = model.calibrate_probs(probs, u_sample)
        r_before = probs[:, 0] / probs[:, 1]
        r_after = cal[:, 0] / cal[:, 1]
        assert torch.allclose(r_before, r_after, atol=1e-5)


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
            "input_ids": torch.ones((1, 8), dtype=torch.long, device=device),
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
    m, d = eval_benchmark_geo_iou("MockDomain", ds, ["helmet", "head"], _MockExtractor(), tiny, res, "cpu")
    assert set(m.keys()) == {"paper_layer6", "geo_iou_tiny_1x", "geo_iou_residual_1x"}
    assert "geo_iou_residual_quality_buckets" in d

    summary = {
        "params": {"paper_layer6": 0, "geo_iou_tiny": 2318, "geo_iou_residual": 12531},
        "benchmarks": {"COCO-80 (Paper Table 3)": m, "ODinW-HardHat (Paper Tab.14)": m},
        "diagnostics": {"COCO-80 (Paper Table 3)": d, "ODinW-HardHat (Paper Tab.14)": d},
    }
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "geo_iou_ablation.png"
        save_geo_iou_figure(summary, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000


if __name__ == "__main__":
    test_exact_param_counts_and_nan_safety()
    test_exact_o256_orthogonal_rotation_and_padding_invariance()
    test_continuous_iou_loss_gradient_flow_and_ratio_preserving_calibration()
    test_end_to_end_mock_eval_and_figure()
    print("All Scheme 1 GeoIoU tests passed!")
