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
