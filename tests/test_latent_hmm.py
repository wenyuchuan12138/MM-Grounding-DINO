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
    assert torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-5)
    assert torch.allclose(out.transition_matrix.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(out.converged_belief, out.state_posteriors[:, -1, :, 2], atol=1e-6)
    assert torch.allclose(out.transient_belief, out.state_posteriors[:, -1, :, 1], atol=1e-6)

    # Gentle calibration with beta=0.0 must leave probabilities strictly unchanged
    raw_p = torch.rand(Q, 4)
    assert torch.allclose(model.calibrate_phrase_probs(raw_p, out.converged_belief[0], beta=0.0), raw_p, atol=1e-6)

    # Gradient flow through strict 1-to-1 Hungarian NeuralHMMLoss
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
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()

    assert model.log_A_raw.grad is not None and float(model.log_A_raw.grad.abs().sum()) > 0.0
    assert model.emit_head[-1].weight.grad is not None and float(model.emit_head[-1].weight.grad.abs().sum()) > 0.0

    # s1-driven POMDP ROI selection must focus on s1 cluster and ignore s0/s2 clusters
    syn_boxes = torch.zeros(6, 12, 4)
    syn_boxes[:, :4, :] = torch.tensor([0.20, 0.25, 0.05, 0.05])  # top-left s1 cluster
    syn_boxes[:, 4:8, :] = torch.tensor([0.80, 0.80, 0.05, 0.05])  # bottom-right s2 cluster
    syn_boxes[:, 8:, :] = torch.tensor([0.80, 0.20, 0.05, 0.05])  # top-right s0 cluster
    syn_post = torch.zeros(6, 12, 3)
    syn_post[:, :4, 1] = 0.85; syn_post[:, :4, 0] = 0.10; syn_post[:, :4, 2] = 0.05
    syn_post[:, 4:8, 2] = 0.95; syn_post[:, 4:8, 1] = 0.03; syn_post[:, 4:8, 0] = 0.02
    syn_post[:, 8:, 0] = 0.95; syn_post[:, 8:, 1] = 0.03; syn_post[:, 8:, 2] = 0.02

    rois = select_hmm_s1_macro_rois(syn_boxes, syn_post, max_rois=2, roi_frac=0.54, min_cluster_energy=0.45)
    assert len(rois) == 1
    rx1, ry1, rx2, ry2 = rois[0]
    assert rx1 <= 0.20 <= rx2 and ry1 <= 0.25 <= ry2
