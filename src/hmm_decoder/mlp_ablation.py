"""Parameter-Matched Non-Markov 3-Class MLP Baselines (~42.9K params) for Markov Existence Ablation.

Tests whether the explicit 3-state Markov transition matrix ``A_theta`` and exact
Forward-Backward recursion (``alpha, beta, gamma``) provide genuine structural benefits over
parameter-matched 3-class MLPs trained with the EXACT same inputs, 1-to-1 Hungarian 3-state
assignment, Pairwise AP Ranking Loss, learnable bounded ``cal_beta``, and downstream ``s1``-POMDP:

  1. ``MemorylessLayerMLPDecoder`` (42,948 params vs. Neural-HMM 42,960 params):
     Identical per-layer encoder and emission head down to the neuron, removing ONLY the 12
     Markov parameters (``pi, A_theta``) and Forward-Backward recursion.
  2. ``PlainConcatMLPDecoder`` (42,887 params vs. Neural-HMM 42,960 params):
     Concatenates all 6 decoder layers simultaneously into a standard dense multi-layer
     perceptron outputting 3-class state probabilities ``[P(s0), P(s1), P(s2)]`` without
     any Markov transition constraint or Forward-Backward message passing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.hmm_decoder.neural_hmm import (
    NeuralHMMOutput,
    NeuralLatentHMMDecoder,
    extract_trajectory_kinematics,
    stabilize_early_converged_boxes,
)


class MemorylessLayerMLPDecoder(nn.Module):
    """Per-layer independent 3-class MLP (42,948 params): Neural-HMM minus (pi, A_theta, Forward-Backward)."""

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 64,
        sigma_grid: float = 0.012,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sigma_grid = float(sigma_grid)
        self.raw_cal_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.h_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, hidden_dim),
            nn.GELU(),
        )
        self.dh_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, hidden_dim),
            nn.GELU(),
        )
        self.emit_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 9, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def get_cal_beta(self) -> torch.Tensor:
        return 0.32 * torch.sigmoid(self.raw_cal_beta)

    calibrate_phrase_probs = staticmethod(NeuralLatentHMMDecoder.calibrate_phrase_probs)

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh, kin_feats = extract_trajectory_kinematics(traj, sigma_grid=self.sigma_grid)
        emit_in = torch.cat([self.h_proj(hidden), self.dh_proj(dh), kin_feats], dim=-1)
        posteriors = F.softmax(self.emit_head(emit_in), dim=-1)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, posteriors, sigma_grid=self.sigma_grid)

        last_post = posteriors[:, -1]
        dummy_A = torch.eye(3, device=boxes.device, dtype=torch.float32)
        return NeuralHMMOutput(
            state_posteriors=posteriors,
            smoothed_posteriors=posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=last_post[:, :, 2],
            transient_belief=last_post[:, :, 1],
            background_belief=last_post[:, :, 0],
            transition_matrix=dummy_A,
        )


class PlainConcatMLPDecoder(nn.Module):
    """6-Layer Trajectory Concatenation 3-Class MLP (42,887 params vs. Neural-HMM 42,960 params).

    Sees all 6 decoder layers concatenated simultaneously through a dense MLP, outputting
    normalized 3-class probabilities ``[P(s0), P(s1), P(s2)]`` with zero Markov transition
    matrix ``A_theta`` and zero Forward-Backward recursion.
    """

    def __init__(
        self,
        d_model: int = 256,
        proj_dim: int = 36,
        mlp_hidden: int = 46,
        num_layers: int = 6,
        sigma_grid: float = 0.012,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.proj_dim = int(proj_dim)
        self.num_layers = int(num_layers)
        self.sigma_grid = float(sigma_grid)
        self.raw_cal_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.h_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.proj_dim),
            nn.GELU(),
        )
        self.dh_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.proj_dim),
            nn.GELU(),
        )
        self.kin_norm = nn.LayerNorm(9)

        per_layer_dim = self.proj_dim * 2 + 9
        flat_dim = self.num_layers * per_layer_dim
        self.mlp = nn.Sequential(
            nn.Linear(flat_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, self.num_layers * 3),
        )

    def get_cal_beta(self) -> torch.Tensor:
        return 0.32 * torch.sigmoid(self.raw_cal_beta)

    calibrate_phrase_probs = staticmethod(NeuralLatentHMMDecoder.calibrate_phrase_probs)

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh, kin_feats = extract_trajectory_kinematics(traj, sigma_grid=self.sigma_grid)
        B, L, Q, _ = boxes.shape

        per_layer = torch.cat([self.h_proj(hidden), self.dh_proj(dh), self.kin_norm(kin_feats)], dim=-1)
        # Shape: (B, Q, L, C)
        bq_lc = per_layer.permute(0, 2, 1, 3)
        if L != self.num_layers:
            c_dim = bq_lc.shape[-1]
            bq_cl = bq_lc.reshape(B * Q, L, c_dim).permute(0, 2, 1)
            bq_cl = F.interpolate(bq_cl, size=self.num_layers, mode="linear", align_corners=False)
            flat_in = bq_cl.permute(0, 2, 1).reshape(B, Q, self.num_layers * c_dim)
            raw_out = self.mlp(flat_in).view(B * Q, self.num_layers, 3).permute(0, 2, 1)
            raw_out = F.interpolate(raw_out, size=L, mode="linear", align_corners=False)
            logits_blq3 = raw_out.permute(0, 2, 1).view(B, Q, L, 3).permute(0, 2, 1, 3)
        else:
            flat_in = bq_lc.reshape(B, Q, self.num_layers * bq_lc.shape[-1])
            logits_blq3 = self.mlp(flat_in).view(B, Q, self.num_layers, 3).permute(0, 2, 1, 3)

        posteriors = F.softmax(logits_blq3, dim=-1)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, posteriors, sigma_grid=self.sigma_grid)

        last_post = posteriors[:, -1]
        dummy_A = torch.eye(3, device=boxes.device, dtype=torch.float32)
        return NeuralHMMOutput(
            state_posteriors=posteriors,
            smoothed_posteriors=posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=last_post[:, :, 2],
            transient_belief=last_post[:, :, 1],
            background_belief=last_post[:, :, 0],
            transition_matrix=dummy_A,
        )
