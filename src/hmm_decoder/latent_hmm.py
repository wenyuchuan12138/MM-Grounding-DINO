"""Latent-State HMM-Grounding-DINO: Step 1 Pure 3-State Hidden Markov Cross-Layer Decoder.

Treats the 6 frozen decoder layers as sequential noisy observations ``o_q^(1..6)`` of
an unobserved discrete latent object state:
    s_0 : Background / Hallucination   (noise-absorbing state)
    s_1 : Transient / Ambiguous        (intermediate / occluded state)
    s_2 : Converged Object Entity      (target-absorbing state)

Zero external multi-view crops, zero horizontal flip TTA, zero WBF, zero video heuristics.
Runs in ONE single forward pass (1x speed) and is 100% category-agnostic open-vocabulary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn

from src.utils.geometry import paired_nwd_cxcywh


@dataclass
class LatentHMMConfig:
    """Analytical 3-state HMM prior, transition dynamics, and Gaussian emission parameters."""

    # Row-stochastic 3x3 transition matrix A[s_prev, s_next] for (s0, s1, s2)
    transition_matrix: tuple[tuple[float, float, float], ...] = (
        (0.78, 0.20, 0.02),  # s0: Background mostly stays background
        (0.24, 0.44, 0.32),  # s1: Transient resolves into object or background
        (0.02, 0.12, 0.86),  # s2: Converged object strongly persists
    )
    init_prior: tuple[float, float, float] = (0.65, 0.30, 0.05)
    layer_depth_weights: tuple[float, ...] = (0.0, 0.0, 0.05, 0.20, 0.35, 0.40)
    sigma_grid: float = 0.012
    belief_score_beta: float = 0.25

    # Category-agnostic emission Gaussians: (mu_p, std_p, mu_g, std_g, mu_c, std_c)
    emit_s0: tuple[float, float, float, float, float, float] = (0.04, 0.09, 0.55, 0.30, 0.60, 0.28)
    emit_s1: tuple[float, float, float, float, float, float] = (0.18, 0.14, 0.72, 0.20, 0.75, 0.20)
    emit_s2: tuple[float, float, float, float, float, float] = (0.45, 0.18, 0.96, 0.10, 0.96, 0.10)
    s2_prob_cap: float = 0.45

    def validate(self) -> None:
        if len(self.init_prior) != 3 or abs(sum(self.init_prior) - 1.0) > 1e-5:
            raise ValueError(f"init_prior must have 3 elements summing to 1.0, got {self.init_prior}")
        if len(self.transition_matrix) != 3:
            raise ValueError("transition_matrix must be 3x3")
        for r_idx, row in enumerate(self.transition_matrix):
            if len(row) != 3 or abs(sum(row) - 1.0) > 1e-5:
                raise ValueError(f"transition_matrix row {r_idx} must sum to 1.0, got {row}")


@dataclass
class LatentHMMOutput:
    """Outputs of the 3-state forward HMM filter over decoder depth."""

    boxes_cxcywh: torch.Tensor       # (Q, 4) belief-gated fused normalized cxcywh boxes
    phrase_probs: torch.Tensor       # (Q, C) belief-gated calibrated phrase probabilities
    state_posteriors: torch.Tensor   # (L, Q, 3) normalized forward beliefs alpha^(l)(s)
    layer_weights: torch.Tensor      # (L, Q) normalized cross-layer belief fusion weights
    converged_belief: torch.Tensor   # (Q,) final-layer alpha^(L)(s2)


def _gauss_logpdf(x: torch.Tensor, mu: float, std: float) -> torch.Tensor:
    inv_std = 1.0 / max(std, 1e-4)
    z = (x - mu) * inv_std
    return -0.5 * z * z - math.log(max(std, 1e-4))


class LatentHMMDecoder(nn.Module):
    """Exact log-space Forward Algorithm 3-State HMM over MM-Grounding-DINO decoder layers."""

    def __init__(self, config: LatentHMMConfig | None = None) -> None:
        super().__init__()
        self.config = config or LatentHMMConfig()
        self.config.validate()

        pi = torch.tensor(self.config.init_prior, dtype=torch.float32).clamp(min=1e-6)
        trans = torch.tensor(self.config.transition_matrix, dtype=torch.float32).clamp(min=1e-6)
        self.register_buffer("log_pi", torch.log(pi / pi.sum()))
        self.register_buffer("log_A", torch.log(trans / trans.sum(dim=-1, keepdim=True)))

    def _compute_depth_weights(self, num_layers: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cfg_w = self.config.layer_depth_weights
        if len(cfg_w) == num_layers:
            w = torch.tensor(cfg_w, device=device, dtype=dtype)
        else:
            w = torch.linspace(0.05, 1.0, steps=num_layers, device=device, dtype=dtype)
        return w / w.sum().clamp(min=1e-6)

    def _compute_log_emissions(
        self,
        layer_boxes: torch.Tensor,         # (L, Q, 4) normalized cxcywh
        layer_phrase_probs: torch.Tensor,  # (L, Q, C) per-layer phrase probabilities
    ) -> torch.Tensor:
        """Compute category-agnostic Gaussian log-emissions (L, Q, 3) over (p_l, g_l, c_l)."""
        L, Q, _ = layer_boxes.shape
        device = layer_boxes.device
        boxes_f = layer_boxes.float()
        probs_f = layer_phrase_probs.float().clamp(0.0, 1.0)

        p_peak = probs_f.max(dim=-1).values  # (L, Q)

        g_list: list[torch.Tensor] = [torch.full((Q,), 0.70, device=device, dtype=torch.float32)]
        c_list: list[torch.Tensor] = [torch.full((Q,), 0.70, device=device, dtype=torch.float32)]
        for l_idx in range(1, L):
            nwd = paired_nwd_cxcywh(boxes_f[l_idx], boxes_f[l_idx - 1], sigma_grid=self.config.sigma_grid)
            g_list.append(nwd.clamp(0.0, 1.0))
            max_diff = (probs_f[l_idx] - probs_f[l_idx - 1]).abs().max(dim=-1).values
            c_list.append((1.0 - 0.5 * max_diff).clamp(0.0, 1.0))

        g_stab = torch.stack(g_list, dim=0)  # (L, Q)
        c_cons = torch.stack(c_list, dim=0)  # (L, Q)

        m0p, s0p, m0g, s0g, m0c, s0c = self.config.emit_s0
        m1p, s1p, m1g, s1g, m1c, s1c = self.config.emit_s1
        m2p, s2p, m2g, s2g, m2c, s2c = self.config.emit_s2

        ll_s0 = _gauss_logpdf(p_peak, m0p, s0p) + _gauss_logpdf(g_stab, m0g, s0g) + _gauss_logpdf(c_cons, m0c, s0c)
        ll_s1 = _gauss_logpdf(p_peak, m1p, s1p) + _gauss_logpdf(g_stab, m1g, s1g) + _gauss_logpdf(c_cons, m1c, s1c)
        p_s2 = p_peak.clamp(max=self.config.s2_prob_cap)
        ll_s2 = _gauss_logpdf(p_s2, m2p, s2p) + _gauss_logpdf(g_stab, m2g, s2g) + _gauss_logpdf(c_cons, m2c, s2c)

        return torch.stack([ll_s0, ll_s1, ll_s2], dim=-1)  # (L, Q, 3)

    def forward_filter(
        self,
        layer_boxes: torch.Tensor,         # (L, Q, 4)
        layer_phrase_probs: torch.Tensor,  # (L, Q, C)
    ) -> LatentHMMOutput:
        """Run exact log-space HMM forward filtering and belief-gated cross-layer fusion."""
        if layer_boxes.ndim != 3 or layer_phrase_probs.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (L, Q, 4) and (L, Q, C), got {layer_boxes.shape} and {layer_phrase_probs.shape}"
            )
        L = layer_boxes.shape[0]
        device = layer_boxes.device
        boxes_f = layer_boxes.float()
        probs_f = layer_phrase_probs.float().clamp(0.0, 1.0)

        log_pi = self.log_pi.to(device=device, dtype=torch.float32)  # (3,)
        log_A = self.log_A.to(device=device, dtype=torch.float32)    # (3, 3)
        log_emit = self._compute_log_emissions(boxes_f, probs_f)     # (L, Q, 3)

        posteriors: list[torch.Tensor] = []
        log_alpha = log_pi.unsqueeze(0) + log_emit[0]  # (Q, 3)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        posteriors.append(log_alpha.exp())

        for l_idx in range(1, L):
            # Exact HMM forward step: sum_{s} alpha^(l-1)(s) * A(s -> s')
            log_pred = torch.logsumexp(log_alpha.unsqueeze(-1) + log_A.unsqueeze(0), dim=-2)  # (Q, 3)
            log_alpha = log_pred + log_emit[l_idx]
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            posteriors.append(log_alpha.exp())

        state_posteriors = torch.stack(posteriors, dim=0)  # (L, Q, 3)
        s2_belief = state_posteriors[:, :, 2]              # (L, Q)

        depth_w = self._compute_depth_weights(L, device=device, dtype=torch.float32)  # (L,)
        raw_w = depth_w.unsqueeze(-1) * (0.15 + 0.85 * s2_belief)
        layer_weights = raw_w / raw_w.sum(dim=0, keepdim=True).clamp(min=1e-6)  # (L, Q)

        fused_boxes = (layer_weights.unsqueeze(-1) * boxes_f).sum(dim=0)  # (Q, 4)
        fused_probs = (layer_weights.unsqueeze(-1) * probs_f).sum(dim=0)  # (Q, C)

        converged_belief = s2_belief[-1]  # (Q,)
        beta = float(self.config.belief_score_beta)
        mod = (1.0 - beta) + beta * converged_belief
        gated_probs = (fused_probs * mod.unsqueeze(-1)).clamp(0.0, 1.0)

        return LatentHMMOutput(
            boxes_cxcywh=fused_boxes,
            phrase_probs=gated_probs,
            state_posteriors=state_posteriors,
            layer_weights=layer_weights,
            converged_belief=converged_belief,
        )

    @staticmethod
    def decode_paper_layer6(
        layer_boxes: torch.Tensor,         # (L, Q, 4)
        layer_phrase_probs: torch.Tensor,  # (L, Q, C)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ablation Baseline 1: Original MM-Grounding-DINO (last layer only)."""
        return layer_boxes[-1].float(), layer_phrase_probs[-1].float().clamp(0.0, 1.0)

    @staticmethod
    def decode_naive_layer_avg(
        layer_boxes: torch.Tensor,         # (L, Q, 4)
        layer_phrase_probs: torch.Tensor,  # (L, Q, C)
        layers: Sequence[int] = (3, 4, 5),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ablation Baseline 2: Uniform average over Layers 4-6 (no Markov state/transition)."""
        max_l = layer_boxes.shape[0]
        valid = [l for l in layers if 0 <= l < max_l] or [max_l - 1]
        idx = torch.tensor(valid, device=layer_boxes.device, dtype=torch.long)
        return (
            layer_boxes.index_select(0, idx).float().mean(dim=0),
            layer_phrase_probs.index_select(0, idx).float().clamp(0.0, 1.0).mean(dim=0),
        )
