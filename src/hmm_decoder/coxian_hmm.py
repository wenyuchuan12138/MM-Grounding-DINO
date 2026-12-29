"""Route A: 9-Phase Balanced Coxian Inhomogeneous HMM (~42.4K params) & Matched 18-D Baselines.

Cures all three structural bottlenecks diagnosed in the homogeneous 3-state Neural-HMM:
  1. **Dobrushin Forgetting & 2-Scalar Bottleneck -> 9-Phase Balanced Coxian Markov Chain**:
     Partitions each macro-state ``s_m in {s0, s1, s2}`` into 3 ordered asymmetric Coxian
     dwell/convergence phases (``M = 9`` Markov states, zero RNN/GRU), aggregated back to
     ``{s0, s1, s2}`` by the exact Law of Total Probability.
  2. **Homogeneous Constant Matrix Rigidity -> Input-Conditioned Dynamic Transitions**:
     Row-stochastic step transition matrices ``A_q^(l)(u_q^(l), u_q^(l-1))`` are dynamically
     generated purely from ``O(256)``-invariant trajectory & spatial-competition kinematics
     plus magnitude-preserving relative feature velocity ``dh_rel`` (zero static ``h_l``
     contamination inside transitions, plus bounded semantic residual in emission).
  3. **Physical Layer-Wise Trajectory Supervision & 3-State Bounded Calibration**:
     Supervises intermediate smoothed posteriors ``gamma^(l)`` against the query's actual
     physical convergence IoU at layer ``l`` and learns distinct ``(beta_0, beta_1)``
     suppression factors for ``s0`` (background) vs. ``s1`` (duplicate competitors).

All four compared architectures in this module share the EXACT same 18-D feature extractor,
~42.4K-42.9K parameter budget, physical trajectory loss, and 3-state calibration interface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.hmm_decoder.neural_hmm import (
    NeuralHMMOutput,
    NeuralLatentHMMDecoder,
    _sanitize_logits,
    stabilize_early_converged_boxes,
)
from src.utils.geometry import binary_entropy, box_cxcywh_to_xyxy, paired_nwd_cxcywh, pairwise_iou_xyxy


COXIAN_9PHASE_INIT_A = (
    # s0 phases (0: quiet_bg, 1: drift_bg, 2: boundary_bg) | s1 phases (3: enter, 4: approach, 5: dup_trap) | s2 phases (6: lock1, 7: lock2, 8: verified)
    (0.720, 0.140, 0.040, 0.060, 0.020, 0.010, 0.005, 0.003, 0.002),
    (0.240, 0.500, 0.100, 0.100, 0.030, 0.020, 0.005, 0.003, 0.002),
    (0.180, 0.220, 0.420, 0.100, 0.040, 0.030, 0.005, 0.003, 0.002),
    (0.160, 0.100, 0.060, 0.300, 0.240, 0.060, 0.060, 0.015, 0.005),
    (0.050, 0.050, 0.040, 0.100, 0.300, 0.100, 0.240, 0.100, 0.020),
    (0.080, 0.080, 0.080, 0.060, 0.080, 0.560, 0.035, 0.015, 0.010),
    (0.015, 0.015, 0.010, 0.030, 0.070, 0.050, 0.320, 0.380, 0.110),
    (0.008, 0.007, 0.005, 0.010, 0.030, 0.030, 0.100, 0.360, 0.450),
    (0.004, 0.003, 0.003, 0.005, 0.015, 0.020, 0.030, 0.120, 0.800),
)

COXIAN_9PHASE_INIT_PI = (0.380, 0.180, 0.090, 0.140, 0.100, 0.060, 0.030, 0.015, 0.005)


def extract_coupled_kinematics_18d(
    traj: DecoderTrajectory,
    sigma_grid: float = 0.012,
    competitor_min_score: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract 18-D O(256)-invariant coupled spatial-depth kinematics + RMS-scaled dh_rel.

    Notice ``competitor_min_score=0.05`` ensures spatial competition statistics (``max_nei_p``,
    ``dom_margin``, ``weighted_crowd``) are strictly invariant between top-K=180 cached training
    trajectories and full Q=900 evaluation trajectories.
    """
    if traj.layer_hidden_states is None:
        raise ValueError("DecoderTrajectory requires layer_hidden_states (B, L, Q, D).")

    boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
    hidden = traj.layer_hidden_states.float()
    logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)
    B, L, Q, T = logits.shape
    d_model = int(hidden.shape[-1])
    device = logits.device

    probs = torch.sigmoid(logits)
    if T >= 2:
        top2 = torch.topk(probs, k=2, dim=-1).values
        p_peak = top2[..., 0]
        sem_margin = (top2[..., 0] - top2[..., 1]).clamp(0.0, 1.0)
    else:
        p_peak = probs.max(dim=-1).values
        sem_margin = p_peak

    ent = binary_entropy(p_peak.clamp(1e-6, 1.0 - 1e-6))
    log_area = torch.log((boxes[..., 2] * boxes[..., 3]).clamp(min=1e-6))

    p_norm = probs.clamp(min=1e-6)
    if traj.text_token_mask is not None:
        m = traj.text_token_mask.bool().view(B, 1, 1, T)
        p_norm = p_norm.masked_fill(~m, 1e-6)
    p_norm = p_norm / p_norm.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    log_p_norm = torch.log(p_norm)

    nwd1_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
    nwd2_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
    cons_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
    kl_list = [torch.zeros((B, Q), device=device, dtype=torch.float32)]
    dp_list = [torch.zeros((B, Q), device=device, dtype=torch.float32)]
    hcos_list = [torch.ones((B, Q), device=device, dtype=torch.float32)]
    hstab_list = [torch.ones((B, Q), device=device, dtype=torch.float32)]
    dh_rel_list = [torch.zeros((B, Q, d_model), device=device, dtype=torch.float32)]

    for l_idx in range(1, L):
        nwd1 = paired_nwd_cxcywh(boxes[:, l_idx], boxes[:, l_idx - 1], sigma_grid=sigma_grid).clamp(0.0, 1.0)
        nwd2 = paired_nwd_cxcywh(boxes[:, l_idx], boxes[:, max(0, l_idx - 2)], sigma_grid=sigma_grid).clamp(0.0, 1.0)
        nwd1_list.append(nwd1)
        nwd2_list.append(nwd2)

        diff_p = (probs[:, l_idx] - probs[:, l_idx - 1]).abs().max(dim=-1).values
        cons_list.append((1.0 - 0.5 * diff_p).clamp(0.0, 1.0))

        pl, pp = p_norm[:, l_idx], p_norm[:, l_idx - 1]
        lpl, lpp = log_p_norm[:, l_idx], log_p_norm[:, l_idx - 1]
        kl_sym = 0.5 * ((pl * (lpl - lpp)).sum(dim=-1) + (pp * (lpp - lpl)).sum(dim=-1))
        kl_list.append(kl_sym.clamp(0.0, 2.0))

        dp_list.append((p_peak[:, l_idx] - p_peak[:, l_idx - 1]).clamp(-1.0, 1.0))

        hl, hp = hidden[:, l_idx], hidden[:, l_idx - 1]
        raw_dh = hl - hp
        rms_h = torch.sqrt((hl * hl).mean(dim=-1, keepdim=True) + 1e-6)
        dh_rel = (raw_dh / rms_h).clamp(-10.0, 10.0)
        dh_rel_list.append(dh_rel)

        hcos_list.append(F.cosine_similarity(hl, hp, dim=-1, eps=1e-6).clamp(-1.0, 1.0))
        hstab_list.append(torch.exp(-torch.sqrt((dh_rel * dh_rel).mean(dim=-1) + 1e-8)).clamp(0.0, 1.0))

    # Coupled spatial competition field across overlapping queries (K=180 vs Q=900 invariant!)
    b_flat = box_cxcywh_to_xyxy(boxes.reshape(B * L, Q, 4))
    lt = torch.maximum(b_flat[:, :, None, :2], b_flat[:, None, :, :2])
    rb = torch.minimum(b_flat[:, :, None, 2:], b_flat[:, None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_flat = (b_flat[..., 2] - b_flat[..., 0]).clamp(min=0.0) * (b_flat[..., 3] - b_flat[..., 1]).clamp(min=0.0)
    union = (area_flat[:, :, None] + area_flat[:, None, :] - inter).clamp(min=1e-6)
    iou_qq = (inter / union).view(B, L, Q, Q)

    eye = torch.eye(Q, dtype=torch.bool, device=device).view(1, 1, Q, Q)
    active_nei = (p_peak >= competitor_min_score).unsqueeze(-2)  # (B, L, 1, Q)
    overlap_mask = (iou_qq >= 0.35) & (~eye) & active_nei
    p_nei = p_peak.unsqueeze(-2).expand(B, L, Q, Q).masked_fill(~overlap_mask, 0.0)
    max_nei_p = p_nei.max(dim=-1).values
    dom_margin = (p_peak - max_nei_p).clamp(-1.0, 1.0)
    weighted_crowd = torch.log1p(p_nei.sum(dim=-1))

    # O(256)-invariant cross-layer self-similarity Gram anchors
    h_norm = F.normalize(hidden, dim=-1, eps=1e-6)
    cos_first = (h_norm * h_norm[:, 0:1]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_last = (h_norm * h_norm[:, -1:]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_2step_list = [torch.ones((B, Q), device=device, dtype=torch.float32)]
    for l_idx in range(1, L):
        cos_2step_list.append((h_norm[:, l_idx] * h_norm[:, max(0, l_idx - 2)]).sum(dim=-1).clamp(-1.0, 1.0))

    kin18 = torch.stack(
        [
            p_peak,
            ent,
            torch.stack(nwd1_list, dim=1),
            torch.stack(nwd2_list, dim=1),
            torch.stack(cons_list, dim=1),
            log_area,
            torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32).view(1, L, 1).expand(B, L, Q),
            sem_margin,
            torch.stack(kl_list, dim=1),
            torch.stack(dp_list, dim=1),
            torch.stack(hcos_list, dim=1),
            torch.stack(hstab_list, dim=1),
            max_nei_p,
            dom_margin,
            weighted_crowd,
            cos_first,
            cos_last,
            torch.stack(cos_2step_list, dim=1),
        ],
        dim=-1,
    )  # (B, L, Q, 18)
    return boxes, hidden, torch.stack(dh_rel_list, dim=1), kin18


class CalibratedThreeStateBase(nn.Module):
    """Shared 3-state bounded Bayesian calibration base for HMM & MLP ablation models."""

    def __init__(self, sigma_grid: float = 0.012) -> None:
        super().__init__()
        self.sigma_grid = float(sigma_grid)
        self.raw_cal_betas = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def get_cal_betas(self) -> tuple[torch.Tensor, torch.Tensor]:
        betas = 0.40 * torch.sigmoid(self.raw_cal_betas)
        return betas[0], betas[1]

    def get_cal_beta(self) -> torch.Tensor:
        b0, b1 = self.get_cal_betas()
        return 0.5 * (b0 + b1)

    def mod_factor(self, last_posteriors: torch.Tensor) -> torch.Tensor:
        """Compute per-query multiplier 1 - beta_0 * P(s0) - beta_1 * P(s1) in [0.20, 1.00]."""
        b0, b1 = self.get_cal_betas()
        return (1.0 - b0 * last_posteriors[..., 0] - b1 * last_posteriors[..., 1]).clamp(0.20, 1.0)

    def calibrate_with_posteriors(
        self,
        phrase_probs: torch.Tensor,
        last_posteriors: torch.Tensor,
    ) -> torch.Tensor:
        mod = self.mod_factor(last_posteriors.float())
        return (phrase_probs.float() * mod.unsqueeze(-1)).clamp(0.0, 1.0)

    calibrate_phrase_probs = staticmethod(NeuralLatentHMMDecoder.calibrate_phrase_probs)


def aggregate_coxian_9to3_transition(micro_A: torch.Tensor) -> torch.Tensor:
    """Coarse-grain a (..., 9, 9) row-stochastic Coxian transition matrix into an exact (..., 3, 3) macro matrix."""
    lead = micro_A.shape[:-2]
    reshaped = micro_A.view(*lead, 3, 3, 3, 3)
    macro = reshaped.sum(dim=-1).mean(dim=-2)
    return macro / macro.sum(dim=-1, keepdim=True).clamp(min=1e-6)


class CoxianInhomogeneousHMMDecoder(CalibratedThreeStateBase):
    """Route A: 9-Phase Balanced Coxian Inhomogeneous HMM (42,400 params, ZERO RNN/GRU)."""

    def __init__(
        self,
        d_model: int = 256,
        max_shift: float = 2.8,
        sigma_grid: float = 0.012,
        dropout: float = 0.10,
    ) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.d_model = int(d_model)
        self.num_phases = 9
        self.max_shift = float(max_shift)

        cox_a = torch.tensor(COXIAN_9PHASE_INIT_A, dtype=torch.float32).clamp(min=1e-4)
        cox_a = cox_a / cox_a.sum(dim=-1, keepdim=True)
        cox_pi = torch.tensor(COXIAN_9PHASE_INIT_PI, dtype=torch.float32).clamp(min=1e-4)
        cox_pi = cox_pi / cox_pi.sum()

        self.log_A_raw = nn.Parameter(torch.log(cox_a))
        self.log_pi_raw = nn.Parameter(torch.log(cox_pi))
        self.register_buffer("prior_A", cox_a)

        # Pure O(256)-invariant dynamics encoders (drive all transitions + primary emissions)
        self.kn = nn.Sequential(
            nn.LayerNorm(18),
            nn.Linear(18, 56),
            nn.GELU(),
            nn.Linear(56, 56),
            nn.GELU(),
        )
        self.dh_proj = nn.Sequential(
            nn.Linear(self.d_model, 22),
            nn.GELU(),
        )

        # Heavily regularized, bounded semantic residual (cannot hijack OOD transitions!)
        self.h_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(0.35),
            nn.Linear(self.d_model, 16),
            nn.GELU(),
        )
        self.h_res_head = nn.Linear(16, self.num_phases)
        nn.init.zeros_(self.h_res_head.weight)
        nn.init.zeros_(self.h_res_head.bias)

        dyn_dim = 56 + 22  # 78-D pure domain-invariant kinematics + dh_rel
        self.emit_head = nn.Sequential(
            nn.Linear(dyn_dim * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, self.num_phases),
        )
        self.init_head = nn.Linear(dyn_dim, self.num_phases)
        self.trans_head = nn.Sequential(
            nn.Linear(dyn_dim * 2, 46),
            nn.LayerNorm(46),
            nn.GELU(),
            nn.Linear(46, self.num_phases * self.num_phases),
        )
        nn.init.normal_(self.init_head.weight, std=0.02)
        nn.init.zeros_(self.init_head.bias)
        nn.init.normal_(self.trans_head[-1].weight, std=0.02)
        nn.init.zeros_(self.trans_head[-1].bias)

    def forward_with_transitions(self, traj: DecoderTrajectory) -> tuple[NeuralHMMOutput, torch.Tensor]:
        """Run exact inhomogeneous Forward-Backward and also return per-step (B, L-1, Q, 3, 3) macro transitions."""
        boxes, hidden, dh_rel, kin18 = extract_coupled_kinematics_18d(traj, sigma_grid=self.sigma_grid)
        B, L, Q, _ = boxes.shape
        M = self.num_phases
        device = boxes.device

        u = torch.cat([self.kn(kin18), self.dh_proj(dh_rel)], dim=-1)  # (B, L, Q, 78)
        u_prev = torch.cat([u[:, 0:1], u[:, :-1]], dim=1)
        u_first = u[:, 0:1].expand_as(u)

        h_res = 0.60 * torch.tanh(self.h_res_head(self.h_proj(hidden)))
        log_emit = F.log_softmax(self.emit_head(torch.cat([u, u_prev, u_first], dim=-1)) + h_res, dim=-1)

        log_pi = F.log_softmax(
            self.log_pi_raw.view(1, 1, M) + self.max_shift * torch.tanh(self.init_head(u[:, 0])),
            dim=-1,
        )

        if L >= 2:
            tin = torch.cat([u[:, 1:], u[:, :-1]], dim=-1)
            a_delta = self.max_shift * torch.tanh(self.trans_head(tin)).view(B, L - 1, Q, M, M)
            log_A_step = F.log_softmax(self.log_A_raw.view(1, 1, 1, M, M) + a_delta, dim=-1)
        else:
            log_A_step = F.log_softmax(self.log_A_raw, dim=-1).view(1, 1, 1, M, M).expand(B, 0, Q, M, M)

        # Exact log-space Inhomogeneous Forward pass over 9 Coxian phases
        la = log_pi + log_emit[:, 0]
        la = la - torch.logsumexp(la, dim=-1, keepdim=True)
        la_list = [la]
        for l_idx in range(1, L):
            la = torch.logsumexp(la.unsqueeze(-1) + log_A_step[:, l_idx - 1], dim=-2) + log_emit[:, l_idx]
            la = la - torch.logsumexp(la, dim=-1, keepdim=True)
            la_list.append(la)
        log_alphas = torch.stack(la_list, dim=1)  # (B, L, Q, 9)

        # Exact log-space Inhomogeneous Backward pass over 9 Coxian phases
        lb_list: list[torch.Tensor | None] = [None] * L
        lb = torch.zeros((B, Q, M), device=device, dtype=torch.float32)
        lb_list[L - 1] = lb
        for l_idx in range(L - 2, -1, -1):
            term = log_A_step[:, l_idx] + (log_emit[:, l_idx + 1] + lb).unsqueeze(-2)
            lb = torch.logsumexp(term, dim=-1)
            lb = lb - lb.max(dim=-1, keepdim=True).values
            lb_list[l_idx] = lb
        log_betas = torch.stack([b for b in lb_list if b is not None], dim=1)

        # Exact Law of Total Probability aggregation: 9 Coxian micro-phases -> {s0, s1, s2}
        state_posteriors = log_alphas.exp().view(B, L, Q, 3, 3).sum(dim=-1)
        smoothed_posteriors = F.softmax(log_alphas + log_betas, dim=-1).view(B, L, Q, 3, 3).sum(dim=-1)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, smoothed_posteriors, sigma_grid=self.sigma_grid)

        base_macro_A = aggregate_coxian_9to3_transition(F.softmax(self.log_A_raw, dim=-1))
        step_macro_A = (
            aggregate_coxian_9to3_transition(log_A_step.exp())
            if L >= 2
            else base_macro_A.view(1, 1, 1, 3, 3).expand(B, 1, Q, 3, 3)
        )

        alpha_last = state_posteriors[:, -1]
        out = NeuralHMMOutput(
            state_posteriors=state_posteriors,
            smoothed_posteriors=smoothed_posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=alpha_last[:, :, 2],
            transient_belief=alpha_last[:, :, 1],
            background_belief=alpha_last[:, :, 0],
            transition_matrix=base_macro_A,
        )
        return out, step_macro_A

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        out, _ = self.forward_with_transitions(traj)
        return out


class MemorylessMLP18Decoder(CalibratedThreeStateBase):
    """Parameter-matched (~42.9K) per-layer memoryless 3-class MLP sharing identical 18-D kinematics."""

    def __init__(self, d_model: int = 256, sigma_grid: float = 0.012, dropout: float = 0.10) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.h_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.20), nn.Linear(d_model, 64), nn.GELU())
        self.dh_proj = nn.Sequential(nn.Linear(d_model, 64), nn.GELU())
        self.kn = nn.LayerNorm(18)
        self.head = nn.Sequential(
            nn.Linear(146, 62),
            nn.LayerNorm(62),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(62, 3),
        )

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh_rel, kin18 = extract_coupled_kinematics_18d(traj, sigma_grid=self.sigma_grid)
        posteriors = F.softmax(
            self.head(torch.cat([self.h_proj(hidden), self.dh_proj(dh_rel), self.kn(kin18)], dim=-1)),
            dim=-1,
        )
        stabilized_boxes = stabilize_early_converged_boxes(boxes, posteriors, sigma_grid=self.sigma_grid)
        last_p = posteriors[:, -1]
        return NeuralHMMOutput(
            state_posteriors=posteriors,
            smoothed_posteriors=posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=last_p[:, :, 2],
            transient_belief=last_p[:, :, 1],
            background_belief=last_p[:, :, 0],
            transition_matrix=torch.eye(3, device=boxes.device, dtype=torch.float32),
        )


class Concat6LMLP18Decoder(CalibratedThreeStateBase):
    """Parameter-matched (~42.7K) 6-Layer Concatenated 3-class MLP sharing identical 18-D kinematics."""

    def __init__(
        self,
        d_model: int = 256,
        proj_dim: int = 35,
        mlp_hidden: int = 44,
        num_layers: int = 6,
        sigma_grid: float = 0.012,
        dropout: float = 0.10,
    ) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.num_layers = int(num_layers)
        self.h_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.20), nn.Linear(d_model, proj_dim), nn.GELU())
        self.dh_proj = nn.Sequential(nn.Linear(d_model, proj_dim), nn.GELU())
        self.kn = nn.LayerNorm(18)
        per_layer_dim = proj_dim * 2 + 18
        self.mlp = nn.Sequential(
            nn.Linear(self.num_layers * per_layer_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, self.num_layers * 3),
        )

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh_rel, kin18 = extract_coupled_kinematics_18d(traj, sigma_grid=self.sigma_grid)
        B, L, Q, _ = boxes.shape
        per_l = torch.cat([self.h_proj(hidden), self.dh_proj(dh_rel), self.kn(kin18)], dim=-1)
        bq_lc = per_l.permute(0, 2, 1, 3)
        if L != self.num_layers:
            c_dim = bq_lc.shape[-1]
            bq_cl = F.interpolate(bq_lc.reshape(B * Q, L, c_dim).permute(0, 2, 1), size=self.num_layers, mode="linear", align_corners=False)
            flat_in = bq_cl.permute(0, 2, 1).reshape(B, Q, self.num_layers * c_dim)
            raw_out = self.mlp(flat_in).view(B * Q, self.num_layers, 3).permute(0, 2, 1)
            logits_blq3 = F.interpolate(raw_out, size=L, mode="linear", align_corners=False).permute(0, 2, 1).view(B, Q, L, 3).permute(0, 2, 1, 3)
        else:
            flat_in = bq_lc.reshape(B, Q, self.num_layers * bq_lc.shape[-1])
            logits_blq3 = self.mlp(flat_in).view(B, Q, self.num_layers, 3).permute(0, 2, 1, 3)

        posteriors = F.softmax(logits_blq3, dim=-1)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, posteriors, sigma_grid=self.sigma_grid)
        last_p = posteriors[:, -1]
        return NeuralHMMOutput(
            state_posteriors=posteriors,
            smoothed_posteriors=posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=last_p[:, :, 2],
            transient_belief=last_p[:, :, 1],
            background_belief=last_p[:, :, 0],
            transition_matrix=torch.eye(3, device=boxes.device, dtype=torch.float32),
        )


class HomogeneousMarkov18Decoder(CalibratedThreeStateBase):
    """Parameter-matched (~42.9K) Static-Matrix 3-State HMM sharing identical 18-D kinematics."""

    def __init__(self, d_model: int = 256, sigma_grid: float = 0.012, dropout: float = 0.10) -> None:
        super().__init__(sigma_grid=sigma_grid)
        init_a = torch.tensor([[0.78, 0.20, 0.02], [0.24, 0.44, 0.32], [0.02, 0.12, 0.86]], dtype=torch.float32)
        init_pi = torch.tensor([0.65, 0.30, 0.05], dtype=torch.float32)
        self.log_A_raw = nn.Parameter(torch.log(init_a))
        self.log_pi_raw = nn.Parameter(torch.log(init_pi))
        self.register_buffer("prior_A", init_a / init_a.sum(dim=-1, keepdim=True))

        self.h_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.20), nn.Linear(d_model, 64), nn.GELU())
        self.dh_proj = nn.Sequential(nn.Linear(d_model, 64), nn.GELU())
        self.kn = nn.LayerNorm(18)
        self.head = nn.Sequential(
            nn.Linear(146, 62),
            nn.LayerNorm(62),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(62, 3),
        )

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh_rel, kin18 = extract_coupled_kinematics_18d(traj, sigma_grid=self.sigma_grid)
        B, L, Q, _ = boxes.shape
        log_emit = F.log_softmax(
            self.head(torch.cat([self.h_proj(hidden), self.dh_proj(dh_rel), self.kn(kin18)], dim=-1)),
            dim=-1,
        )
        log_pi = F.log_softmax(self.log_pi_raw, dim=-1)
        log_A = F.log_softmax(self.log_A_raw, dim=-1)

        la = log_pi.view(1, 1, 3) + log_emit[:, 0]
        la = la - torch.logsumexp(la, dim=-1, keepdim=True)
        la_list = [la]
        for l_idx in range(1, L):
            la = torch.logsumexp(la.unsqueeze(-1) + log_A.view(1, 1, 3, 3), dim=-2) + log_emit[:, l_idx]
            la = la - torch.logsumexp(la, dim=-1, keepdim=True)
            la_list.append(la)
        log_alphas = torch.stack(la_list, dim=1)

        lb_list: list[torch.Tensor | None] = [None] * L
        lb = torch.zeros((B, Q, 3), device=boxes.device, dtype=torch.float32)
        lb_list[L - 1] = lb
        for l_idx in range(L - 2, -1, -1):
            lb = torch.logsumexp(log_A.view(1, 1, 3, 3) + (log_emit[:, l_idx + 1] + lb).unsqueeze(-2), dim=-1)
            lb = lb - lb.max(dim=-1, keepdim=True).values
            lb_list[l_idx] = lb
        log_betas = torch.stack([b for b in lb_list if b is not None], dim=1)

        state_posteriors = log_alphas.exp()
        smoothed_posteriors = F.softmax(log_alphas + log_betas, dim=-1)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, smoothed_posteriors, sigma_grid=self.sigma_grid)
        last_p = state_posteriors[:, -1]
        return NeuralHMMOutput(
            state_posteriors=state_posteriors,
            smoothed_posteriors=smoothed_posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=last_p[:, :, 2],
            transient_belief=last_p[:, :, 1],
            background_belief=last_p[:, :, 0],
            transition_matrix=log_A.exp(),
        )


class PhysicalTrajectoryHMMLoss(nn.Module):
    """Physical Layer-Wise 1-to-1 Trajectory Loss + Scale-Normalized Pairwise AP Ranking Loss."""

    def __init__(
        self,
        mid_layer_weight: float = 0.35,
        ranking_weight: float = 0.75,
        prior_kl_weight: float = 0.01,
        winner_min_iou: float = 0.40,
    ) -> None:
        super().__init__()
        self.mid_layer_weight = float(mid_layer_weight)
        self.ranking_weight = float(ranking_weight)
        self.prior_kl_weight = float(prior_kl_weight)
        self.winner_min_iou = float(winner_min_iou)

    def forward(
        self,
        model: CalibratedThreeStateBase,
        out: NeuralHMMOutput,
        traj: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor],
        eval_token_mask_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = out.state_posteriors.device
        B, L, Q, _ = out.state_posteriors.shape
        all_boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
        last_probs = torch.sigmoid(_sanitize_logits(traj.layer_logits[:, -1], traj.text_token_mask))

        state_losses: list[torch.Tensor] = []
        rank_losses: list[torch.Tensor] = []

        for b in range(B):
            gt_b = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            gt_t = gt_token_masks_list[b].to(device=device, dtype=torch.float32)
            ev_t = eval_token_mask_list[b].to(device=device, dtype=torch.bool)
            if gt_b.numel() == 0:
                continue

            gt_xyxy = box_cxcywh_to_xyxy(gt_b)
            boxes_xyxy_all = box_cxcywh_to_xyxy(all_boxes[b].reshape(L * Q, 4))
            ious_all = pairwise_iou_xyxy(boxes_xyxy_all, gt_xyxy).view(L, Q, -1)
            iou6 = ious_all[-1]

            if ev_t.any() and gt_t.shape[0] == gt_b.shape[0]:
                probs_ev = last_probs[b][:, ev_t]
                gt_ev = gt_t[:, ev_t]
                tok_cnt = gt_ev.sum(dim=-1).clamp(min=1.0)
                gt_prob_mat = (probs_ev @ gt_ev.t()) / tok_cnt.unsqueeze(0)
                peak_p = probs_ev.max(dim=-1).values
            else:
                gt_prob_mat = torch.zeros_like(iou6)
                peak_p = last_probs[b].max(dim=-1).values

            cost_np = (-iou6 - 0.5 * gt_prob_mat).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            # Physical layer-wise targets y_layers[l, q] in {0=s0, 1=s1, 2=s2}
            # Note: ALL non-winner queries overlapping GT (IoU >= 0.18, even tight duplicates >= 0.75!) map to s1!
            y_layers = (ious_all.max(dim=-1).values >= 0.18).long()

            winner_idx_list: list[int] = []
            for r, c in zip(row_ind, col_ind):
                iou_rc6 = float(iou6[r, c].item())
                if iou_rc6 >= self.winner_min_iou:
                    winner_idx_list.append(int(r))
                    y_layers[-1, r] = 2
                    if L >= 2:
                        iou_rc_prev = ious_all[:-1, r, c]
                        y_layers[:-1, r] = torch.where(
                            iou_rc_prev >= 0.45,
                            2,
                            torch.where(iou_rc_prev >= 0.18, 1, 0),
                        )
                elif iou_rc6 >= 0.18:
                    y_layers[-1, r] = 1

            targets_last = y_layers[-1]
            s2_idx = torch.tensor(winner_idx_list, dtype=torch.long, device=device)
            s1_idx = torch.where(targets_last == 1)[0]
            s0_idx = torch.where(targets_last == 0)[0]

            n_pos = max(int(s2_idx.numel()), 4)
            parts: list[torch.Tensor] = []
            hard_neg_parts: list[torch.Tensor] = []
            if s2_idx.numel() > 0:
                parts.append(s2_idx)
            if s1_idx.numel() > 0:
                k_s1 = min(int(s1_idx.numel()), 2 * n_pos)
                sel_s1 = s1_idx[torch.topk(peak_p[s1_idx], k=k_s1).indices]
                parts.append(sel_s1)
                hard_neg_parts.append(sel_s1)
            if s0_idx.numel() > 0:
                k_hard = min(int(s0_idx.numel()), 3 * n_pos)
                sel_s0h = s0_idx[torch.topk(peak_p[s0_idx], k=k_hard).indices]
                parts.append(sel_s0h)
                hard_neg_parts.append(sel_s0h)
                k_rand = min(int(s0_idx.numel()), n_pos)
                parts.append(s0_idx[torch.randperm(s0_idx.numel(), device=device)[:k_rand]])

            if not parts:
                continue
            sel_idx = torch.unique(torch.cat(parts))
            post_last = out.state_posteriors[b, -1, sel_idx].clamp(min=1e-6)
            ce_last = F.nll_loss(torch.log(post_last), targets_last[sel_idx])

            if L >= 3:
                post_mid = out.smoothed_posteriors[b, 1 : L - 1, sel_idx].reshape(-1, 3).clamp(min=1e-6)
                targ_mid = y_layers[1 : L - 1, sel_idx].reshape(-1)
                ce_mid = F.nll_loss(torch.log(post_mid), targ_mid)
            else:
                ce_mid = ce_last * 0.0
            state_losses.append(ce_last + self.mid_layer_weight * ce_mid)

            if s2_idx.numel() > 0 and hard_neg_parts:
                hn_idx = torch.unique(torch.cat(hard_neg_parts))
                s_cal = peak_p * model.mod_factor(out.state_posteriors[b, -1])
                s_pos = s_cal[s2_idx]
                s_neg = s_cal[hn_idx]
                confusing = s_neg.unsqueeze(0) > (s_pos.unsqueeze(1) - 0.20)
                if confusing.any():
                    rel_diff = (s_neg.unsqueeze(0) - s_pos.unsqueeze(1)) / (s_pos.detach().unsqueeze(1) + 0.08) + 0.08
                    rank_losses.append(F.softplus(8.0 * rel_diff[confusing]).mean())

        zero = out.state_posteriors.sum() * 0.0
        l_state = torch.stack(state_losses).mean() if state_losses else zero
        l_rank = torch.stack(rank_losses).mean() if rank_losses else zero

        log_a_param = getattr(model, "log_A_raw", None)
        if log_a_param is not None and hasattr(model, "prior_A"):
            log_A = F.log_softmax(log_a_param, dim=-1)
            prior_A = model.prior_A.to(device=device, dtype=torch.float32).clamp(min=1e-6)
            l_kl = F.kl_div(log_A, prior_A, reduction="batchmean")
        else:
            l_kl = zero

        total = l_state + self.ranking_weight * l_rank + self.prior_kl_weight * l_kl
        return {
            "total_loss": total,
            "loss_hmm_state": l_state,
            "loss_ranking": l_rank,
            "loss_prior_kl": l_kl,
        }
