"""Route 2.5: Forward-Backward Smoothed, Ranking-Calibrated Neural-HMM (~43K params).

Upgrades Route 2 cleanly while keeping the 172M pretrained open-vocabulary semantic space
100% untouched (zero semantic/box refiner corruption):
  1. **9-D Category-Agnostic Markov Kinematics**: adds top-1/top-2 semantic margin,
     adjacent-layer symmetric KL divergence, and confidence trend ``delta_p`` to the
     existing 6-D kinematics alongside 256-D ``h_l`` and ``h_l - h_{l-1}``.
  2. **Exact Forward-Backward Smoothing**: computes both ``alpha^(l)`` and ``beta^(l)``
     in log-space to obtain exact smoothed posteriors ``gamma^(l) = norm(alpha * beta)``.
     Conservatively stabilizes Layer-6 boxes ONLY when Layer-5 already converged with
     ``gamma^(5)(s2) > 0.85`` and ``NWD(5,6) >= 0.85``.
  3. **Learnable Bounded Calibration Beta + Pairwise AP Ranking Loss**: directly optimizes
     confusing positive-vs-hard-negative PR ranking alongside strict 1-to-1 Hungarian CE.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.utils.geometry import binary_entropy, box_cxcywh_to_xyxy, paired_nwd_cxcywh, pairwise_iou_xyxy


DEFAULT_INIT_A = (
    (0.78, 0.20, 0.02),
    (0.24, 0.44, 0.32),
    (0.02, 0.12, 0.86),
)
DEFAULT_INIT_PI = (0.65, 0.30, 0.05)


@dataclass
class NeuralHMMOutput:
    """Forward, backward-smoothed posteriors and conservative stabilized boxes of Route 2.5 HMM."""

    state_posteriors: torch.Tensor     # (B, L, Q, 3) forward beliefs alpha^(l)(s)
    smoothed_posteriors: torch.Tensor  # (B, L, Q, 3) forward-backward smoothed gamma^(l)(s)
    stabilized_boxes: torch.Tensor     # (B, Q, 4) normalized cxcywh (Layer-6 unless gamma5 > 0.85)
    converged_belief: torch.Tensor     # (B, Q) alpha^(L)(s2) == gamma^(L)(s2)
    transient_belief: torch.Tensor     # (B, Q) alpha^(L)(s1)
    background_belief: torch.Tensor    # (B, Q) alpha^(L)(s0)
    transition_matrix: torch.Tensor    # (3, 3) row-stochastic A_theta


def _sanitize_logits(logits: torch.Tensor, text_token_mask: torch.Tensor | None) -> torch.Tensor:
    """Replace IEEE-754 -inf/+inf/NaN padding logits safely to avoid (-inf)*0 = NaN."""
    clean = torch.nan_to_num(logits.float(), nan=-20.0, neginf=-20.0, posinf=20.0).clamp(-20.0, 20.0)
    if text_token_mask is not None:
        m = text_token_mask.bool()
        if m.ndim == 1:
            while m.ndim < clean.ndim:
                m = m.unsqueeze(0)
        else:
            while m.ndim < clean.ndim:
                m = m.unsqueeze(1)
        clean = clean.masked_fill(~m, -20.0)
    return clean


def extract_trajectory_kinematics(
    traj: DecoderTrajectory,
    sigma_grid: float = 0.012,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract identical per-layer boxes, hidden states, hidden deltas, and 9-D kinematics for HMM & MLP baselines."""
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

    nwd_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
    cons_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
    kl_list = [torch.zeros((B, Q), device=device, dtype=torch.float32)]
    dp_list = [torch.zeros((B, Q), device=device, dtype=torch.float32)]
    dh_list = [torch.zeros((B, Q, d_model), device=device, dtype=torch.float32)]

    for l_idx in range(1, L):
        nwd_l = paired_nwd_cxcywh(boxes[:, l_idx], boxes[:, l_idx - 1], sigma_grid=sigma_grid)
        nwd_list.append(nwd_l.clamp(0.0, 1.0))
        diff_p = (probs[:, l_idx] - probs[:, l_idx - 1]).abs().max(dim=-1).values
        cons_list.append((1.0 - 0.5 * diff_p).clamp(0.0, 1.0))

        pl, pp = p_norm[:, l_idx], p_norm[:, l_idx - 1]
        lpl, lpp = log_p_norm[:, l_idx], log_p_norm[:, l_idx - 1]
        kl_sym = 0.5 * ((pl * (lpl - lpp)).sum(dim=-1) + (pp * (lpp - lpl)).sum(dim=-1))
        kl_list.append(kl_sym.clamp(0.0, 2.0))

        dp_list.append((p_peak[:, l_idx] - p_peak[:, l_idx - 1]).clamp(-1.0, 1.0))
        dh_list.append(hidden[:, l_idx] - hidden[:, l_idx - 1])

    kin_feats = torch.stack(
        [
            p_peak,
            ent,
            torch.stack(nwd_list, dim=1),
            torch.stack(cons_list, dim=1),
            log_area,
            torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32).view(1, L, 1).expand(B, L, Q),
            sem_margin,
            torch.stack(kl_list, dim=1),
            torch.stack(dp_list, dim=1),
        ],
        dim=-1,
    )  # (B, L, Q, 9)
    dh = torch.stack(dh_list, dim=1)
    return boxes, hidden, dh, kin_feats


def stabilize_early_converged_boxes(
    boxes: torch.Tensor,
    posteriors: torch.Tensor,
    sigma_grid: float = 0.012,
) -> torch.Tensor:
    """Conservatively stabilize Layer-6 boxes only when Layer-5 P(s2) > 0.85 and NWD(5,6) >= 0.85."""
    b_last = boxes[:, -1]
    if boxes.shape[1] >= 2:
        b_prev = boxes[:, -2]
        g5 = posteriors[:, -2, :, 2]
        nwd56 = paired_nwd_cxcywh(b_last, b_prev, sigma_grid=sigma_grid)
        w5 = 0.20 * ((g5 - 0.85) / 0.15).clamp(0.0, 1.0) * (nwd56 >= 0.85).float()
        return (1.0 - w5.unsqueeze(-1)) * b_last + w5.unsqueeze(-1) * b_prev
    return b_last


class NeuralLatentHMMDecoder(nn.Module):
    """Pure category-agnostic 256-D Forward-Backward Neural 3-State HMM (~43K params)."""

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

        init_a = torch.tensor(DEFAULT_INIT_A, dtype=torch.float32).clamp(min=1e-4)
        init_pi = torch.tensor(DEFAULT_INIT_PI, dtype=torch.float32).clamp(min=1e-4)
        self.log_A_raw = nn.Parameter(torch.log(init_a))
        self.log_pi_raw = nn.Parameter(torch.log(init_pi))
        self.register_buffer("prior_A", init_a / init_a.sum(dim=-1, keepdim=True))

        # Bounded learnable score calibration factor in (0.0, 0.32), initialized at 0.16
        self.raw_cal_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Category-agnostic 256-D Neural Emission Head P_theta(o^(l) | S^(l))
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
        """Learnable bounded Bayesian calibration beta in (0.0, 0.32)."""
        return 0.32 * torch.sigmoid(self.raw_cal_beta)

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        boxes, hidden, dh, kin_feats = extract_trajectory_kinematics(traj, sigma_grid=self.sigma_grid)
        B, L, Q, _ = boxes.shape
        device = boxes.device

        emit_in = torch.cat([self.h_proj(hidden), self.dh_proj(dh), kin_feats], dim=-1)
        log_emit = F.log_softmax(self.emit_head(emit_in), dim=-1)

        # 2. Exact log-space Forward pass alpha^(l)
        log_pi = F.log_softmax(self.log_pi_raw, dim=-1)
        log_A = F.log_softmax(self.log_A_raw, dim=-1)
        trans_A = log_A.exp()

        log_alpha_list: list[torch.Tensor] = []
        log_alpha = log_pi.view(1, 1, 3) + log_emit[:, 0]
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        log_alpha_list.append(log_alpha)

        for l_idx in range(1, L):
            log_pred = torch.logsumexp(log_alpha.unsqueeze(-1) + log_A.view(1, 1, 3, 3), dim=-2)
            log_alpha = log_pred + log_emit[:, l_idx]
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            log_alpha_list.append(log_alpha)

        log_alphas = torch.stack(log_alpha_list, dim=1)  # (B, L, Q, 3)
        state_posteriors = log_alphas.exp()

        # 3. Exact log-space Backward pass beta^(l) -> Smoothed posteriors gamma^(l)
        log_beta_list: list[torch.Tensor | None] = [None] * L
        log_beta = torch.zeros((B, Q, 3), device=device, dtype=torch.float32)
        log_beta_list[L - 1] = log_beta
        for l_idx in range(L - 2, -1, -1):
            term = log_A.view(1, 1, 3, 3) + (log_emit[:, l_idx + 1] + log_beta).unsqueeze(-2)
            log_beta = torch.logsumexp(term, dim=-1)
            log_beta = log_beta - log_beta.max(dim=-1, keepdim=True).values
            log_beta_list[l_idx] = log_beta

        log_betas = torch.stack([b for b in log_beta_list if b is not None], dim=1)  # (B, L, Q, 3)
        smoothed_posteriors = F.softmax(log_alphas + log_betas, dim=-1)

        # 4. Conservative early-convergence box stabilization (strictly untouched unless gamma5 > 0.85 & NWD56 >= 0.85)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, smoothed_posteriors, sigma_grid=self.sigma_grid)

        alpha_last = state_posteriors[:, -1]
        return NeuralHMMOutput(
            state_posteriors=state_posteriors,
            smoothed_posteriors=smoothed_posteriors,
            stabilized_boxes=stabilized_boxes,
            converged_belief=alpha_last[:, :, 2],
            transient_belief=alpha_last[:, :, 1],
            background_belief=alpha_last[:, :, 0],
            transition_matrix=trans_A,
        )

    @staticmethod
    def calibrate_phrase_probs(
        phrase_probs: torch.Tensor,      # (Q, C) or (B, Q, C)
        converged_belief: torch.Tensor,  # (Q,) or (B, Q)
        beta: float = 0.16,
    ) -> torch.Tensor:
        """Gentle Bayesian probability modulation by HMM converged belief alpha^(6)(s2)."""
        b = float(beta)
        if b <= 0.0:
            return phrase_probs.float().clamp(0.0, 1.0)
        mod = (1.0 - b) + b * converged_belief.float().clamp(0.0, 1.0)
        return (phrase_probs.float() * mod.unsqueeze(-1)).clamp(0.0, 1.0)


class NeuralHMMLoss(nn.Module):
    """Strict 1-to-1 Hungarian 3-State HMM loss + Pairwise AP Ranking Calibration Loss."""

    def __init__(
        self,
        mid_layer_weight: float = 0.30,
        ranking_weight: float = 0.60,
        prior_kl_weight: float = 0.02,
        winner_min_iou: float = 0.40,
    ) -> None:
        super().__init__()
        self.mid_layer_weight = float(mid_layer_weight)
        self.ranking_weight = float(ranking_weight)
        self.prior_kl_weight = float(prior_kl_weight)
        self.winner_min_iou = float(winner_min_iou)

    def forward(
        self,
        model: NeuralLatentHMMDecoder,
        out: NeuralHMMOutput,
        traj: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor],
        eval_token_mask_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = out.state_posteriors.device
        B, L, Q, _ = out.state_posteriors.shape
        last_boxes = traj.layer_boxes[:, -1].float().clamp(1e-4, 1.0 - 1e-4)
        last_probs = torch.sigmoid(_sanitize_logits(traj.layer_logits[:, -1], traj.text_token_mask))
        cal_beta = model.get_cal_beta()

        state_losses: list[torch.Tensor] = []
        rank_losses: list[torch.Tensor] = []

        for b in range(B):
            gt_b = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            gt_t = gt_token_masks_list[b].to(device=device, dtype=torch.float32)
            ev_t = eval_token_mask_list[b].to(device=device, dtype=torch.bool)
            if gt_b.numel() == 0:
                continue

            iou_mat = pairwise_iou_xyxy(box_cxcywh_to_xyxy(last_boxes[b]), box_cxcywh_to_xyxy(gt_b))
            max_iou = iou_mat.max(dim=-1).values

            if ev_t.any() and gt_t.shape[0] == gt_b.shape[0]:
                probs_ev = last_probs[b][:, ev_t]
                gt_ev = gt_t[:, ev_t]
                tok_cnt = gt_ev.sum(dim=-1).clamp(min=1.0)
                gt_prob_mat = (probs_ev @ gt_ev.t()) / tok_cnt.unsqueeze(0)
                peak_p = probs_ev.max(dim=-1).values
            else:
                gt_prob_mat = torch.zeros_like(iou_mat)
                peak_p = last_probs[b].max(dim=-1).values

            cost_np = (-iou_mat - 0.5 * gt_prob_mat).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            targets_s = torch.zeros((Q,), dtype=torch.long, device=device)
            targets_s[(max_iou >= 0.18) & (max_iou < 0.75)] = 1

            winner_idx_list: list[int] = []
            for r, c in zip(row_ind, col_ind):
                if float(iou_mat[r, c].item()) >= self.winner_min_iou:
                    targets_s[r] = 2
                    winner_idx_list.append(int(r))
                elif float(iou_mat[r, c].item()) >= 0.18:
                    targets_s[r] = 1

            s2_idx = torch.tensor(winner_idx_list, dtype=torch.long, device=device)
            s1_idx = torch.where(targets_s == 1)[0]
            s0_idx = torch.where(targets_s == 0)[0]

            n_pos = max(int(s2_idx.numel()), 4)
            parts: list[torch.Tensor] = []
            hard_neg_parts: list[torch.Tensor] = []
            if s2_idx.numel() > 0:
                parts.append(s2_idx)
            if s1_idx.numel() > 0:
                s1_scores = peak_p[s1_idx]
                k_s1 = min(int(s1_idx.numel()), 2 * n_pos)
                sel_s1 = s1_idx[torch.topk(s1_scores, k=k_s1).indices]
                parts.append(sel_s1)
                hard_neg_parts.append(sel_s1)
            if s0_idx.numel() > 0:
                s0_scores = peak_p[s0_idx]
                k_hard = min(int(s0_idx.numel()), 3 * n_pos)
                sel_s0h = s0_idx[torch.topk(s0_scores, k=k_hard).indices]
                parts.append(sel_s0h)
                hard_neg_parts.append(sel_s0h)
                k_rand = min(int(s0_idx.numel()), n_pos)
                parts.append(s0_idx[torch.randperm(s0_idx.numel(), device=device)[:k_rand]])

            if not parts:
                continue
            sel_idx = torch.unique(torch.cat(parts))
            post_last = out.state_posteriors[b, -1, sel_idx].clamp(min=1e-6)
            ce_last = F.nll_loss(torch.log(post_last), targets_s[sel_idx])
            mid_l = max(0, L - 3)
            # Supervise intermediate layer using Forward-Backward SMOOTHED posterior gamma^(L-3)
            post_mid = out.smoothed_posteriors[b, mid_l, sel_idx].clamp(min=1e-6)
            ce_mid = F.nll_loss(torch.log(post_mid), targets_s[sel_idx])
            state_losses.append(ce_last + self.mid_layer_weight * ce_mid)

            # Pairwise AP ranking calibration loss on confusing (pos, hard_neg) pairs
            if s2_idx.numel() > 0 and hard_neg_parts:
                hn_idx = torch.unique(torch.cat(hard_neg_parts))
                s_cal = peak_p * ((1.0 - cal_beta) + cal_beta * out.converged_belief[b])
                s_pos = s_cal[s2_idx]
                s_neg = s_cal[hn_idx]
                confusing = s_neg.unsqueeze(0) > (s_pos.unsqueeze(1) - 0.18)
                if confusing.any():
                    diff = s_neg.unsqueeze(0) - s_pos.unsqueeze(1) + 0.04
                    rank_losses.append(F.softplus(8.0 * diff[confusing]).mean())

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
