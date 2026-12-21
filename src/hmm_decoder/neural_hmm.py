"""Step 2 (Route 2): Pure 1-to-1 Hungarian Neural Latent-State HMM (~42K params).

Fixes both root causes identified in the first Step 2 ablation:
1. Removes ``sem_refiner`` and ``box_refiner`` completely so the 172M pretrained open-vocab
   semantic space and tight Layer-6 boxes are NEVER corrupted by small-dataset fine-tuning.
2. Replaces many-to-one IoU thresholding with strict **1-to-1 Hungarian matching** in
   ``NeuralHMMLoss``, teaching the HMM exactly which single query per object is in state
   ``s2 (Converged Object)``, which ambiguous/duplicate queries are in ``s1 (Transient)``,
   and which queries are in ``s0 (Background)``.

The resulting ultra-clean posterior beliefs ``(s0, s1, s2)`` then drive:
    - Gentle Bayesian score calibration on the single pass (1x speed), AND
    - ``s1``-driven POMDP Active Re-Observation (``hmm_pomdp_detector.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
    """Normalized 3-state forward posteriors of the pure Neural-HMM."""

    state_posteriors: torch.Tensor   # (B, L, Q, 3) alpha^(l)(s) for (s0, s1, s2)
    converged_belief: torch.Tensor   # (B, Q) alpha^(L)(s2)
    transient_belief: torch.Tensor   # (B, Q) alpha^(L)(s1)
    background_belief: torch.Tensor  # (B, Q) alpha^(L)(s0)
    transition_matrix: torch.Tensor  # (3, 3) row-stochastic A_theta


def _sanitize_logits(logits: torch.Tensor, text_token_mask: torch.Tensor | None) -> torch.Tensor:
    """Replace IEEE-754 -inf/+inf/NaN padding logits safely to avoid (-inf)*0 = NaN."""
    clean = torch.nan_to_num(logits.float(), nan=-20.0, neginf=-20.0, posinf=20.0).clamp(-20.0, 20.0)
    if text_token_mask is not None:
        m = text_token_mask
        while m.ndim < clean.ndim:
            m = m.unsqueeze(1)
        clean = clean.masked_fill(~m.bool(), -20.0)
    return clean


class NeuralLatentHMMDecoder(nn.Module):
    """Pure category-agnostic 256-D Neural 3-State HMM (~42K params, 0 semantic corruption)."""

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
            nn.Linear(hidden_dim * 2 + 6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        if traj.layer_hidden_states is None:
            raise ValueError("NeuralLatentHMMDecoder requires traj.layer_hidden_states (B, L, Q, D).")

        boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
        hidden = traj.layer_hidden_states.float()
        logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)
        B, L, Q, _ = logits.shape
        device = logits.device

        # 1. Per-layer 6-D explicit Markov kinematics + 256-D neural emission logits
        probs = torch.sigmoid(logits)
        p_peak = probs.max(dim=-1).values
        ent = binary_entropy(p_peak.clamp(1e-6, 1.0 - 1e-6))
        log_area = torch.log((boxes[..., 2] * boxes[..., 3]).clamp(min=1e-6))

        nwd_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
        cons_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
        dh_list = [torch.zeros((B, Q, self.d_model), device=device, dtype=torch.float32)]
        for l_idx in range(1, L):
            nwd_l = paired_nwd_cxcywh(boxes[:, l_idx], boxes[:, l_idx - 1], sigma_grid=self.sigma_grid)
            nwd_list.append(nwd_l.clamp(0.0, 1.0))
            diff_p = (probs[:, l_idx] - probs[:, l_idx - 1]).abs().max(dim=-1).values
            cons_list.append((1.0 - 0.5 * diff_p).clamp(0.0, 1.0))
            dh_list.append(hidden[:, l_idx] - hidden[:, l_idx - 1])

        kin_feats = torch.stack(
            [
                p_peak,
                ent,
                torch.stack(nwd_list, dim=1),
                torch.stack(cons_list, dim=1),
                log_area,
                torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32).view(1, L, 1).expand(B, L, Q),
            ],
            dim=-1,
        )
        emit_in = torch.cat([self.h_proj(hidden), self.dh_proj(torch.stack(dh_list, dim=1)), kin_feats], dim=-1)
        log_emit = F.log_softmax(self.emit_head(emit_in), dim=-1)

        # 2. Exact log-space HMM Forward Filter across layers 1..L
        log_pi = F.log_softmax(self.log_pi_raw, dim=-1)
        log_A = F.log_softmax(self.log_A_raw, dim=-1)
        trans_A = log_A.exp()

        alpha_list: list[torch.Tensor] = []
        log_alpha = log_pi.view(1, 1, 3) + log_emit[:, 0]
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        alpha_list.append(log_alpha.exp())

        for l_idx in range(1, L):
            log_pred = torch.logsumexp(log_alpha.unsqueeze(-1) + log_A.view(1, 1, 3, 3), dim=-2)
            log_alpha = log_pred + log_emit[:, l_idx]
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            alpha_list.append(log_alpha.exp())

        state_posteriors = torch.stack(alpha_list, dim=1)  # (B, L, Q, 3)
        alpha_last = state_posteriors[:, -1]               # (B, Q, 3)

        return NeuralHMMOutput(
            state_posteriors=state_posteriors,
            converged_belief=alpha_last[:, :, 2],
            transient_belief=alpha_last[:, :, 1],
            background_belief=alpha_last[:, :, 0],
            transition_matrix=trans_A,
        )

    @staticmethod
    def calibrate_phrase_probs(
        phrase_probs: torch.Tensor,      # (Q, C) or (B, Q, C)
        converged_belief: torch.Tensor,  # (Q,) or (B, Q)
        beta: float = 0.18,
    ) -> torch.Tensor:
        """Gentle Bayesian probability modulation by HMM converged belief alpha^(6)(s2)."""
        b = float(beta)
        if b <= 0.0:
            return phrase_probs.float().clamp(0.0, 1.0)
        mod = (1.0 - b) + b * converged_belief.float().clamp(0.0, 1.0)
        return (phrase_probs.float() * mod.unsqueeze(-1)).clamp(0.0, 1.0)


class NeuralHMMLoss(nn.Module):
    """Strict 1-to-1 Hungarian 3-State HMM loss (s0=BG, s1=Ambiguous/Duplicate, s2=Winner)."""

    def __init__(
        self,
        mid_layer_weight: float = 0.30,
        prior_kl_weight: float = 0.02,
        winner_min_iou: float = 0.40,
    ) -> None:
        super().__init__()
        self.mid_layer_weight = float(mid_layer_weight)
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

        state_losses: list[torch.Tensor] = []

        for b in range(B):
            gt_b = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            gt_t = gt_token_masks_list[b].to(device=device, dtype=torch.float32)
            ev_t = eval_token_mask_list[b].to(device=device, dtype=torch.bool)
            if gt_b.numel() == 0:
                continue

            iou_mat = pairwise_iou_xyxy(box_cxcywh_to_xyxy(last_boxes[b]), box_cxcywh_to_xyxy(gt_b))  # (Q, M)
            max_iou = iou_mat.max(dim=-1).values  # (Q,)

            # Compute matched GT token probability for 1-to-1 Hungarian assignment cost
            if ev_t.any() and gt_t.shape[0] == gt_b.shape[0]:
                probs_ev = last_probs[b][:, ev_t]       # (Q, T_ev)
                gt_ev = gt_t[:, ev_t]                   # (M, T_ev)
                tok_cnt = gt_ev.sum(dim=-1).clamp(min=1.0)
                gt_prob_mat = (probs_ev @ gt_ev.t()) / tok_cnt.unsqueeze(0)  # (Q, M)
            else:
                gt_prob_mat = torch.zeros_like(iou_mat)

            cost_np = (-iou_mat - 0.5 * gt_prob_mat).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            targets_s = torch.zeros((Q,), dtype=torch.long, device=device)
            # All overlapping/ambiguous queries start in s1 (Transient / Needs Re-Observation)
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
            if s2_idx.numel() > 0:
                parts.append(s2_idx)
            if s1_idx.numel() > 0:
                s1_scores = last_probs[b, s1_idx].max(dim=-1).values
                k_s1 = min(int(s1_idx.numel()), 2 * n_pos)
                parts.append(s1_idx[torch.topk(s1_scores, k=k_s1).indices])
            if s0_idx.numel() > 0:
                s0_scores = last_probs[b, s0_idx].max(dim=-1).values
                k_hard = min(int(s0_idx.numel()), 3 * n_pos)
                parts.append(s0_idx[torch.topk(s0_scores, k=k_hard).indices])
                k_rand = min(int(s0_idx.numel()), n_pos)
                parts.append(s0_idx[torch.randperm(s0_idx.numel(), device=device)[:k_rand]])

            if not parts:
                continue
            sel_idx = torch.unique(torch.cat(parts))
            post_last = out.state_posteriors[b, -1, sel_idx].clamp(min=1e-6)
            ce_last = F.nll_loss(torch.log(post_last), targets_s[sel_idx])
            mid_l = max(0, L - 3)
            post_mid = out.state_posteriors[b, mid_l, sel_idx].clamp(min=1e-6)
            ce_mid = F.nll_loss(torch.log(post_mid), targets_s[sel_idx])
            state_losses.append(ce_last + self.mid_layer_weight * ce_mid)

        zero = out.state_posteriors.sum() * 0.0
        l_state = torch.stack(state_losses).mean() if state_losses else zero

        log_A = F.log_softmax(model.log_A_raw, dim=-1)
        prior_A = model.prior_A.to(device=device, dtype=torch.float32).clamp(min=1e-6)
        l_kl = F.kl_div(log_A, prior_A, reduction="batchmean")

        total = l_state + self.prior_kl_weight * l_kl
        return {
            "total_loss": total,
            "loss_hmm_state": l_state,
            "loss_prior_kl": l_kl,
        }
