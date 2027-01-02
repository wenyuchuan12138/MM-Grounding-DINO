"""Depth-Shared Tri-State Trajectory Head (~22.6K Params, Zero Markov Matrices).

A single lightweight per-layer head ``f_theta`` applied identically across all 6 decoder layers
of a frozen 172M Open-Vocabulary DETR predicts per-query tri-state posteriors:
  - ``s0`` (Unlocalized / Background)
  - ``s1`` (Ambiguous / Competing / Under-Resolved Cluster -> drives Selective Zoom 'Where to Look')
  - ``s2`` (Locked 1-to-1 Physical Winner -> drives 1.00x Trust Calibration 'Where to Trust')

Key Design Principles Proven Across Empirical Ablations:
  1. **6-Layer Depth-Shared Weight Regularization**: Supervising the exact same head across all
     6 decoder layers forces it to distinguish early unconverged states (l=1..2) from locked late
     states (l=5..6) of the *same* query, preventing Layer-6 basis overfitting on far-OOD domains.
  2. **Delimiter-Clean & Same-Concept Competition**: Masks BERT structural tokens ``[CLS]/'.'/[SEP]``,
     computes multi-subword-safe inter-class sharpness, and restricts spatial competition strictly to
     same-concept overlapping queries (Bhattacharyya >= 0.55) so co-occurring classes ('person' vs 'head')
     never falsely suppress each other.
  3. **Dimensionless Per-Channel Scaling**: Maps box scale & aspect ratio into bounded ``(-1, 1)``
     coordinates with per-channel affine weights, avoiding cross-feature LayerNorm small-box distortion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.hmm_decoder.neural_hmm import _sanitize_logits, stabilize_early_converged_boxes
from src.iou_calibrator.geo_iou_head import _clean_semantic_token_mask, _paired_iou_cxcywh
from src.utils.geometry import binary_entropy, box_cxcywh_to_xyxy, paired_nwd_cxcywh, pairwise_iou_xyxy


@dataclass
class TriStateOutput:
    """Per-layer tri-state posteriors (s0, s1, s2) and conservatively stabilized boxes."""

    state_posteriors: torch.Tensor    # (B, L, Q, 3) -> [P(s0), P(s1), P(s2)]
    stabilized_boxes: torch.Tensor    # (B, Q, 4) normalized cxcywh
    winner_belief: torch.Tensor       # (B, Q) Layer-L P(s2) -> 'Where to Trust'
    ambiguous_belief: torch.Tensor    # (B, Q) Layer-L P(s1) -> 'Where to Look'
    background_belief: torch.Tensor   # (B, Q) Layer-L P(s0)


def extract_clean_tristate_22d(
    traj: DecoderTrajectory,
    sigma_grid: float = 0.012,
    top_k_competitors: int = 100,
    bg_noise_floor: float = 0.035,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-layer 22-D O(256)-invariant trajectory & same-concept competition observables + dh_rel.

    Returns:
        boxes:  (B, L, Q, 4) clamped normalized cxcywh
        hidden: (B, L, Q, D) decoder hidden states
        dh_rel: (B, L, Q, D) RMS-normalized step velocity (h^(l) - h^(l-1)) / RMS(h^(l))
        phi22:  (B, L, Q, 22) bounded dimensionless physical observables at every layer l=0..L-1
    """
    if traj.layer_hidden_states is None:
        raise ValueError("DecoderTrajectory requires layer_hidden_states (B, L, Q, D).")

    boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
    hidden = traj.layer_hidden_states.float()
    logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)
    B, L, Q, T = logits.shape
    d_model = int(hidden.shape[-1])
    device = boxes.device

    tm = _clean_semantic_token_mask(traj, T=T, B=B, device=device)
    probs = torch.sigmoid(logits).masked_fill(~tm[:, None, None, :], 0.0)

    p_peak, dom_tok = probs.max(dim=-1)  # (B, L, Q)
    if T >= 2:
        t_idx = torch.arange(T, device=device).view(1, 1, 1, T)
        non_adj = (t_idx - dom_tok.unsqueeze(-1)).abs() >= 2
        use_non_adj = (tm.sum(dim=-1) >= 3).view(B, 1, 1, 1) & non_adj
        other_mask = torch.where(use_non_adj.any(dim=-1, keepdim=True), use_non_adj, t_idx != dom_tok.unsqueeze(-1))
        p_sec = probs.masked_fill(~other_mask, 0.0).max(dim=-1).values
        sem_margin = (p_peak - p_sec).clamp(0.0, 1.0)
        sharp_rel = ((p_peak - p_sec) / (p_peak + p_sec + bg_noise_floor)).clamp(0.0, 1.0)
    else:
        sem_margin = p_peak
        sharp_rel = torch.ones_like(p_peak)

    ent = binary_entropy(p_peak.clamp(1e-6, 1.0 - 1e-6))
    area_norm = torch.tanh((torch.log((boxes[..., 2] * boxes[..., 3]).clamp(min=1e-6)) + 4.2) / 2.5)
    ar_norm = torch.tanh(torch.log((boxes[..., 2] / boxes[..., 3].clamp(min=1e-4)).clamp(1e-3, 1e3)) / 1.5)

    p_dist = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    lp_dist = torch.log(p_dist.clamp(min=1e-8))
    h_norm = F.normalize(hidden, dim=-1, eps=1e-6)

    nwd1_list = [torch.full((B, Q), 0.70, device=device)]
    nwd2_list = [torch.full((B, Q), 0.70, device=device)]
    iou1_list = [torch.full((B, Q), 0.65, device=device)]
    iou2_list = [torch.full((B, Q), 0.65, device=device)]
    r_prev_list = [torch.full((B, Q), 0.65, device=device)]
    dp_list = [torch.zeros((B, Q), device=device)]
    kl_list = [torch.zeros((B, Q), device=device)]
    hcos1_list = [torch.ones((B, Q), device=device)]
    hcos2_list = [torch.ones((B, Q), device=device)]
    hstab_list = [torch.ones((B, Q), device=device)]
    dh_rel_list = [torch.zeros((B, Q, d_model), device=device)]

    for l_i in range(1, L):
        l_2 = max(0, l_i - 2)
        nwd1_list.append(paired_nwd_cxcywh(boxes[:, l_i], boxes[:, l_i - 1], sigma_grid=sigma_grid).clamp(0.0, 1.0))
        nwd2_list.append(paired_nwd_cxcywh(boxes[:, l_i], boxes[:, l_2], sigma_grid=sigma_grid).clamp(0.0, 1.0))
        iou1_list.append(_paired_iou_cxcywh(boxes[:, l_i], boxes[:, l_i - 1]))
        iou2_list.append(_paired_iou_cxcywh(boxes[:, l_i], boxes[:, l_2]))

        # Self-ratio on query q's own current dominant token
        p_prev_same = torch.gather(probs[:, l_i - 1], dim=-1, index=dom_tok[:, l_i].unsqueeze(-1)).squeeze(-1)
        r_prev_list.append(torch.tanh(0.85 * (p_prev_same / (p_peak[:, l_i] + bg_noise_floor))))
        dp_list.append((p_peak[:, l_i] - p_peak[:, l_i - 1]).clamp(-1.0, 1.0))

        pl, pp = p_dist[:, l_i], p_dist[:, l_i - 1]
        lpl, lpp = lp_dist[:, l_i], lp_dist[:, l_i - 1]
        kl_sym = 0.5 * ((pl * (lpl - lpp)).sum(dim=-1) + (pp * (lpp - lpl)).sum(dim=-1))
        kl_list.append(kl_sym.clamp(0.0, 2.0))

        hl, hp = hidden[:, l_i], hidden[:, l_i - 1]
        rms_h = torch.sqrt((hl * hl).mean(dim=-1, keepdim=True) + 1e-6)
        dh_rel = ((hl - hp) / rms_h).clamp(-10.0, 10.0)
        dh_rel_list.append(dh_rel)
        hcos1_list.append((h_norm[:, l_i] * h_norm[:, l_i - 1]).sum(dim=-1).clamp(-1.0, 1.0))
        hcos2_list.append((h_norm[:, l_i] * h_norm[:, l_2]).sum(dim=-1).clamp(-1.0, 1.0))
        hstab_list.append(torch.exp(-torch.sqrt((dh_rel * dh_rel).mean(dim=-1) + 1e-8)).clamp(0.0, 1.0))

    cos_first = (h_norm * h_norm[:, 0:1]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_last = (h_norm * h_norm[:, -1:]).sum(dim=-1).clamp(-1.0, 1.0)

    # Same-Concept Spatial Competition Field across all L layers (K=180 vs Q=900 invariant!)
    BL = B * L
    b_flat = box_cxcywh_to_xyxy(boxes.reshape(BL, Q, 4))
    lt = torch.maximum(b_flat[:, :, None, :2], b_flat[:, None, :, :2])
    rb = torch.minimum(b_flat[:, :, None, 2:], b_flat[:, None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_f = (b_flat[..., 2] - b_flat[..., 0]).clamp(min=0.0) * (b_flat[..., 3] - b_flat[..., 1]).clamp(min=0.0)
    iou_qq = (inter / (area_f[:, :, None] + area_f[:, None, :] - inter).clamp(min=1e-6)).view(B, L, Q, Q)

    k_act = min(int(top_k_competitors), Q)
    top_idx = torch.topk(p_peak, k=k_act, dim=-1).indices  # (B, L, k_act)
    active_q = torch.zeros((B, L, Q), dtype=torch.bool, device=device)
    active_q.scatter_(2, top_idx, True)
    active_q &= p_peak >= 0.04

    sqrt_p = torch.sqrt(p_dist.reshape(BL, Q, T).clamp(min=0.0))
    same_concept = (torch.bmm(sqrt_p, sqrt_p.transpose(1, 2)) >= 0.55).view(B, L, Q, Q)

    probs_t = probs.reshape(BL, Q, T).transpose(1, 2)  # (BL, T, Q)
    dom_flat = dom_tok.reshape(BL, Q)
    p_on_qt = torch.gather(probs_t, dim=1, index=dom_flat.unsqueeze(-1).expand(BL, Q, Q)).view(B, L, Q, Q)

    eye = torch.eye(Q, dtype=torch.bool, device=device).view(1, 1, Q, Q)
    same_valid = same_concept & (~eye) & active_q.unsqueeze(-2)
    q_idx = torch.arange(Q, device=device)
    p_self = p_peak.unsqueeze(-1)
    same_stronger = same_valid & (
        (p_on_qt > p_self) | ((p_on_qt == p_self) & (q_idx[None, None, None, :] < q_idx[None, None, :, None]))
    )

    same_dom_iou = iou_qq.masked_fill(~same_stronger, 0.0).max(dim=-1).values
    same_ov35 = same_valid & (iou_qq >= 0.35)
    max_nei_p = p_on_qt.masked_fill(~same_ov35, 0.0).max(dim=-1).values
    same_dom_ratio = torch.where(
        same_ov35.any(dim=-1),
        (p_peak - max_nei_p) / (p_peak + max_nei_p + bg_noise_floor),
        torch.ones_like(p_peak),
    )
    same_crowd = torch.tanh(0.40 * torch.log1p(p_on_qt.masked_fill(~same_ov35, 0.0).sum(dim=-1)))

    layer_pos = torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32).view(1, L, 1).expand(B, L, Q)

    phi22 = torch.stack(
        [
            p_peak,
            ent,
            sem_margin,
            sharp_rel,
            torch.stack(r_prev_list, dim=1),
            torch.stack(dp_list, dim=1),
            torch.stack(kl_list, dim=1),
            area_norm,
            ar_norm,
            torch.stack(nwd1_list, dim=1),
            torch.stack(nwd2_list, dim=1),
            torch.stack(iou1_list, dim=1),
            torch.stack(iou2_list, dim=1),
            layer_pos,
            torch.stack(hcos1_list, dim=1),
            torch.stack(hcos2_list, dim=1),
            cos_first,
            cos_last,
            torch.stack(hstab_list, dim=1),
            same_dom_iou,
            same_dom_ratio,
            same_crowd,
        ],
        dim=-1,
    )  # (B, L, Q, 22)
    return boxes, hidden, torch.stack(dh_rel_list, dim=1), phi22


class DepthSharedTriStateHead(nn.Module):
    """Unified 22,557-Parameter Depth-Shared Tri-State Trajectory Head (0 Markov Matrices).

    Drives BOTH:
      - 1.00x Ratio-Preserving Trust Calibration via ``(P(s0), P(s1), P(s2))``
      - Adaptive Selective Crop-Zoom ('Where to Look', 0 HFlip) via ``P(s1)`` ambiguity field.
    """

    def __init__(self, d_model: int = 256, sigma_grid: float = 0.012, dropout: float = 0.10) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sigma_grid = float(sigma_grid)
        self.raw_cal_betas = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        self.in_scale = nn.Parameter(torch.ones(22, dtype=torch.float32))
        self.in_bias = nn.Parameter(torch.zeros(22, dtype=torch.float32))
        self.phi_proj = nn.Sequential(
            nn.Linear(22, 48),
            nn.GELU(),
        )
        self.dh_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(self.d_model, 36),
            nn.GELU(),
        )
        self.h_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(0.30),
            nn.Linear(self.d_model, 24),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(48 + 36 + 24, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 3),
        )

    def get_cal_betas(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Distinct bounded suppression strengths (beta_0 for s0 BG, beta_1 for s1 Duplicates) in (0, 0.40)."""
        betas = 0.40 * torch.sigmoid(self.raw_cal_betas)
        return betas[0], betas[1]

    def get_cal_beta(self) -> torch.Tensor:
        b0, b1 = self.get_cal_betas()
        return 0.5 * (b0 + b1)

    def mod_factor(self, last_posteriors: torch.Tensor) -> torch.Tensor:
        """Per-query ratio-preserving trust multiplier 1 - beta_0 * P(s0) - beta_1 * P(s1) in [0.20, 1.00]."""
        b0, b1 = self.get_cal_betas()
        b0 = b0.to(device=last_posteriors.device, dtype=torch.float32)
        b1 = b1.to(device=last_posteriors.device, dtype=torch.float32)
        return (1.0 - b0 * last_posteriors[..., 0] - b1 * last_posteriors[..., 1]).clamp(0.20, 1.0)

    def calibrate_with_posteriors(self, phrase_probs: torch.Tensor, last_posteriors: torch.Tensor) -> torch.Tensor:
        mod = self.mod_factor(last_posteriors.float())
        return (phrase_probs.float() * mod.unsqueeze(-1)).clamp(0.0, 1.0)

    def forward(self, traj: DecoderTrajectory) -> TriStateOutput:
        boxes, hidden, dh_rel, phi22 = extract_clean_tristate_22d(traj, sigma_grid=self.sigma_grid)
        phi_emb = self.phi_proj(phi22 * self.in_scale + self.in_bias)
        fused = torch.cat([phi_emb, self.dh_proj(dh_rel), self.h_proj(hidden)], dim=-1)
        posteriors = F.softmax(self.classifier(fused), dim=-1)  # (B, L, Q, 3)
        stabilized_boxes = stabilize_early_converged_boxes(boxes, posteriors, sigma_grid=self.sigma_grid)
        last_p = posteriors[:, -1]
        return TriStateOutput(
            state_posteriors=posteriors,
            stabilized_boxes=stabilized_boxes,
            winner_belief=last_p[:, :, 2],
            ambiguous_belief=last_p[:, :, 1],
            background_belief=last_p[:, :, 0],
        )


class TriStateTrajectoryLoss(nn.Module):
    """6-Layer Physical 1-to-1 Trajectory Supervision + IoU-Weighted Pairwise Calibrated AP Ranking Loss."""

    def __init__(
        self,
        mid_layer_weight: float = 0.35,
        ranking_weight: float = 0.75,
        winner_min_iou: float = 0.40,
    ) -> None:
        super().__init__()
        self.mid_layer_weight = float(mid_layer_weight)
        self.ranking_weight = float(ranking_weight)
        self.winner_min_iou = float(winner_min_iou)

    def forward(
        self,
        model: DepthSharedTriStateHead,
        out: TriStateOutput,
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
            ious_all = pairwise_iou_xyxy(box_cxcywh_to_xyxy(all_boxes[b].reshape(L * Q, 4)), gt_xyxy).view(L, Q, -1)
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

            row_ind, col_ind = linear_sum_assignment((-iou6 - 0.5 * gt_prob_mat).detach().cpu().numpy())

            # Physical layer-wise targets in {0=s0 BG, 1=s1 Ambiguous/Competing, 2=s2 1-to-1 Winner}
            y_layers = (ious_all.max(dim=-1).values >= 0.18).long()
            winner_idx_list: list[int] = []
            winner_ious: list[float] = []
            for r, c in zip(row_ind, col_ind):
                iou_rc6 = float(iou6[r, c].item())
                if iou_rc6 >= self.winner_min_iou:
                    winner_idx_list.append(int(r))
                    winner_ious.append(iou_rc6)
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
                sel_s1 = s1_idx[torch.topk(peak_p[s1_idx], k=min(int(s1_idx.numel()), 2 * n_pos)).indices]
                parts.append(sel_s1)
                hard_neg_parts.append(sel_s1)
            if s0_idx.numel() > 0:
                sel_s0h = s0_idx[torch.topk(peak_p[s0_idx], k=min(int(s0_idx.numel()), 3 * n_pos)).indices]
                parts.append(sel_s0h)
                hard_neg_parts.append(sel_s0h)
                parts.append(s0_idx[torch.randperm(s0_idx.numel(), device=device)[: min(int(s0_idx.numel()), n_pos)]])

            if not parts:
                continue
            sel_idx = torch.unique(torch.cat(parts))
            post_last = out.state_posteriors[b, -1, sel_idx].clamp(min=1e-6)
            ce_last = F.nll_loss(torch.log(post_last), targets_last[sel_idx])

            if L >= 3:
                post_mid = out.state_posteriors[b, 1 : L - 1, sel_idx].reshape(-1, 3).clamp(min=1e-6)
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
                    iou_w = (0.5 + 0.5 * torch.tensor(winner_ious, dtype=torch.float32, device=device)).unsqueeze(1).expand_as(rel_diff)
                    rank_losses.append((iou_w[confusing] * F.softplus(8.0 * rel_diff[confusing])).mean())

        zero = out.state_posteriors.sum() * 0.0
        l_state = torch.stack(state_losses).mean() if state_losses else zero
        l_rank = torch.stack(rank_losses).mean() if rank_losses else zero
        return {
            "total_loss": l_state + self.ranking_weight * l_rank,
            "loss_tristate_ce": l_state,
            "loss_ranking": l_rank,
        }
