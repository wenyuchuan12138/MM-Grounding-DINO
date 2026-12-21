"""Step 2: Neural Latent-State HMM-Grounding-DINO Decoder (256-D, Category-Agnostic).

Upgrades Step 1's analytical Gaussian HMM to a lightweight (~0.17M params, <0.1% of 172M
frozen backbone) Neural Hidden Markov Model running in ONE single forward pass (1x speed,
0 TTA, 0 WBF, 100% generalist open-vocabulary):

1. **Neural Emission Head P_theta(o^(l) | S^(l))**:
   Reads frozen 256-D decoder hidden states h_q^(l), inter-layer evolution delta_h_q^(l),
   and 6-D explicit Markov kinematics (peak prob, entropy, NWD step, semantic consistency,
   log area, normalized depth) to cleanly separate converged objects (s2) from static
   background queries (s0).
2. **Learnable Row-Stochastic 3x3 Transition Matrix A_theta & Exact Log-Space Forward Filter**:
   Computes normalized forward beliefs alpha_q^(l)(s) across l = 1..6 via torch.logsumexp.
3. **HMM Belief-Gated 256-D Feature Aggregation + Zero-Init Residual Refiners**:
   Aggregates 256-D features across depth weighted by alpha_q^(l)(s2), then predicts
   category-agnostic cross-modal semantic & box residual refinements initialized strictly
   at ZERO (step-0 exact match with Paper MM-G-T(c3) Layer-6 baseline).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.utils.geometry import (
    binary_entropy,
    box_cxcywh_to_xyxy,
    paired_giou_cxcywh,
    paired_nwd_cxcywh,
    pairwise_iou_xyxy,
)


DEFAULT_INIT_A = (
    (0.78, 0.20, 0.02),
    (0.24, 0.44, 0.32),
    (0.02, 0.12, 0.86),
)
DEFAULT_INIT_PI = (0.65, 0.30, 0.05)


@dataclass
class NeuralHMMOutput:
    """Outputs of the 256-D Neural Latent-State HMM Decoder."""

    final_logits: torch.Tensor       # (B, Q, T) sanitized + refined open-vocab logits
    final_boxes: torch.Tensor        # (B, Q, 4) normalized cxcywh refined boxes
    state_posteriors: torch.Tensor   # (B, L, Q, 3) normalized forward beliefs alpha^(l)(s)
    layer_weights: torch.Tensor      # (B, L, Q) belief-gated feature aggregation weights
    converged_belief: torch.Tensor   # (B, Q) final-layer alpha^(L)(s2)
    transition_matrix: torch.Tensor  # (3, 3) current row-stochastic A_theta


def _sanitize_logits(logits: torch.Tensor, text_token_mask: torch.Tensor | None) -> torch.Tensor:
    """Replace IEEE-754 -inf/+inf/NaN padding logits safely to avoid (-inf)*0 = NaN."""
    clean = torch.nan_to_num(logits.float(), nan=-20.0, neginf=-20.0, posinf=20.0).clamp(-20.0, 20.0)
    if text_token_mask is not None:
        m = text_token_mask
        while m.ndim < clean.ndim:
            m = m.unsqueeze(1)
        clean = clean.masked_fill(~m.bool(), -20.0)
    return clean


def _sigmoid_focal_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * ((1.0 - pt).clamp(min=0.0) ** gamma) * bce


class NeuralLatentHMMDecoder(nn.Module):
    """Category-agnostic 256-D Neural 3-State HMM cross-layer decoder."""

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 64,
        refiner_dim: int = 128,
        sigma_grid: float = 0.012,
        max_box_logit_delta: float = 0.15,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sigma_grid = float(sigma_grid)
        self.max_box_logit_delta = float(max_box_logit_delta)

        # Learnable row-stochastic 3x3 transition matrix A_theta and initial prior pi_theta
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

        # Belief-gated cross-layer 256-D feature aggregation weights
        self.depth_logits = nn.Parameter(torch.tensor([-2.0, -1.5, -0.8, 0.0, 0.6, 1.2], dtype=torch.float32))
        self.s2_weight_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        # Zero-initialized open-vocab residual semantic refiner
        feat_dim = self.d_model * 2 + 3
        self.sem_refiner = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, refiner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(refiner_dim, self.d_model),
        )
        nn.init.zeros_(self.sem_refiner[-1].weight)
        nn.init.zeros_(self.sem_refiner[-1].bias)

        # Zero-initialized scalar belief modulation on class logits
        self.hmm_logit_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Zero-initialized residual box refiner
        self.box_refiner = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        nn.init.zeros_(self.box_refiner[-1].weight)
        nn.init.zeros_(self.box_refiner[-1].bias)

    def _get_depth_logits(self, num_layers: int, device: torch.device) -> torch.Tensor:
        if num_layers == self.depth_logits.numel():
            return self.depth_logits.to(device=device, dtype=torch.float32)
        return torch.linspace(-2.0, 1.2, steps=num_layers, device=device, dtype=torch.float32)

    def forward(self, traj: DecoderTrajectory) -> NeuralHMMOutput:
        if traj.layer_hidden_states is None:
            raise ValueError("NeuralLatentHMMDecoder requires traj.layer_hidden_states (B, L, Q, D).")

        boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)  # (B, L, Q, 4)
        hidden = traj.layer_hidden_states.float()                  # (B, L, Q, D)
        logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)  # (B, L, Q, T)
        B, L, Q, T = logits.shape
        device = logits.device

        # 1. Per-layer 6-D explicit Markov kinematics + 256-D neural emission logits
        probs = torch.sigmoid(logits)
        p_peak = probs.max(dim=-1).values  # (B, L, Q)
        ent = binary_entropy(p_peak.clamp(1e-6, 1.0 - 1e-6))
        area = (boxes[..., 2] * boxes[..., 3]).clamp(min=1e-6)
        log_area = torch.log(area)

        nwd_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
        cons_list = [torch.full((B, Q), 0.70, device=device, dtype=torch.float32)]
        dh_list = [torch.zeros((B, Q, self.d_model), device=device, dtype=torch.float32)]
        for l_idx in range(1, L):
            nwd_l = paired_nwd_cxcywh(boxes[:, l_idx], boxes[:, l_idx - 1], sigma_grid=self.sigma_grid)
            nwd_list.append(nwd_l.clamp(0.0, 1.0))
            diff_p = (probs[:, l_idx] - probs[:, l_idx - 1]).abs().max(dim=-1).values
            cons_list.append((1.0 - 0.5 * diff_p).clamp(0.0, 1.0))
            dh_list.append(hidden[:, l_idx] - hidden[:, l_idx - 1])

        nwd_step = torch.stack(nwd_list, dim=1)     # (B, L, Q)
        sem_cons = torch.stack(cons_list, dim=1)    # (B, L, Q)
        delta_h = torch.stack(dh_list, dim=1)       # (B, L, Q, D)
        depth_feat = torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32).view(1, L, 1).expand(B, L, Q)

        kin_feats = torch.stack([p_peak, ent, nwd_step, sem_cons, log_area, depth_feat], dim=-1)  # (B, L, Q, 6)
        h_emb = self.h_proj(hidden)
        dh_emb = self.dh_proj(delta_h)
        emit_in = torch.cat([h_emb, dh_emb, kin_feats], dim=-1)
        log_emit = F.log_softmax(self.emit_head(emit_in), dim=-1)  # (B, L, Q, 3)

        # 2. Exact log-space HMM Forward Filter across layers 1..L
        log_pi = F.log_softmax(self.log_pi_raw, dim=-1)          # (3,)
        log_A = F.log_softmax(self.log_A_raw, dim=-1)            # (3, 3)
        trans_A = log_A.exp()

        alpha_list: list[torch.Tensor] = []
        log_alpha = log_pi.view(1, 1, 3) + log_emit[:, 0]        # (B, Q, 3)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        alpha_list.append(log_alpha.exp())

        for l_idx in range(1, L):
            log_pred = torch.logsumexp(log_alpha.unsqueeze(-1) + log_A.view(1, 1, 3, 3), dim=-2)
            log_alpha = log_pred + log_emit[:, l_idx]
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            alpha_list.append(log_alpha.exp())

        state_posteriors = torch.stack(alpha_list, dim=1)  # (B, L, Q, 3)
        s2_belief = state_posteriors[:, :, :, 2]           # (B, L, Q)

        # 3. HMM belief-gated 256-D cross-layer feature aggregation
        d_logits = self._get_depth_logits(L, device).view(1, L, 1)
        layer_w_logits = d_logits + self.s2_weight_scale * s2_belief
        layer_weights = F.softmax(layer_w_logits, dim=1)   # (B, L, Q)
        h_agg = (layer_weights.unsqueeze(-1) * hidden).sum(dim=1)  # (B, Q, D)

        h_last = hidden[:, -1]
        b_last = boxes[:, -1]
        alpha_last = state_posteriors[:, -1]               # (B, Q, 3)
        converged_belief = alpha_last[:, :, 2]             # (B, Q)

        # 4. Zero-initialized residual semantic & box refiners
        ref_feat = torch.cat([h_agg, h_agg - h_last, alpha_last], dim=-1)  # (B, Q, 2D+3)

        last_logits = logits[:, -1]  # (B, Q, T)
        delta_logits = torch.zeros_like(last_logits)
        if traj.encoder_text_hidden_state is not None:
            enc_text = traj.encoder_text_hidden_state.float()  # (B, T_enc, D)
            delta_h_sem = self.sem_refiner(ref_feat)           # (B, Q, D)
            t_min = min(int(enc_text.shape[1]), T)
            scale = 1.0 / math.sqrt(float(self.d_model))
            d_sub = torch.einsum("bqd,btd->bqt", delta_h_sem, enc_text[:, :t_min, :]) * scale
            delta_logits[:, :, :t_min] = d_sub

        s2_logit = torch.logit(converged_belief.clamp(1e-4, 1.0 - 1e-4)).unsqueeze(-1)
        final_logits = _sanitize_logits(last_logits + delta_logits + self.hmm_logit_beta * s2_logit, traj.text_token_mask)

        delta_box = self.box_refiner(ref_feat)  # (B, Q, 4)
        final_boxes = torch.sigmoid(
            torch.logit(b_last.clamp(1e-4, 1.0 - 1e-4)) + self.max_box_logit_delta * torch.tanh(delta_box)
        )

        return NeuralHMMOutput(
            final_logits=final_logits,
            final_boxes=final_boxes,
            state_posteriors=state_posteriors,
            layer_weights=layer_weights,
            converged_belief=converged_belief,
            transition_matrix=trans_A,
        )


class NeuralHMMLoss(nn.Module):
    """Hard-negative balanced multi-task loss for NeuralLatentHMMDecoder."""

    def __init__(
        self,
        hmm_state_weight: float = 1.5,
        cls_weight: float = 2.0,
        box_l1_weight: float = 3.0,
        box_giou_weight: float = 1.5,
        prior_kl_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.hmm_state_weight = float(hmm_state_weight)
        self.cls_weight = float(cls_weight)
        self.box_l1_weight = float(box_l1_weight)
        self.box_giou_weight = float(box_giou_weight)
        self.prior_kl_weight = float(prior_kl_weight)

    def forward(
        self,
        model: NeuralLatentHMMDecoder,
        out: NeuralHMMOutput,
        traj: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor],
        eval_token_mask_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = out.final_logits.device
        B, L, Q, _ = out.state_posteriors.shape
        last_boxes = traj.layer_boxes[:, -1].float().clamp(1e-4, 1.0 - 1e-4)
        last_probs = torch.sigmoid(_sanitize_logits(traj.layer_logits[:, -1], traj.text_token_mask))

        state_losses: list[torch.Tensor] = []
        cls_losses: list[torch.Tensor] = []
        box_l1_losses: list[torch.Tensor] = []
        box_giou_losses: list[torch.Tensor] = []

        for b in range(B):
            gt_b = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            gt_t = gt_token_masks_list[b].to(device=device, dtype=torch.float32)
            ev_t = eval_token_mask_list[b].to(device=device, dtype=torch.bool)
            if gt_b.numel() == 0 or not ev_t.any():
                continue

            iou_mat = pairwise_iou_xyxy(box_cxcywh_to_xyxy(last_boxes[b]), box_cxcywh_to_xyxy(gt_b))  # (Q, M)
            max_iou, best_gt = iou_mat.max(dim=-1)  # (Q,)

            # 3-State latent targets: s2 (>=0.50), s1 (0.20..0.50), s0 (<0.20)
            targets_s = torch.zeros((Q,), dtype=torch.long, device=device)
            targets_s[(max_iou >= 0.20) & (max_iou < 0.50)] = 1
            targets_s[max_iou >= 0.50] = 2

            pos_idx = torch.where(max_iou >= 0.45)[0]
            mid_idx = torch.where((max_iou >= 0.20) & (max_iou < 0.45))[0]
            neg_idx = torch.where(max_iou < 0.20)[0]

            # Hard-negative balanced sampling for HMM state supervision (crushes background s2!)
            n_pos = max(int(pos_idx.numel()), 4)
            selected_parts = [pos_idx, mid_idx]
            if neg_idx.numel() > 0:
                neg_scores = last_probs[b, neg_idx].max(dim=-1).values
                k_hard = min(int(neg_idx.numel()), 3 * n_pos)
                hard_sel = neg_idx[torch.topk(neg_scores, k=k_hard).indices]
                selected_parts.append(hard_sel)
                k_rand = min(int(neg_idx.numel()), n_pos)
                perm = torch.randperm(neg_idx.numel(), device=device)[:k_rand]
                selected_parts.append(neg_idx[perm])

            sel_idx = torch.unique(torch.cat([p for p in selected_parts if p.numel() > 0]))
            if sel_idx.numel() > 0:
                post_last = out.state_posteriors[b, -1, sel_idx].clamp(min=1e-6)
                ce_last = F.nll_loss(torch.log(post_last), targets_s[sel_idx])
                mid_l = max(0, L - 3)
                post_mid = out.state_posteriors[b, mid_l, sel_idx].clamp(min=1e-6)
                ce_mid = F.nll_loss(torch.log(post_mid), targets_s[sel_idx])
                state_losses.append(ce_last + 0.35 * ce_mid)

                # Balanced open-vocab focal classification loss on eval tokens only
                logits_sel = out.final_logits[b, sel_idx][:, ev_t]  # (S, T_ev)
                t_cls = torch.zeros_like(logits_sel)
                pos_mask = max_iou[sel_idx] >= 0.45
                if pos_mask.any():
                    t_cls[pos_mask] = gt_t[best_gt[sel_idx[pos_mask]]][:, ev_t]
                cls_losses.append(_sigmoid_focal_with_logits(logits_sel, t_cls).sum() / max(float(pos_mask.sum().item()), 1.0))

            # Positive-only box refinement loss (prevents coarse-layer drag on tight boxes)
            if pos_idx.numel() > 0:
                pb = out.final_boxes[b, pos_idx]
                gb = gt_b[best_gt[pos_idx]]
                box_l1_losses.append(F.l1_loss(pb, gb))
                box_giou_losses.append((1.0 - paired_giou_cxcywh(pb, gb)).mean())

        zero = out.final_logits.sum() * 0.0
        l_state = torch.stack(state_losses).mean() if state_losses else zero
        l_cls = torch.stack(cls_losses).mean() if cls_losses else zero
        l_l1 = torch.stack(box_l1_losses).mean() if box_l1_losses else zero
        l_giou = torch.stack(box_giou_losses).mean() if box_giou_losses else zero

        # Gentle KL anchor on transition matrix A_theta toward absorbing-state prior
        log_A = F.log_softmax(model.log_A_raw, dim=-1)
        prior_A = model.prior_A.to(device=device, dtype=torch.float32).clamp(min=1e-6)
        l_kl = F.kl_div(log_A, prior_A, reduction="batchmean")

        total = (
            self.hmm_state_weight * l_state
            + self.cls_weight * l_cls
            + self.box_l1_weight * l_l1
            + self.box_giou_weight * l_giou
            + self.prior_kl_weight * l_kl
        )
        return {
            "total_loss": total,
            "loss_hmm_state": l_state,
            "loss_cls": l_cls,
            "loss_box_l1": l_l1,
            "loss_box_giou": l_giou,
            "loss_prior_kl": l_kl,
        }
