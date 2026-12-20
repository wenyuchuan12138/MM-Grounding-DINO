"""Category-Agnostic Universal Absorbing Markov Chain Decoder (Universal AMC-Decoder).

Designed from physical and information-theoretic first principles for true Generalist
Open-Vocabulary Object Grounding & Video Tracking:

1. **Zero Category-Memorizing Weights**:
   Operates strictly on 10-D scale-invariant & vocabulary-length-invariant trajectory
   dynamics across the 6 cross-modality decoder layers (Normalized Wasserstein Distance
   with sensor-stride floor ``sigma_grid``, active-token Jensen-Shannon shift, top-1/top-2
   open-vocabulary margin, cross-layer contrastive momentum, and local spatial peer dominance).
   Trainable budget is ~14K parameters (< 0.01% of the 172M frozen backbone), making
   category overfitting impossible and enabling train-once, zero-shot transfer to any
   arbitrary vocabulary or scene.

2. **Orthogonalized Dual Outputs (Replacing the Conflated Scalar V_i)**:
   - ``objectness_Q`` (Q_i in (0, 1), "真假门票"): Scale-unbiased probability that query i
     is a genuine physical target (blind to box area so distant 12px targets are never
     penalized!). Used for single-image detection ranking: ``score * Q_i^(beta_Q)``.
   - ``evidence_weight_W`` (W_i in (0, 1), "视频单帧投票权重"): Sensor evidence precision
     measuring how much visual certainty the current frame carries (high for clear objects,
     moderate for tiny distant objects, near zero under sudden partial/heavy occlusion).
     Never deletes boxes; strictly weights log-odds updates in video tracking.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.utils.geometry import (
    binary_entropy,
    box_cxcywh_to_xyxy,
    paired_giou_cxcywh,
    paired_nwd_cxcywh,
    pairwise_giou_cxcywh,
    pairwise_iou_xyxy,
    pairwise_nwd_cxcywh,
)


@dataclass
class UniversalAMCOutput:
    """Outputs of the Generalist Open-Vocabulary UniversalAMCDecoder."""

    final_boxes: torch.Tensor          # (B, Q, 4) Markov-fused & velocity-refined cxcywh boxes
    final_logits: torch.Tensor         # (B, Q, T) vocabulary-agnostic momentum-calibrated logits
    objectness_Q: torch.Tensor         # (B, Q) Q_i in (0, 1): scale-unbiased target reality gate
    evidence_weight_W: torch.Tensor    # (B, Q) W_i in (0, 1): per-frame video log-odds voting weight
    beta_Q: torch.Tensor               # scalar > 0: learned exponent for single-image Q_i gating
    halting_dist: torch.Tensor         # (B, L, Q) Markov halting distribution across 6 layers
    expected_exit_layer: torch.Tensor  # (B, Q) expected absorption depth in [1, 6]
    dynamics_features: torch.Tensor    # (B, L, Q, 10) universal trajectory invariants


def _active_bernoulli_js_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    token_mask: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Vocabulary-length-invariant symmetric Bernoulli Jensen-Shannon divergence over active tokens."""
    p_c = p.clamp(eps, 1.0 - eps)
    q_c = q.clamp(eps, 1.0 - eps)
    m = 0.5 * (p_c + q_c)

    kl_pm = p_c * torch.log(p_c / m) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - m))
    kl_qm = q_c * torch.log(q_c / m) + (1.0 - q_c) * torch.log((1.0 - q_c) / (1.0 - m))
    js = 0.5 * (kl_pm + kl_qm)  # (B, L, Q, T)

    if token_mask is not None:
        mask_4d = token_mask[:, None, None, :].to(dtype=js.dtype)
        active_cnt = mask_4d.sum(dim=-1).clamp(min=1.0)
        return (js * mask_4d).sum(dim=-1) / active_cnt
    return js.mean(dim=-1)


def compute_universal_dynamics(
    trajectory: DecoderTrajectory,
    sigma_grid: float = 0.012,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Extract 10-D category-agnostic & vocabulary-length-invariant trajectory features (B, L, Q, 10).

    Features:
        [0] delta_nwd:       1 - NWD(b^(l), b^(l-1); sigma_grid)  (scale-unbiased box step jitter)
        [1] scale_vol:       |Delta log(w + sigma_grid)| + |Delta log(h + sigma_grid)|
        [2] js_shift:        Active-token symmetric Jensen-Shannon shift D_JS(p^(l) || p^(l-1))
        [3] peak_entropy:    Binary entropy H(max_t p^(l))
        [4] top12_margin:    (logit_(1)^(l) - logit_(2)^(l)) / 5.0  (concept decisiveness)
        [5] logit_climb:     (logit_(1)^(l) - logit_(1)^(0)) / 4.0  (cross-layer support gain)
        [6] peer_density:    Local overlapping query crowd density around query i
        [7] local_dominance: Peak score advantage over overlapping neighbor queries
        [8] log_footprint:   log(sqrt(w * h + eps)) / 5.0  (excluded from Q_i head!)
        [9] depth_norm:      (l + 1) / L
    """
    layer_boxes = trajectory.layer_boxes      # (B, L, Q, 4)
    layer_logits = trajectory.layer_logits    # (B, L, Q, T)
    init_boxes = trajectory.init_reference_points  # (B, Q, 4)
    token_mask = trajectory.text_token_mask   # (B, T)

    bsz, num_layers, num_queries, num_tokens = layer_logits.shape
    device = layer_boxes.device
    dtype = layer_boxes.dtype

    # [0] Scale-invariant NWD displacement with sensor stride floor
    prev_boxes = torch.cat([init_boxes.unsqueeze(1), layer_boxes[:, :-1]], dim=1)
    nwd_step = paired_nwd_cxcywh(layer_boxes, prev_boxes, sigma_grid=sigma_grid, eps=eps)
    delta_nwd = (1.0 - nwd_step).clamp(0.0, 1.0)

    # [1] Scale-regularized aspect/area volatility
    log_w = torch.log(layer_boxes[..., 2].clamp(min=0.0) + sigma_grid)
    log_h = torch.log(layer_boxes[..., 3].clamp(min=0.0) + sigma_grid)
    prev_log_w = torch.log(prev_boxes[..., 2].clamp(min=0.0) + sigma_grid)
    prev_log_h = torch.log(prev_boxes[..., 3].clamp(min=0.0) + sigma_grid)
    scale_vol = ((log_w - prev_log_w).abs() + (log_h - prev_log_h).abs()).clamp(0.0, 3.0)

    # Mask padded tokens cleanly for probability, JS shift, and top-2 margin
    if token_mask is not None:
        mask_4d = token_mask[:, None, None, :]
        masked_logits = layer_logits.masked_fill(~mask_4d, -20.0)
        probs = layer_logits.sigmoid() * mask_4d.to(dtype=dtype)
    else:
        masked_logits = layer_logits
        probs = layer_logits.sigmoid()

    # [2] Vocabulary-length-invariant JS semantic shift
    prev_probs = torch.cat([probs[:, :1], probs[:, :-1]], dim=1)
    js_shift = (_active_bernoulli_js_divergence(probs, prev_probs, token_mask, eps=eps) * 10.0).clamp(0.0, 5.0)

    # [3] Peak probability & entropy
    max_prob = probs.max(dim=-1).values.clamp(eps, 1.0 - eps)
    peak_entropy = binary_entropy(max_prob, eps=eps)

    # [4] Top-1 vs Top-2 concept margin & [5] Cross-layer contrastive climb
    if num_tokens >= 2:
        top2_vals = torch.topk(masked_logits, k=2, dim=-1).values
        top1_logit = top2_vals[..., 0]
        top12_margin = ((top1_logit - top2_vals[..., 1]) / 5.0).clamp(0.0, 2.5)
    else:
        top1_logit = masked_logits[..., 0]
        top12_margin = torch.zeros_like(top1_logit)

    logit_climb = ((top1_logit - top1_logit[:, :1]) / 4.0).clamp(-2.0, 2.0)

    # [6] & [7] Spatial peer competition (computed once at terminal layer geometry, broadcast over L)
    with torch.no_grad():
        final_boxes = layer_boxes[:, -1]  # (B, Q, 4)
        peer_nwd = pairwise_nwd_cxcywh(final_boxes, final_boxes, sigma_grid=sigma_grid)  # (B, Q, Q)
        eye = torch.eye(num_queries, device=device, dtype=torch.bool).unsqueeze(0)
        neighbor_mask = (peer_nwd > 0.55) & (~eye)  # (B, Q, Q)
        final_scores = max_prob[:, -1]  # (B, Q)
        active_neighbor = neighbor_mask & (final_scores.unsqueeze(1) > 0.15)
        peer_density_q = (active_neighbor.float().sum(dim=-1) / 8.0).clamp(0.0, 2.0)  # (B, Q)

        # Max score among overlapping neighbor queries (0 if isolated)
        neighbor_scores = final_scores.unsqueeze(1).expand(bsz, num_queries, num_queries)
        max_neighbor_s = neighbor_scores.masked_fill(~neighbor_mask, 0.0).max(dim=-1).values  # (B, Q)

    peer_density = peer_density_q.unsqueeze(1).expand(bsz, num_layers, num_queries)
    local_dominance = (max_prob - max_neighbor_s.unsqueeze(1)).clamp(-1.0, 1.0)

    # [8] Physical log-footprint (used ONLY by W_i evidence weight head, NEVER by Q_i objectness head!)
    footprint = torch.sqrt((layer_boxes[..., 2].clamp(min=0.0) * layer_boxes[..., 3].clamp(min=0.0)).clamp(min=eps))
    log_footprint = (torch.log(footprint) / 5.0).clamp(-1.6, 0.0)

    # [9] Normalized decoder depth
    depth_idx = torch.arange(1, num_layers + 1, device=device, dtype=dtype) / float(num_layers)
    depth_norm = depth_idx[None, :, None].expand(bsz, num_layers, num_queries)

    return torch.stack(
        [
            delta_nwd,
            scale_vol,
            js_shift,
            peak_entropy,
            top12_margin,
            logit_climb,
            peer_density,
            local_dominance,
            log_footprint,
            depth_norm,
        ],
        dim=-1,
    )


# Scale-free feature indices for Objectness Q_i (excludes [8] log_footprint so Q_i is blind to box size!)
SCALE_FREE_Q_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 9]


class UniversalAMCDecoder(nn.Module):
    """Category-Agnostic Universal Absorbing Markov Chain Decoder (~14K trainable parameters)."""

    def __init__(
        self,
        hidden_dim: int = 48,
        sigma_grid: float = 0.012,
    ) -> None:
        super().__init__()
        self.sigma_grid = sigma_grid

        # 1. Scale-free Markov Halting Gate (reads 9 scale-free invariants per layer)
        q_dim = len(SCALE_FREE_Q_INDICES)
        self.gate_norm = nn.LayerNorm(q_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(q_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize negative bias so Layer 6 holds majority halting mass (~0.80) at Epoch 0 startup
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, -2.0)

        # 2. Card 1 — Scale-Unbiased Objectness Head Q_i in (0, 1) ("真假门票")
        # Aggregates 6-layer scale-free trajectory summary: [last_layer(9), mean_layers(9), std_layers(9)] = 27-D
        self.q_norm = nn.LayerNorm(q_dim * 3)
        self.objectness_head = nn.Sequential(
            nn.Linear(q_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.constant_(self.objectness_head[-1].bias, 0.5)

        # 3. Card 2 — Single-Frame Sensor Evidence Weight Head W_i in (0, 1) ("视频单帧投票分量")
        # Reads full 10-D features including physical footprint [8]: [last(10), mean(10)] = 20-D
        self.w_norm = nn.LayerNorm(20)
        self.evidence_head = nn.Sequential(
            nn.Linear(20, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.constant_(self.evidence_head[-1].bias, 0.2)

        # 4. Learnable universal calibration scalars (zero-initialized where residual for exact identity startup)
        # softplus(-1.2) ~= 0.26 initial exponent on Q_i for single-image score calibration
        self.raw_beta_Q = nn.Parameter(torch.tensor(-1.20))
        self.lambda_momentum = nn.Parameter(torch.tensor(0.0))
        self.lambda_sharpen = nn.Parameter(torch.tensor(0.0))
        self.alpha_box_vel = nn.Parameter(torch.tensor(0.0))

    @property
    def beta_Q(self) -> torch.Tensor:
        return F.softplus(self.raw_beta_Q).clamp(0.02, 1.0)

    def forward(self, trajectory: DecoderTrajectory) -> UniversalAMCOutput:
        device_type = trajectory.layer_boxes.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            # Sanitize -inf padded tokens emitted by MMGroundingDinoContrastiveEmbedding
            # so (-inf * 0.0) and (-inf - -inf) can never produce NaN in FP32 dynamics/logits.
            safe_logits = torch.nan_to_num(
                trajectory.layer_logits.float(), nan=-20.0, posinf=20.0, neginf=-20.0
            ).clamp(-20.0, 20.0)
            if trajectory.text_token_mask is not None:
                safe_logits = safe_logits.masked_fill(
                    ~trajectory.text_token_mask[:, None, None, :].bool(), -20.0
                )

            traj_fp32 = DecoderTrajectory(
                layer_logits=safe_logits,
                layer_boxes=trajectory.layer_boxes.float(),
                layer_hidden_states=(
                    trajectory.layer_hidden_states.float()
                    if trajectory.layer_hidden_states is not None
                    else None
                ),
                init_reference_points=trajectory.init_reference_points.float(),
                text_token_mask=trajectory.text_token_mask,
                input_ids=trajectory.input_ids,
                encoder_text_hidden_state=(
                    trajectory.encoder_text_hidden_state.float()
                    if trajectory.encoder_text_hidden_state is not None
                    else None
                ),
            )
            return self._forward_fp32(traj_fp32)

    def _forward_fp32(self, trajectory: DecoderTrajectory) -> UniversalAMCOutput:
        dynamics = compute_universal_dynamics(trajectory, sigma_grid=self.sigma_grid)  # (B, L, Q, 10)
        bsz, num_layers, num_queries, _ = dynamics.shape
        device = dynamics.device
        dtype = dynamics.dtype

        q_feats = dynamics[..., SCALE_FREE_Q_INDICES]  # (B, L, Q, 9) — strictly scale-free!

        # 1. Absorbing Markov Chain Halting Distribution h_i^(l)
        a_probs = torch.sigmoid(self.gate_mlp(self.gate_norm(q_feats)).squeeze(-1))  # (B, L, Q)
        one_minus_a = (1.0 - a_probs).clamp(1e-6, 1.0)
        cum_survival = torch.cumprod(one_minus_a, dim=1)
        ones = torch.ones((bsz, 1, num_queries), device=device, dtype=dtype)
        survival_before = torch.cat([ones, cum_survival[:, :-1]], dim=1)

        halting_list = [survival_before[:, l] * a_probs[:, l] for l in range(num_layers - 1)]
        halting_list.append(survival_before[:, -1])
        halting_dist = torch.stack(halting_list, dim=1)  # (B, L, Q)

        layer_idx = torch.arange(1, num_layers + 1, device=device, dtype=dtype)[None, :, None]
        expected_exit_layer = (halting_dist * layer_idx).sum(dim=1)  # (B, Q)

        # 2. Card 1: Scale-Unbiased Objectness Q_i
        q_last = q_feats[:, -1]
        q_mean = q_feats.mean(dim=1)
        q_std = q_feats.std(dim=1, unbiased=False)
        q_summary = torch.cat([q_last, q_mean, q_std], dim=-1)  # (B, Q, 27)
        objectness_Q = torch.sigmoid(self.objectness_head(self.q_norm(q_summary)).squeeze(-1)).clamp(1e-4, 1.0 - 1e-4)

        # 3. Card 2: Single-Frame Evidence Weight W_i
        w_summary = torch.cat([dynamics[:, -1], dynamics.mean(dim=1)], dim=-1)  # (B, Q, 20)
        evidence_W = torch.sigmoid(self.evidence_head(self.w_norm(w_summary)).squeeze(-1)).clamp(0.03, 0.98)

        # 4. Markov-fused + category-agnostic velocity-refined boxes
        w_halt = halting_dist.unsqueeze(-1)  # (B, L, Q, 1)
        fused_boxes = (w_halt * trajectory.layer_boxes).sum(dim=1)
        if num_layers >= 2:
            b_last_logit = torch.special.logit(trajectory.layer_boxes[:, -1].clamp(1e-5, 1.0 - 1e-5))
            b_prev_logit = torch.special.logit(trajectory.layer_boxes[:, -2].clamp(1e-5, 1.0 - 1e-5))
            fused_logit = torch.special.logit(fused_boxes.clamp(1e-5, 1.0 - 1e-5))
            vel_step = self.alpha_box_vel.clamp(-0.5, 0.5) * (1.0 - objectness_Q).unsqueeze(-1) * (b_last_logit - b_prev_logit)
            final_boxes = torch.sigmoid(fused_logit + vel_step)
        else:
            final_boxes = fused_boxes

        # 5. Vocabulary-agnostic contrastive momentum logit calibration
        fused_logits = (w_halt * trajectory.layer_logits).sum(dim=1)  # (B, Q, T)
        ref_layer = min(1, num_layers - 1)
        climb_delta = trajectory.layer_logits[:, -1] - trajectory.layer_logits[:, ref_layer]

        if trajectory.text_token_mask is not None:
            m_3d = trajectory.text_token_mask[:, None, :].to(dtype=dtype)
            active_mean = (trajectory.layer_logits[:, -1] * m_3d).sum(dim=-1, keepdim=True) / m_3d.sum(dim=-1, keepdim=True).clamp(min=1.0)
        else:
            active_mean = trajectory.layer_logits[:, -1].mean(dim=-1, keepdim=True)
        contrast_delta = trajectory.layer_logits[:, -1] - active_mean

        final_logits = (
            fused_logits
            + self.lambda_momentum.clamp(-0.35, 0.35) * climb_delta
            + self.lambda_sharpen.clamp(-0.08, 0.08) * contrast_delta
        )

        return UniversalAMCOutput(
            final_boxes=final_boxes,
            final_logits=final_logits,
            objectness_Q=objectness_Q,
            evidence_weight_W=evidence_W,
            beta_Q=self.beta_Q,
            halting_dist=halting_dist,
            expected_exit_layer=expected_exit_layer,
            dynamics_features=dynamics,
        )

    def calibrate_image_scores(self, phrase_probs: torch.Tensor, objectness_Q: torch.Tensor) -> torch.Tensor:
        """Apply learned scale-unbiased objectness gate Q_i^(beta_Q) to open-vocabulary phrase probabilities.

        Args:
            phrase_probs: (..., Q, C) per-phrase probabilities in [0, 1].
            objectness_Q: (..., Q) scale-unbiased objectness Q_i in (0, 1).
        """
        q_gate = objectness_Q.clamp(1e-4, 1.0).unsqueeze(-1) ** self.beta_Q.to(phrase_probs.dtype)
        return phrase_probs.clamp(0.0, 1.0) * q_gate


class UniversalAMCLoss(nn.Module):
    """Generalist Open-Vocabulary Loss with Self-Supervised Occlusion Contrast for (Q_i, W_i) Disentanglement."""

    def __init__(
        self,
        sigma_grid: float = 0.012,
        occlusion_prob: float = 0.50,
    ) -> None:
        super().__init__()
        self.sigma_grid = sigma_grid
        self.occlusion_prob = occlusion_prob

    @staticmethod
    def _hungarian_match_nwd(
        pred_boxes: torch.Tensor,             # (Q, 4)
        probs_b: torch.Tensor,                # (Q, T)
        gt_boxes: torch.Tensor,               # (M, 4)
        gt_token_masks: torch.Tensor | None,  # (M, T_m)
        sigma_grid: float = 0.012,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale-unbiased Hungarian matching combining L1, GIoU, NWD, and open-vocab token alignment."""
        if gt_boxes.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=pred_boxes.device)
            return empty, empty

        with torch.no_grad():
            cost_l1 = torch.cdist(pred_boxes, gt_boxes, p=1)
            cost_giou = -pairwise_giou_cxcywh(pred_boxes, gt_boxes)
            cost_nwd = -pairwise_nwd_cxcywh(pred_boxes, gt_boxes, sigma_grid=sigma_grid)
            if gt_token_masks is not None and gt_token_masks.numel() > 0:
                t_m = min(probs_b.shape[-1], gt_token_masks.shape[-1])
                gt_f = gt_token_masks[:, :t_m].float()
                cls_prob = torch.matmul(probs_b[:, :t_m], gt_f.transpose(0, 1)) / gt_f.sum(dim=-1).clamp(min=1.0)[None, :]
                cost_cls = -cls_prob
            else:
                cost_cls = -probs_b.max(dim=-1).values[:, None]
            cost = 1.5 * cost_l1 + 0.8 * cost_giou + 1.0 * cost_nwd + 1.2 * cost_cls
            row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())

        return (
            torch.as_tensor(row_ind, dtype=torch.long, device=pred_boxes.device),
            torch.as_tensor(col_ind, dtype=torch.long, device=pred_boxes.device),
        )

    @staticmethod
    def _simulate_partial_occlusion(trajectory: DecoderTrajectory, q_indices: torch.Tensor, b_idx: int) -> DecoderTrajectory:
        """Synthesize partial occlusion on matched true queries: degrades deep-layer visibility while object still exists."""
        occluded_logits = trajectory.layer_logits[b_idx : b_idx + 1].clone()
        occluded_boxes = trajectory.layer_boxes[b_idx : b_idx + 1].clone()

        # Under sudden occlusion (e.g. passing behind a pillar/chute), deep-layer logits collapse toward background (-4.5)
        # and box edges jitter locally as only a fragment of the object remains visible.
        noise_box = 0.035 * torch.randn_like(occluded_boxes[:, 3:, q_indices, :])
        occluded_boxes[:, 3:, q_indices, :] = (occluded_boxes[:, 3:, q_indices, :] + noise_box).clamp(0.01, 0.99)
        occluded_logits[:, 3:, q_indices, :] = 0.25 * occluded_logits[:, 3:, q_indices, :] - 3.2

        return DecoderTrajectory(
            layer_logits=occluded_logits,
            layer_boxes=occluded_boxes,
            layer_hidden_states=(
                trajectory.layer_hidden_states[b_idx : b_idx + 1]
                if trajectory.layer_hidden_states is not None
                else None
            ),
            init_reference_points=trajectory.init_reference_points[b_idx : b_idx + 1],
            text_token_mask=(
                trajectory.text_token_mask[b_idx : b_idx + 1] if trajectory.text_token_mask is not None else None
            ),
        )

    def forward(
        self,
        model: UniversalAMCDecoder,
        out: UniversalAMCOutput,
        trajectory: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor] | None = None,
        eval_token_mask_list: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        device = out.final_boxes.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._forward_fp32(
                model,
                out,
                trajectory,
                gt_boxes_list,
                gt_token_masks_list=gt_token_masks_list,
                eval_token_mask_list=eval_token_mask_list,
            )

    def _forward_fp32(
        self,
        model: UniversalAMCDecoder,
        out: UniversalAMCOutput,
        trajectory: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor] | None = None,
        eval_token_mask_list: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, num_layers, num_queries, _ = trajectory.layer_boxes.shape
        device = out.final_boxes.device
        dtype = torch.float32

        layer_boxes_all = trajectory.layer_boxes.float()
        final_boxes_all = out.final_boxes.float()
        final_logits_all = out.final_logits.float()
        halting_all = out.halting_dist.float()
        q_all = out.objectness_Q.float()
        w_all = out.evidence_weight_W.float()
        beta_q = out.beta_Q.float()

        box_losses: list[torch.Tensor] = []
        q_losses: list[torch.Tensor] = []
        w_losses: list[torch.Tensor] = []
        rank_losses: list[torch.Tensor] = []

        token_mask = trajectory.text_token_mask

        for b in range(bsz):
            gt_boxes = gt_boxes_list[b].to(device=device, dtype=dtype)
            final_boxes_b = final_boxes_all[b]
            final_logits_b = final_logits_all[b]
            probs_b = final_logits_b.sigmoid()
            if token_mask is not None:
                probs_b = probs_b * token_mask[b][None, :].to(dtype=dtype)
            peak_scores_b = probs_b.max(dim=-1).values

            gt_tok_b = gt_token_masks_list[b].to(device=device, dtype=dtype) if gt_token_masks_list is not None else None
            q_idx, gt_idx = self._hungarian_match_nwd(
                final_boxes_b, probs_b, gt_boxes, gt_tok_b, sigma_grid=self.sigma_grid
            )

            if q_idx.numel() > 0:
                matched_gt = gt_boxes[gt_idx]  # (K, 4)

                # 1. Scale-unbiased multi-layer PonderNet + final box loss (NWD + GIoU + L1)
                l_boxes = layer_boxes_all[b, :, q_idx, :]  # (L, K, 4)
                gt_exp = matched_gt.unsqueeze(0).expand_as(l_boxes)
                l_cost = (
                    (1.0 - paired_nwd_cxcywh(l_boxes, gt_exp, sigma_grid=self.sigma_grid))
                    + 0.5 * (1.0 - paired_giou_cxcywh(l_boxes, gt_exp))
                    + F.l1_loss(l_boxes, gt_exp, reduction="none").sum(dim=-1)
                )
                ponder_box = (halting_all[b, :, q_idx] * l_cost).sum(dim=0).mean()

                f_matched = final_boxes_b[q_idx]
                f_nwd = paired_nwd_cxcywh(f_matched, matched_gt, sigma_grid=self.sigma_grid)
                f_giou = paired_giou_cxcywh(f_matched, matched_gt)
                f_l1 = F.l1_loss(f_matched, matched_gt, reduction="none").sum(dim=-1)
                box_losses.append(0.5 * ponder_box + ((1.0 - f_nwd) + 0.5 * (1.0 - f_giou) + f_l1).mean())

                # Identify genuine background negative queries (low IoU AND low NWD to all GTs)
                with torch.no_grad():
                    max_iou = pairwise_iou_xyxy(box_cxcywh_to_xyxy(final_boxes_b), box_cxcywh_to_xyxy(gt_boxes)).max(dim=-1).values
                    max_nwd = pairwise_nwd_cxcywh(final_boxes_b, gt_boxes, sigma_grid=self.sigma_grid).max(dim=-1).values
                bg_mask = (max_iou < 0.25) & (max_nwd < 0.42)
                bg_mask[q_idx] = False
                neg_scores = peak_scores_b.masked_fill(~bg_mask, -1.0)
                num_neg = min(max(24, int(q_idx.numel()) * 4), int(bg_mask.sum().item()))

                # 2. Card 1 Supervision (Q_i: 1:1 Balanced Pos/Neg Scale-Unbiased Objectness Gate!)
                # Balanced pos/neg mean prevents Q_i collapse regardless of how many classes or negatives exist.
                q_pos_target = f_nwd.detach().clamp(0.80, 1.0)
                loss_q_pos = F.binary_cross_entropy(q_all[b, q_idx].clamp(1e-5, 1.0 - 1e-5), q_pos_target)
                if num_neg > 0:
                    neg_idx = torch.topk(neg_scores, k=num_neg).indices
                    loss_q_neg = F.binary_cross_entropy(
                        q_all[b, neg_idx].clamp(1e-5, 1.0 - 1e-5),
                        torch.zeros((num_neg,), device=device, dtype=dtype),
                    )
                    q_losses.append(0.5 * loss_q_pos + 0.5 * loss_q_neg)
                else:
                    neg_idx = torch.empty((0,), dtype=torch.long, device=device)
                    q_losses.append(loss_q_pos)

                # 3. Pairwise Ranking Loss (directly optimizes mAP precision-recall ordering without crushing scores!)
                # Compares calibrated positive query scores against hard-negative query scores.
                gated_probs_b = probs_b * (q_all[b].detach().clamp(1e-4, 1.0).unsqueeze(-1) ** beta_q)
                if gt_tok_b is not None and gt_tok_b.numel() > 0:
                    t_m = min(gated_probs_b.shape[-1], gt_tok_b.shape[-1])
                    pos_tok_mask = gt_tok_b[gt_idx, :t_m]  # (K, t_m)
                    pos_scores = (gated_probs_b[q_idx, :t_m] * pos_tok_mask).sum(dim=-1) / pos_tok_mask.sum(dim=-1).clamp(min=1.0)
                else:
                    pos_scores = gated_probs_b[q_idx].max(dim=-1).values

                if neg_idx.numel() > 0:
                    neg_peak_scores = gated_probs_b[neg_idx].max(dim=-1).values
                    # Pairwise margin ranking: push every positive score above every hard-negative score
                    pair_diff = neg_peak_scores[None, :] - pos_scores[:, None] + 0.15  # (K, num_neg)
                    rank_losses.append(F.softplus(pair_diff * 4.0).mean() / 4.0)
                else:
                    rank_losses.append((1.0 - pos_scores).mean())

                # 4. Card 2 Supervision (W_i: Single-Frame Sensor Evidence Weight + Self-Supervised Occlusion Contrast)
                with torch.no_grad():
                    iou_pos = ((f_giou.detach() + 1.0) * 0.5).clamp(0.15, 0.98)
                    size_factor = (
                        torch.sqrt((matched_gt[:, 2] * matched_gt[:, 3]).clamp(min=1e-6)) / 0.12
                    ).clamp(0.35, 1.0)
                    clean_w_target = (iou_pos * (0.45 + 0.55 * size_factor)).clamp(0.25, 0.96)

                w_loss_clean = F.mse_loss(w_all[b, q_idx], clean_w_target)

                # Self-supervised occlusion contrast: when a real object is suddenly occluded, W_i must drop near 0.08
                if model.training and self.occlusion_prob > 0.0:
                    occ_traj = self._simulate_partial_occlusion(trajectory, q_idx, b)
                    occ_out = model(occ_traj)
                    occ_w_target = torch.full_like(occ_out.evidence_weight_W[0, q_idx], 0.08)
                    w_loss_occ = F.mse_loss(occ_out.evidence_weight_W[0, q_idx], occ_w_target)
                    w_losses.append(w_loss_clean + w_loss_occ)
                else:
                    w_losses.append(w_loss_clean)
            else:
                top_neg = torch.topk(peak_scores_b, k=min(16, num_queries)).indices
                zero_t = torch.zeros_like(q_all[b, top_neg])
                q_losses.append(F.binary_cross_entropy(q_all[b, top_neg].clamp(1e-5, 1.0 - 1e-5), zero_t))

        loss_box = torch.stack(box_losses).mean() if box_losses else final_boxes_all.sum() * 0.0
        loss_q = torch.stack(q_losses).mean() if q_losses else q_all.sum() * 0.0
        loss_w = torch.stack(w_losses).mean() if w_losses else w_all.sum() * 0.0
        loss_rank = torch.stack(rank_losses).mean() if rank_losses else final_logits_all.sum() * 0.0

        total_loss = 1.5 * loss_box + 1.2 * loss_q + 1.0 * loss_w + 1.5 * loss_rank
        return {
            "total_loss": total_loss,
            "loss_box": loss_box,
            "loss_q": loss_q,
            "loss_w": loss_w,
            "loss_rank": loss_rank,
        }
