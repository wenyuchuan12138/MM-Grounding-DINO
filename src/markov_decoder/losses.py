"""PonderNet + Observability Calibration loss for Route 3 (AMC-Decoder)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.markov_decoder.amc_decoder import AMCDecoderOutput
from src.utils.geometry import paired_giou_cxcywh, pairwise_giou_cxcywh


def build_geometric_prior(num_layers: int, lambda_p: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Truncated geometric prior p_G(l) = lambda_p * (1 - lambda_p)^(l-1), normalized over 1..L."""
    steps = torch.arange(num_layers, device=device, dtype=dtype)
    prior = lambda_p * ((1.0 - lambda_p) ** steps)
    prior = prior / prior.sum().clamp(min=1e-8)
    return prior  # (L,)


class AMCDecoderLoss(nn.Module):
    """Joint training loss for MarkovAbsorptionGate and TransientQueryRefiner.

    Combines:
        1. PonderNet expected detection loss across layers weighted by halting_dist h_i^(l).
        2. Geometric prior KL divergence D_KL(h_i || p_G(lambda_p)) to prevent halting collapse.
        3. Observability calibration BCE loss teaching V_i to predict actual IoU detection quality.
        4. Final refined box L1 + GIoU loss on matched queries.
    """

    def __init__(
        self,
        ponder_lambda_prior: float = 0.45,
        ponder_beta: float = 0.05,
        obs_loss_weight: float = 1.0,
        box_loss_weight: float = 2.0,
        iou_match_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.ponder_lambda_prior = ponder_lambda_prior
        self.ponder_beta = ponder_beta
        self.obs_loss_weight = obs_loss_weight
        self.box_loss_weight = box_loss_weight
        self.iou_match_threshold = iou_match_threshold

    @staticmethod
    def _hungarian_match(
        pred_boxes: torch.Tensor,   # (Q, 4)
        pred_scores: torch.Tensor,  # (Q,)
        gt_boxes: torch.Tensor,     # (M, 4)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lightweight Hungarian matching between Q queries and M ground-truth boxes."""
        if gt_boxes.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=pred_boxes.device)
            return empty, empty

        with torch.no_grad():
            cost_l1 = torch.cdist(pred_boxes, gt_boxes, p=1)  # (Q, M)
            cost_giou = -pairwise_giou_cxcywh(pred_boxes, gt_boxes)  # (Q, M)
            cost_cls = -pred_scores[:, None]  # (Q, 1)
            cost = 2.0 * cost_l1 + 1.0 * cost_giou + 1.0 * cost_cls
            row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())

        return (
            torch.as_tensor(row_ind, dtype=torch.long, device=pred_boxes.device),
            torch.as_tensor(col_ind, dtype=torch.long, device=pred_boxes.device),
        )

    def forward(
        self,
        amc_out: AMCDecoderOutput,
        trajectory: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and component dictionary for a batch (strictly in FP32 for AMP safety)."""
        device = amc_out.final_boxes.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._forward_fp32(amc_out, trajectory, gt_boxes_list)

    def _forward_fp32(
        self,
        amc_out: AMCDecoderOutput,
        trajectory: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        bsz, num_layers, num_queries, _ = trajectory.layer_boxes.shape
        device = amc_out.final_boxes.device
        dtype = torch.float32
        layer_boxes_all = trajectory.layer_boxes.float()
        final_boxes_all = amc_out.final_boxes.float()
        final_logits_all = amc_out.final_logits.float()
        halting_all = amc_out.halting_dist.float()
        obs_all = amc_out.observability.float()

        prior = build_geometric_prior(num_layers, self.ponder_lambda_prior, device, dtype)  # (L,)
        # KL(h_i || p_G) averaged over batch and queries
        h = halting_all.clamp(min=1e-6)  # (B, L, Q)
        kl_per_query = (h * (torch.log(h) - torch.log(prior[None, :, None].clamp(min=1e-6)))).sum(dim=1)
        loss_kl = kl_per_query.mean()

        ponder_losses: list[torch.Tensor] = []
        obs_losses: list[torch.Tensor] = []
        refine_losses: list[torch.Tensor] = []

        token_mask = trajectory.text_token_mask  # (B, T)

        for b in range(bsz):
            gt_boxes = gt_boxes_list[b].to(device=device, dtype=dtype)  # (M, 4)
            final_boxes_b = final_boxes_all[b]  # (Q, 4)

            probs_b = final_logits_all[b].sigmoid()  # (Q, T)
            if token_mask is not None:
                probs_b = probs_b * token_mask[b][None, :].to(dtype=dtype)
            pred_scores_b = probs_b.max(dim=-1).values  # (Q,)

            q_idx, gt_idx = self._hungarian_match(final_boxes_b, pred_scores_b, gt_boxes)

            # Build quality targets for observability V_i calibration
            obs_target = torch.zeros((num_queries,), device=device, dtype=dtype)
            if q_idx.numel() > 0:
                matched_gt = gt_boxes[gt_idx]  # (K, 4)
                # 1. PonderNet expected box loss over all L layers for matched queries
                layer_boxes_matched = layer_boxes_all[b, :, q_idx, :]  # (L, K, 4)
                gt_expanded = matched_gt.unsqueeze(0).expand_as(layer_boxes_matched)
                layer_giou = paired_giou_cxcywh(layer_boxes_matched, gt_expanded)  # (L, K)
                layer_l1 = F.l1_loss(layer_boxes_matched, gt_expanded, reduction="none").sum(dim=-1)  # (L, K)
                layer_det_cost = (1.0 - layer_giou) + layer_l1  # (L, K)

                h_matched = halting_all[b, :, q_idx]  # (L, K)
                ponder_losses.append((h_matched * layer_det_cost).sum(dim=0).mean())

                # 2. Final refined box loss
                final_matched = final_boxes_b[q_idx]
                final_giou = paired_giou_cxcywh(final_matched, matched_gt)
                final_l1 = F.l1_loss(final_matched, matched_gt, reduction="none").sum(dim=-1)
                refine_losses.append(((1.0 - final_giou) + final_l1).mean())

                # 3. Observability target = clamped positive IoU quality of final prediction
                quality = ((final_giou.detach() + 1.0) * 0.5).clamp(0.0, 1.0)
                obs_target[q_idx] = quality

                # Balanced BCE: all matched positives + top-K highest-scoring negatives
                neg_mask = torch.ones((num_queries,), dtype=torch.bool, device=device)
                neg_mask[q_idx] = False
                neg_scores = pred_scores_b.masked_fill(~neg_mask, -1.0)
                num_neg = min(int(q_idx.numel()) * 3, int(neg_mask.sum().item()))
                if num_neg > 0:
                    neg_idx = torch.topk(neg_scores, k=num_neg).indices
                    eval_idx = torch.cat([q_idx, neg_idx], dim=0)
                else:
                    eval_idx = q_idx
                obs_losses.append(
                    F.binary_cross_entropy(
                        obs_all[b, eval_idx].clamp(1e-5, 1.0 - 1e-5),
                        obs_target[eval_idx],
                    )
                )
            else:
                # No GT boxes in this image: teach observability to stay low on top-16 false alarms
                top_neg = torch.topk(pred_scores_b, k=min(16, num_queries)).indices
                obs_losses.append(
                    F.binary_cross_entropy(
                        obs_all[b, top_neg].clamp(1e-5, 1.0 - 1e-5),
                        obs_target[top_neg],
                    )
                )

        loss_ponder = torch.stack(ponder_losses).mean() if ponder_losses else final_boxes_all.sum() * 0.0
        loss_refine = torch.stack(refine_losses).mean() if refine_losses else final_boxes_all.sum() * 0.0
        loss_obs = torch.stack(obs_losses).mean() if obs_losses else obs_all.sum() * 0.0

        total_loss = (
            loss_ponder
            + self.box_loss_weight * loss_refine
            + self.obs_loss_weight * loss_obs
            + self.ponder_beta * loss_kl
        )

        return {
            "total_loss": total_loss,
            "loss_ponder": loss_ponder,
            "loss_refine": loss_refine,
            "loss_obs": loss_obs,
            "loss_kl": loss_kl,
        }
