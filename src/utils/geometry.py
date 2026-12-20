"""Box geometry and information-theoretic metrics for Markov-Grounding-DINO."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert normalized or pixel (cx, cy, w, h) boxes to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w.clamp(min=0.0)
    half_h = 0.5 * h.clamp(min=0.0)
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (x1, y1, x2, y2) boxes to (cx, cy, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    w = (x2 - x1).clamp(min=0.0)
    h = (y2 - y1).clamp(min=0.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return torch.stack((cx, cy, w, h), dim=-1)


def paired_giou_cxcywh(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise Generalized IoU between aligned cxcywh tensors of identical shape (..., 4)."""
    b1 = box_cxcywh_to_xyxy(boxes1)
    b2 = box_cxcywh_to_xyxy(boxes2)

    x1_inter = torch.maximum(b1[..., 0], b2[..., 0])
    y1_inter = torch.maximum(b1[..., 1], b2[..., 1])
    x2_inter = torch.minimum(b1[..., 2], b2[..., 2])
    y2_inter = torch.minimum(b1[..., 3], b2[..., 3])

    inter_w = (x2_inter - x1_inter).clamp(min=0.0)
    inter_h = (y2_inter - y1_inter).clamp(min=0.0)
    inter_area = inter_w * inter_h

    area1 = (b1[..., 2] - b1[..., 0]).clamp(min=0.0) * (b1[..., 3] - b1[..., 1]).clamp(min=0.0)
    area2 = (b2[..., 2] - b2[..., 0]).clamp(min=0.0) * (b2[..., 3] - b2[..., 1]).clamp(min=0.0)
    union_area = (area1 + area2 - inter_area).clamp(min=eps)
    iou = inter_area / union_area

    x1_enc = torch.minimum(b1[..., 0], b2[..., 0])
    y1_enc = torch.minimum(b1[..., 1], b2[..., 1])
    x2_enc = torch.maximum(b1[..., 2], b2[..., 2])
    y2_enc = torch.maximum(b1[..., 3], b2[..., 3])

    enc_area = ((x2_enc - x1_enc).clamp(min=0.0) * (y2_enc - y1_enc).clamp(min=0.0)).clamp(min=eps)
    giou = iou - (enc_area - union_area) / enc_area
    return giou.clamp(min=-1.0, max=1.0)


def pairwise_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise IoU matrix of shape (N, M) for xyxy boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    union = (area1[:, None] + area2[None, :] - inter).clamp(min=eps)
    return inter / union


def pairwise_giou_cxcywh(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise GIoU matrix of shape (N, M) for cxcywh boxes."""
    b1 = box_cxcywh_to_xyxy(boxes1)
    b2 = box_cxcywh_to_xyxy(boxes2)

    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0)
    union = (area1[:, None] + area2[None, :] - inter).clamp(min=eps)
    iou = inter / union

    enc_lt = torch.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = torch.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0.0)
    enc_area = (enc_wh[..., 0] * enc_wh[..., 1]).clamp(min=eps)
    return (iou - (enc_area - union) / enc_area).clamp(min=-1.0, max=1.0)


def paired_nwd_cxcywh(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    sigma_grid: float = 0.012,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Elementwise Resolution-Floor-Regularized Normalized Wasserstein Distance in (0, 1].

    Eliminates IoU's unfair sensitivity to sub-grid (1-2 px) jitter on small/distant objects
    while still strongly penalizing large chaotic displacements of false-positive queries.
    """
    dcx = boxes1[..., 0] - boxes2[..., 0]
    dcy = boxes1[..., 1] - boxes2[..., 1]
    dw = boxes1[..., 2].clamp(min=0.0) - boxes2[..., 2].clamp(min=0.0)
    dh = boxes1[..., 3].clamp(min=0.0) - boxes2[..., 3].clamp(min=0.0)

    w2_sq = dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh)
    scale_sq = 0.5 * (
        boxes1[..., 2].clamp(min=0.0) ** 2
        + boxes1[..., 3].clamp(min=0.0) ** 2
        + boxes2[..., 2].clamp(min=0.0) ** 2
        + boxes2[..., 3].clamp(min=0.0) ** 2
    ) + (sigma_grid * sigma_grid)
    dist = torch.sqrt(w2_sq + 1e-12) / torch.sqrt(scale_sq + eps)
    return torch.exp(-dist).clamp(min=1e-6, max=1.0)


def pairwise_nwd_cxcywh(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    sigma_grid: float = 0.012,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Pairwise Normalized Wasserstein Distance matrix of shape (..., N, M) for cxcywh boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((*boxes1.shape[:-2], boxes1.shape[-2], boxes2.shape[-2]))

    b1 = boxes1.unsqueeze(-2)  # (..., N, 1, 4)
    b2 = boxes2.unsqueeze(-3)  # (..., 1, M, 4)
    return paired_nwd_cxcywh(b1, b2, sigma_grid=sigma_grid, eps=eps)


def binary_kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean Bernoulli KL divergence D_KL(p || q) across the last dimension (text tokens / classes).

    Grounding DINO / LLMDet uses elementwise sigmoid probabilities over text tokens rather than
    a single softmax, so Bernoulli KL captures token-level semantic shift cleanly.
    """
    p_c = p.clamp(eps, 1.0 - eps)
    q_c = q.clamp(eps, 1.0 - eps)
    kl = p_c * torch.log(p_c / q_c) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - q_c))
    return kl.mean(dim=-1)


def binary_entropy(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Binary entropy H(p) = -p log p - (1-p) log(1-p)."""
    p_c = p.clamp(eps, 1.0 - eps)
    return -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))


def categorical_kl_from_logits(logits_cur: torch.Tensor, logits_prev: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute semantic shift D_KL(p_cur || p_prev) over valid text tokens.

    Args:
        logits_cur: (..., T) current layer logits.
        logits_prev: (..., T) previous layer logits.
        mask: optional boolean mask (..., T) where True indicates valid text tokens.
    """
    if mask is not None:
        neg_inf = torch.finfo(logits_cur.dtype).min
        logits_cur = logits_cur.masked_fill(~mask, neg_inf)
        logits_prev = logits_prev.masked_fill(~mask, neg_inf)
    log_p = F.log_softmax(logits_cur, dim=-1)
    log_q = F.log_softmax(logits_prev, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    return kl.clamp(min=0.0)
