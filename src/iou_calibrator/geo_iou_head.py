"""Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibration Head (Strict 1x Speed).

Advances Stable-DINO (Liu et al., ICCV 2023) and Generalized Focal Loss (Li et al., NeurIPS 2020)
to frozen 172M Open-Vocabulary Object Detectors WITHOUT retraining a single backbone parameter.

Core Principle (One Problem, One Scalar Target, One Calibration Equation):
  - Problem: Frozen open-vocabulary DETR classification probabilities ``p_{q,c}^{(6)}`` are
    misaligned with physical 1-to-1 box localization accuracy and duplicate suppression.
  - Continuous Target: ``u_q^* = IoU(b_q^{(6)}, g_{sigma(q)}) in [0, 1]`` for unique 1-to-1
    Hungarian winners, and ``u_q^* = 0`` for all runner-up duplicates and background boxes.
  - Single Calibration Equation:
        s_tilde_{q,c} = p_{q,c}^{(6)} * ((1 - beta) + beta * u_hat_q)

Provides two ultra-compact, parameter-efficient variants:
  1. ``GeoIoUTinyHead`` (2,318 params = 0.0013% of backbone):
     Consumes ONLY 24-D strictly O(256)-invariant geometric refinement & spatial-competition
     observables (mathematically invariant to any orthogonal rotation R in O(256) of hidden states!).
  2. ``GeoIoUResidualHead`` (12,531 params = 0.0073% of backbone):
     Adds magnitude-preserving final-step relative velocity ``dh_rel^{(6)}`` and a zero-initialized
     bounded objectness residual ``0.5 * tanh(...)`` (ablation control showing O(256) basis sensitivity).
  3. ``SRGeoIoUHead`` (2,394 params = 0.0014% of backbone, Ours):
     Enforces BOTH exact ``O(256)`` orthogonal rotation invariance AND self-ratio multiplicative
     confidence scale invariance + delimiter-clean same-concept spatial competition + bounded
     per-channel coordinates (eliminating cross-feature LayerNorm small-object distortion).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.hmm_decoder.neural_hmm import _sanitize_logits
from src.utils.geometry import binary_entropy, box_cxcywh_to_xyxy, paired_nwd_cxcywh, pairwise_iou_xyxy


def _paired_iou_cxcywh(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    xa = box_cxcywh_to_xyxy(boxes_a)
    xb = box_cxcywh_to_xyxy(boxes_b)
    lt = torch.maximum(xa[..., :2], xb[..., :2])
    rb = torch.minimum(xa[..., 2:], xb[..., 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (xa[..., 2] - xa[..., 0]).clamp(min=0.0) * (xa[..., 3] - xa[..., 1]).clamp(min=0.0)
    area_b = (xb[..., 2] - xb[..., 0]).clamp(min=0.0) * (xb[..., 3] - xb[..., 1]).clamp(min=0.0)
    return (inter / (area_a + area_b - inter).clamp(min=1e-6)).clamp(0.0, 1.0)


def extract_geometric_competition_24d(
    traj: DecoderTrajectory,
    sigma_grid: float = 0.012,
    competitor_min_score: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract 24-D strictly O(256)-invariant geometric & spatial-competition features per query.

    Returns:
        x24:     (B, Q, 24) strictly O(256)-invariant physical features
        h6:      (B, Q, D) Layer-6 hidden states
        dh_rel6: (B, Q, D) RMS-normalized final-step hidden velocity (h6 - h5) / RMS(h6)
    """
    if traj.layer_hidden_states is None:
        raise ValueError("DecoderTrajectory requires layer_hidden_states (B, L, Q, D).")

    boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
    hidden = traj.layer_hidden_states.float()
    logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)
    B, L, Q, T = logits.shape
    device = boxes.device

    probs = torch.sigmoid(logits)
    if traj.text_token_mask is not None:
        t_mask = traj.text_token_mask.bool()
        if t_mask.ndim == 1:
            t_mask = t_mask.unsqueeze(0)
        probs = probs.masked_fill(~t_mask[:, None, None, :], 0.0)
    if T >= 2:
        top2 = torch.topk(probs, k=2, dim=-1).values
        p_peak = top2[..., 0]
        sem_margin = (top2[..., 0] - top2[..., 1]).clamp(0.0, 1.0)
    else:
        p_peak = probs.max(dim=-1).values
        sem_margin = p_peak

    # 1. Final-layer confidence, sharpness & box scale/aspect (5-D)
    p6 = p_peak[:, -1]
    ent6 = binary_entropy(p6.clamp(1e-6, 1.0 - 1e-6))
    mar6 = sem_margin[:, -1]
    b6 = boxes[:, -1]
    log_area6 = torch.log((b6[..., 2] * b6[..., 3]).clamp(min=1e-6))
    log_ar6 = torch.log((b6[..., 2] / b6[..., 3].clamp(min=1e-4)).clamp(1e-3, 1e3))

    # 2. Multi-step box fixed-point convergence trajectory (6-D)
    b5 = boxes[:, -2] if L >= 2 else b6
    b4 = boxes[:, -3] if L >= 3 else b5
    b1 = boxes[:, 0]
    nwd56 = paired_nwd_cxcywh(b6, b5, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    nwd46 = paired_nwd_cxcywh(b6, b4, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    nwd16 = paired_nwd_cxcywh(b6, b1, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    iou56 = _paired_iou_cxcywh(b6, b5)
    iou46 = _paired_iou_cxcywh(b6, b4)
    if L >= 2:
        mean_nwd = torch.stack(
            [paired_nwd_cxcywh(boxes[:, l_i], boxes[:, l_i - 1], sigma_grid=sigma_grid).clamp(0.0, 1.0) for l_i in range(1, L)],
            dim=1,
        ).mean(dim=1)
    else:
        mean_nwd = torch.ones_like(p6)

    # 3. Multi-step confidence & token distribution stability (5-D)
    p5 = p_peak[:, -2] if L >= 2 else p6
    p3 = p_peak[:, max(0, L - 4)]
    dp56 = (p6 - p5).clamp(-1.0, 1.0)
    dp36 = (p6 - p3).clamp(-1.0, 1.0)
    p_mean = p_peak.mean(dim=1)
    p_prev_max = p_peak[:, :-1].max(dim=1).values if L >= 2 else p6

    p_pair = probs[:, -2:] if L >= 2 else probs[:, -1:].repeat(1, 2, 1, 1)
    p_pair = p_pair / p_pair.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    lp_pair = torch.log(p_pair.clamp(min=1e-8))
    kl56 = (
        0.5
        * (
            (p_pair[:, 1] * (lp_pair[:, 1] - lp_pair[:, 0])).sum(dim=-1)
            + (p_pair[:, 0] * (lp_pair[:, 0] - lp_pair[:, 1])).sum(dim=-1)
        )
    ).clamp(0.0, 2.0)

    # 4. Strictly O(256)-invariant representation fixed-point stability (4-D)
    h6 = hidden[:, -1]
    h5 = hidden[:, -2] if L >= 2 else h6
    h4 = hidden[:, -3] if L >= 3 else h5
    h1 = hidden[:, 0]
    hcos56 = F.cosine_similarity(h6, h5, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    hcos46 = F.cosine_similarity(h6, h4, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    hcos16 = F.cosine_similarity(h6, h1, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    rms6 = torch.sqrt((h6 * h6).mean(dim=-1, keepdim=True) + 1e-6)
    dh_rel6 = ((h6 - h5) / rms6).clamp(-10.0, 10.0)
    hstab56 = torch.exp(-torch.sqrt((dh_rel6 * dh_rel6).mean(dim=-1) + 1e-8)).clamp(0.0, 1.0)

    # 5. Layer-6 spatial competition & neighbor feature coherence (4-D, K=180 vs Q=900 invariant!)
    b6_xy = box_cxcywh_to_xyxy(b6)
    lt = torch.maximum(b6_xy[:, :, None, :2], b6_xy[:, None, :, :2])
    rb = torch.minimum(b6_xy[:, :, None, 2:], b6_xy[:, None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    area6 = (b6_xy[..., 2] - b6_xy[..., 0]).clamp(min=0.0) * (b6_xy[..., 3] - b6_xy[..., 1]).clamp(min=0.0)
    iou_qq = inter / (area6[:, :, None] + area6[:, None, :] - inter).clamp(min=1e-6)

    eye = torch.eye(Q, dtype=torch.bool, device=device).unsqueeze(0)
    active_col = (p6 >= competitor_min_score).unsqueeze(1)  # (B, 1, Q)
    q_idx = torch.arange(Q, device=device)
    stronger = (
        (p6[:, None, :] > p6[:, :, None])
        | ((p6[:, None, :] == p6[:, :, None]) & (q_idx[None, None, :] < q_idx[None, :, None]))
    ) & (~eye) & active_col

    dom_iou = iou_qq.masked_fill(~stronger, 0.0).max(dim=-1).values
    ov35 = (iou_qq >= 0.35) & (~eye) & active_col
    p_mat = p6[:, None, :].expand(B, Q, Q)
    max_nei_p = p_mat.masked_fill(~ov35, 0.0).max(dim=-1).values
    dom_margin = (p6 - max_nei_p).clamp(-1.0, 1.0)
    crowd = torch.log1p(p_mat.masked_fill(~ov35, 0.0).sum(dim=-1))

    h6_norm = F.normalize(h6, dim=-1, eps=1e-6)
    cos_qq = torch.bmm(h6_norm, h6_norm.transpose(1, 2)).clamp(-1.0, 1.0)
    strong_ov = stronger & (iou_qq >= 0.35)
    cos_stronger = cos_qq.masked_fill(~strong_ov, -1.0).max(dim=-1).values
    cos_stronger = torch.where(strong_ov.any(dim=-1), cos_stronger, torch.zeros_like(cos_stronger))

    x24 = torch.stack(
        [
            p6,
            ent6,
            mar6,
            log_area6,
            log_ar6,
            nwd56,
            nwd46,
            nwd16,
            iou56,
            iou46,
            mean_nwd,
            dp56,
            dp36,
            p_mean,
            p_prev_max,
            kl56,
            hcos56,
            hcos46,
            hcos16,
            hstab56,
            dom_iou,
            dom_margin,
            crowd,
            cos_stronger,
        ],
        dim=-1,
    )
    return x24, h6, dh_rel6


class BaseIoUQualityCalibrator(nn.Module):
    """Base interface for single-scalar 1-to-1 Localization Quality Calibrators."""

    def __init__(self, sigma_grid: float = 0.012) -> None:
        super().__init__()
        self.sigma_grid = float(sigma_grid)
        self.raw_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def get_cal_beta(self) -> torch.Tensor:
        """Bounded calibration strength beta in (0.0, 0.42), initialized at 0.21."""
        return 0.42 * torch.sigmoid(self.raw_beta)

    def predict_iou(self, traj: DecoderTrajectory) -> torch.Tensor:
        """Predict 1-to-1 COCO localization quality u_hat_q in (0, 1) of shape (B, Q)."""
        raise NotImplementedError

    def forward(self, traj: DecoderTrajectory) -> torch.Tensor:
        return self.predict_iou(traj)

    def calibrate_probs(self, phrase_probs: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        """Single calibration equation: s_tilde_{q,c} = p_{q,c} * ((1 - beta) + beta * u_hat_q)."""
        beta = self.get_cal_beta().to(device=phrase_probs.device, dtype=torch.float32)
        mod = (1.0 - beta) + beta * u_hat.float().clamp(0.0, 1.0)
        return (phrase_probs.float() * mod.unsqueeze(-1)).clamp(0.0, 1.0)


class GeoIoUTinyHead(BaseIoUQualityCalibrator):
    """Ultra-Pure 2,318-Parameter O(256)-Invariant Localization Quality Head (0 semantic weights!)."""

    def __init__(self, hidden_dim: int = 36, sigma_grid: float = 0.012, dropout: float = 0.05) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.net = nn.Sequential(
            nn.LayerNorm(24),
            nn.Linear(24, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def predict_iou(self, traj: DecoderTrajectory) -> torch.Tensor:
        x24, _, _ = extract_geometric_competition_24d(traj, sigma_grid=self.sigma_grid)
        return torch.sigmoid(self.net(x24).squeeze(-1))


class GeoIoUResidualHead(BaseIoUQualityCalibrator):
    """12,531-Parameter Localization Quality Head (24-D geometry + dh_rel6 + bounded h6 residual)."""

    def __init__(self, d_model: int = 256, sigma_grid: float = 0.012) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.geo_net = nn.Sequential(
            nn.LayerNorm(24),
            nn.Linear(24, 40),
            nn.GELU(),
            nn.Linear(40, 40),
            nn.GELU(),
        )
        self.dh_proj = nn.Sequential(
            nn.Linear(d_model, 20),
            nn.GELU(),
        )
        self.h_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.35),
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.h_proj[-1].weight)
        nn.init.zeros_(self.h_proj[-1].bias)
        self.out_head = nn.Linear(60, 1)

    def predict_iou(self, traj: DecoderTrajectory) -> torch.Tensor:
        x24, h6, dh_rel6 = extract_geometric_competition_24d(traj, sigma_grid=self.sigma_grid)
        g_logit = self.out_head(torch.cat([self.geo_net(x24), self.dh_proj(dh_rel6)], dim=-1)).squeeze(-1)
        h_res = 0.50 * torch.tanh(self.h_proj(h6).squeeze(-1))
        return torch.sigmoid(g_logit + h_res)


def _clean_semantic_token_mask(traj: DecoderTrajectory, T: int, B: int, device: torch.device) -> torch.Tensor:
    """Build clean semantic token mask (B, T) excluding padding AND BERT structural delimiters [CLS]/'.'/[SEP]."""
    if traj.text_token_mask is not None:
        tm = traj.text_token_mask.bool()
        if tm.ndim == 1:
            tm = tm.unsqueeze(0).expand(B, -1)
    else:
        tm = torch.ones((B, T), dtype=torch.bool, device=device)

    if traj.input_ids is not None:
        ids = traj.input_ids
        if ids.ndim == 1:
            ids = ids.unsqueeze(0).expand(B, -1)
        if ids.shape[-1] < T:
            pad_ids = torch.zeros((ids.shape[0], T - ids.shape[-1]), dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, pad_ids], dim=-1)
        elif ids.shape[-1] > T:
            ids = ids[:, :T]
        not_delim = (ids != 0) & (ids != 101) & (ids != 102) & (ids != 1012)
        cand = tm & not_delim.to(device=device)
        has_any = cand.any(dim=-1, keepdim=True)
        tm = torch.where(has_any, cand, tm)
    return tm


def extract_self_ratio_26d(
    traj: DecoderTrajectory,
    sigma_grid: float = 0.012,
    top_k_competitors: int = 100,
    bg_noise_floor: float = 0.035,
) -> torch.Tensor:
    """Extract 26-D O(256)-Invariant, Self-Ratio Scale-Debiased & Same-Concept Competition Observables.

    Eliminates all four failure modes of naive plug-in OVD quality heads:
      1. Zero 256-D linear projections -> exact O(256) orthogonal basis rotation invariance.
      2. Self-ratio trajectory normalization p^{(l)} / (p^{(6)} + tau_bg) -> eliminates COCO raw
         confidence magnitude shortcut without absent-class image-peak false promotion.
      3. Delimiter-clean ([CLS]/'.'/[SEP] masked) & non-adjacent inter-class sharpness + Bhattacharyya
         same-concept spatial competition -> 'person'/'helmet' never suppresses co-occurring 'head',
         and multi-subword phrases ('dining table') are never penalized as ambiguous.
      4. Dimensionless bounded coordinates [-1, 1] -> replaces cross-feature LayerNorm(F) so small
         object log_area (-6.5) never divides all other physical channels by 3.5x.
    """
    if traj.layer_hidden_states is None:
        raise ValueError("DecoderTrajectory requires layer_hidden_states (B, L, Q, D).")

    boxes = traj.layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
    hidden = traj.layer_hidden_states.float()
    logits = _sanitize_logits(traj.layer_logits, traj.text_token_mask)
    B, L, Q, T = logits.shape
    device = boxes.device

    tm = _clean_semantic_token_mask(traj, T=T, B=B, device=device)
    probs = torch.sigmoid(logits).masked_fill(~tm[:, None, None, :], 0.0)

    p6_all = probs[:, -1]  # (B, Q, T)
    p1, dom_tok6 = p6_all.max(dim=-1)  # (B, Q)

    if T >= 2:
        t_idx = torch.arange(T, device=device).view(1, 1, T)
        # Mask adjacent subword tokens (|t - dom_tok6| <= 1) when enough tokens exist so multi-word
        # phrases ('dining table', 'hard hat') measure inter-CLASS sharpness rather than subword ties!
        non_adj = (t_idx - dom_tok6.unsqueeze(-1)).abs() >= 2
        use_non_adj = (tm.sum(dim=-1) >= 3).view(B, 1, 1) & non_adj
        other_mask = torch.where(use_non_adj.any(dim=-1, keepdim=True), use_non_adj, t_idx != dom_tok6.unsqueeze(-1))
        p2 = p6_all.masked_fill(~other_mask, 0.0).max(dim=-1).values
        sec_ratio6 = (p2 / (p1 + bg_noise_floor)).clamp(0.0, 1.0)
        sharp6 = ((p1 - p2) / (p1 + p2 + bg_noise_floor)).clamp(0.0, 1.0)
    else:
        sec_ratio6 = torch.zeros_like(p1)
        sharp6 = torch.ones_like(p1)

    # 1. Self-ratio cross-layer confidence trajectory on query q's own dominant token t*(q) (8-D)
    p_traj = torch.gather(probs, dim=-1, index=dom_tok6[:, None, :, None].expand(B, L, Q, 1)).squeeze(-1)
    p6 = p_traj[:, -1]
    denom = p6 + bg_noise_floor
    p5 = p_traj[:, -2] if L >= 2 else p6
    p4 = p_traj[:, -3] if L >= 3 else p5
    p3 = p_traj[:, max(0, L - 4)]
    p1_l = p_traj[:, 0]

    r56 = torch.tanh(0.85 * (p5 / denom))
    r46 = torch.tanh(0.85 * (p4 / denom))
    r36 = torch.tanh(0.85 * (p3 / denom))
    r16 = torch.tanh(0.85 * (p1_l / denom))
    r_mean6 = torch.tanh(0.85 * (p_traj.mean(dim=1) / denom))
    r_prevmax6 = torch.tanh(0.85 * ((p_traj[:, :-1].max(dim=1).values if L >= 2 else p6) / denom))

    # 2. Bounded dimensionless box scale, aspect ratio & multi-step fixed-point convergence (9-D)
    b6 = boxes[:, -1]
    area6_norm = torch.tanh((torch.log((b6[..., 2] * b6[..., 3]).clamp(min=1e-6)) + 4.2) / 2.5)
    ar6_norm = torch.tanh(torch.log((b6[..., 2] / b6[..., 3].clamp(min=1e-4)).clamp(1e-3, 1e3)) / 1.5)

    b5 = boxes[:, -2] if L >= 2 else b6
    b4 = boxes[:, -3] if L >= 3 else b5
    b3 = boxes[:, max(0, L - 4)]
    b1 = boxes[:, 0]
    nwd56 = paired_nwd_cxcywh(b6, b5, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    nwd46 = paired_nwd_cxcywh(b6, b4, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    nwd16 = paired_nwd_cxcywh(b6, b1, sigma_grid=sigma_grid).clamp(0.0, 1.0)
    iou56 = _paired_iou_cxcywh(b6, b5)
    iou46 = _paired_iou_cxcywh(b6, b4)
    iou36 = _paired_iou_cxcywh(b6, b3)
    if L >= 2:
        mean_nwd = torch.stack(
            [paired_nwd_cxcywh(boxes[:, li], boxes[:, li - 1], sigma_grid=sigma_grid).clamp(0.0, 1.0) for li in range(1, L)],
            dim=1,
        ).mean(dim=1)
    else:
        mean_nwd = torch.ones_like(p6)

    # 3. Token distribution stability KL (1-D)
    p_pair = probs[:, -2:] if L >= 2 else probs[:, -1:].repeat(1, 2, 1, 1)
    p_pair = p_pair / p_pair.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    lp_pair = torch.log(p_pair.clamp(min=1e-8))
    kl56 = (
        0.5 * ((p_pair[:, 1] * (lp_pair[:, 1] - lp_pair[:, 0])).sum(-1) + (p_pair[:, 0] * (lp_pair[:, 0] - lp_pair[:, 1])).sum(-1))
    ).clamp(0.0, 2.0)

    # 4. Strictly O(256)-invariant Weyl Gram representation fixed-point stability (4-D)
    h6 = hidden[:, -1]
    h5 = hidden[:, -2] if L >= 2 else h6
    h4 = hidden[:, -3] if L >= 3 else h5
    h1 = hidden[:, 0]
    hcos56 = F.cosine_similarity(h6, h5, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    hcos46 = F.cosine_similarity(h6, h4, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    hcos16 = F.cosine_similarity(h6, h1, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
    rms6 = torch.sqrt((h6 * h6).mean(dim=-1, keepdim=True) + 1e-6)
    dh_rel6 = ((h6 - h5) / rms6).clamp(-10.0, 10.0)
    hstab56 = torch.exp(-torch.sqrt((dh_rel6 * dh_rel6).mean(dim=-1) + 1e-8)).clamp(0.0, 1.0)

    # 5. Same-Concept & Self-Ratio Spatial Competition (4-D, K=180 vs Q=900 invariant!)
    b6_xy = box_cxcywh_to_xyxy(b6)
    lt = torch.maximum(b6_xy[:, :, None, :2], b6_xy[:, None, :, :2])
    rb = torch.minimum(b6_xy[:, :, None, 2:], b6_xy[:, None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_xy = (b6_xy[..., 2] - b6_xy[..., 0]).clamp(min=0.0) * (b6_xy[..., 3] - b6_xy[..., 1]).clamp(min=0.0)
    iou_qq = inter / (area_xy[:, :, None] + area_xy[:, None, :] - inter).clamp(min=1e-6)

    k_act = min(int(top_k_competitors), Q)
    top_idx = torch.topk(p1, k=k_act, dim=-1).indices
    active_q = torch.zeros((B, Q), dtype=torch.bool, device=device)
    active_q.scatter_(1, top_idx, True)

    p6_dist = p6_all / p6_all.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    sqrt_p6 = torch.sqrt(p6_dist.clamp(min=0.0))
    same_concept = torch.bmm(sqrt_p6, sqrt_p6.transpose(1, 2)) >= 0.55

    p6_t = p6_all.transpose(1, 2)  # (B, T, Q)
    p_on_qt = torch.gather(p6_t, dim=1, index=dom_tok6.unsqueeze(-1).expand(B, Q, Q))  # (B, Q, Q)

    eye = torch.eye(Q, dtype=torch.bool, device=device).unsqueeze(0)
    same_valid = same_concept & (~eye) & active_q.unsqueeze(1)
    q_idx = torch.arange(Q, device=device)
    p_self = p6.unsqueeze(-1)
    same_stronger = same_valid & (
        (p_on_qt > p_self) | ((p_on_qt == p_self) & (q_idx[None, None, :] < q_idx[None, :, None]))
    )

    dom_iou = iou_qq.masked_fill(~same_stronger, 0.0).max(dim=-1).values
    same_ov35 = same_valid & (iou_qq >= 0.35)
    max_nei_p = p_on_qt.masked_fill(~same_ov35, 0.0).max(dim=-1).values
    dom_ratio_margin = torch.where(
        same_ov35.any(dim=-1),
        (p6 - max_nei_p) / (p6 + max_nei_p + bg_noise_floor),
        torch.ones_like(p6),
    )
    crowd_ratio = torch.tanh(0.40 * torch.log1p(p_on_qt.masked_fill(~same_ov35, 0.0).sum(dim=-1) / denom))

    h6_norm = F.normalize(h6, dim=-1, eps=1e-6)
    cos_qq = torch.bmm(h6_norm, h6_norm.transpose(1, 2)).clamp(-1.0, 1.0)
    strong_ov = same_stronger & (iou_qq >= 0.35)
    cos_stronger = cos_qq.masked_fill(~strong_ov, -1.0).max(dim=-1).values
    cos_stronger = torch.where(strong_ov.any(dim=-1), cos_stronger, torch.zeros_like(cos_stronger))

    return torch.stack(
        [
            r56,
            r46,
            r36,
            r16,
            r_mean6,
            r_prevmax6,
            sharp6,
            sec_ratio6,
            area6_norm,
            ar6_norm,
            nwd56,
            nwd46,
            nwd16,
            iou56,
            iou46,
            iou36,
            mean_nwd,
            kl56,
            hcos56,
            hcos46,
            hcos16,
            hstab56,
            dom_iou,
            dom_ratio_margin,
            crowd_ratio,
            cos_stronger,
        ],
        dim=-1,
    )


class SRGeoIoUHead(BaseIoUQualityCalibrator):
    """Ours: 2,394-Parameter Self-Ratio & O(256)-Invariant 1-to-1 Localization Quality Head.

    Zero 256-D linear projections, zero raw confidence scale shortcut, zero cross-feature LayerNorm
    distortion, and strictly same-concept spatial duplicate competition.
    """

    def __init__(self, hidden_dim: int = 36, sigma_grid: float = 0.012, dropout: float = 0.05) -> None:
        super().__init__(sigma_grid=sigma_grid)
        self.in_scale = nn.Parameter(torch.ones(26, dtype=torch.float32))
        self.in_bias = nn.Parameter(torch.zeros(26, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(26, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def get_cal_beta(self) -> torch.Tensor:
        """Bounded calibration strength beta in (0.0, 0.38), preserving >=0.62 OOD recall floor."""
        return 0.38 * torch.sigmoid(self.raw_beta)

    def predict_iou(self, traj: DecoderTrajectory) -> torch.Tensor:
        x26 = extract_self_ratio_26d(traj, sigma_grid=self.sigma_grid)
        return torch.sigmoid(self.net(x26 * self.in_scale + self.in_bias).squeeze(-1))


def stabilize_converged_boxes_l56(
    traj: DecoderTrajectory,
    u_hat: torch.Tensor,
    sigma_grid: float = 0.012,
    max_blend: float = 0.16,
) -> torch.Tensor:
    """0-parameter conservative Layer-5/6 fixed-point box stabilization for high-quality locked queries.

    Returns normalized cxcywh boxes of shape (B, Q, 4). Only dampens tiny final-layer attention
    jitter when both u_hat > 0.50 and NWD(b5, b6) >= 0.85 & IoU(b5, b6) >= 0.82.
    """
    b6 = traj.layer_boxes[:, -1].float().clamp(1e-4, 1.0 - 1e-4)
    if traj.layer_boxes.shape[1] < 2:
        return b6
    b5 = traj.layer_boxes[:, -2].float().clamp(1e-4, 1.0 - 1e-4)
    nwd56 = paired_nwd_cxcywh(b6, b5, sigma_grid=sigma_grid)
    iou56 = _paired_iou_cxcywh(b6, b5)
    locked = ((nwd56 >= 0.85) & (iou56 >= 0.82)).float()
    w5 = max_blend * ((u_hat.float() - 0.50) / 0.35).clamp(0.0, 1.0) * locked
    return (1.0 - w5.unsqueeze(-1)) * b6 + w5.unsqueeze(-1) * b5


class ContinuousIoUQualityLoss(nn.Module):
    """Continuous 1-to-1 Matched IoU Quality-Focal Loss + IoU-Weighted Pairwise AP Ranking Loss."""

    def __init__(
        self,
        ranking_weight: float = 0.85,
        smooth_l1_weight: float = 0.50,
        winner_min_iou: float = 0.45,
    ) -> None:
        super().__init__()
        self.ranking_weight = float(ranking_weight)
        self.smooth_l1_weight = float(smooth_l1_weight)
        self.winner_min_iou = float(winner_min_iou)

    def forward(
        self,
        model: BaseIoUQualityCalibrator,
        u_hat: torch.Tensor,  # (B, Q)
        traj: DecoderTrajectory,
        gt_boxes_list: list[torch.Tensor],
        gt_token_masks_list: list[torch.Tensor],
        eval_token_mask_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = u_hat.device
        B, Q = u_hat.shape
        last_boxes = traj.layer_boxes[:, -1].float().clamp(1e-4, 1.0 - 1e-4)
        last_probs = torch.sigmoid(_sanitize_logits(traj.layer_logits[:, -1], traj.text_token_mask))
        beta = model.get_cal_beta()

        qfl_losses: list[torch.Tensor] = []
        rank_losses: list[torch.Tensor] = []

        for b in range(B):
            gt_b = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            gt_t = gt_token_masks_list[b].to(device=device, dtype=torch.float32)
            ev_t = eval_token_mask_list[b].to(device=device, dtype=torch.bool)
            if gt_b.numel() == 0:
                continue

            iou6 = pairwise_iou_xyxy(box_cxcywh_to_xyxy(last_boxes[b]), box_cxcywh_to_xyxy(gt_b))
            max_iou = iou6.max(dim=-1).values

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

            u_star = torch.zeros((Q,), dtype=torch.float32, device=device)
            winner_list: list[int] = []
            for r, c in zip(row_ind, col_ind):
                iou_val = float(iou6[r, c].item())
                if iou_val >= self.winner_min_iou:
                    u_star[r] = iou_val
                    winner_list.append(int(r))

            pos_idx = torch.tensor(winner_list, dtype=torch.long, device=device)
            is_pos = torch.zeros((Q,), dtype=torch.bool, device=device)
            if pos_idx.numel() > 0:
                is_pos[pos_idx] = True

            dup_idx = torch.where((~is_pos) & (max_iou >= 0.18))[0]
            bg_idx = torch.where((~is_pos) & (max_iou < 0.18))[0]

            n_pos = max(int(pos_idx.numel()), 4)
            parts: list[torch.Tensor] = []
            hard_negs: list[torch.Tensor] = []
            if pos_idx.numel() > 0:
                parts.append(pos_idx)
            if dup_idx.numel() > 0:
                k_d = min(int(dup_idx.numel()), 2 * n_pos)
                sel_d = dup_idx[torch.topk(peak_p[dup_idx], k=k_d).indices]
                parts.append(sel_d)
                hard_negs.append(sel_d)
            if bg_idx.numel() > 0:
                k_h = min(int(bg_idx.numel()), 3 * n_pos)
                sel_h = bg_idx[torch.topk(peak_p[bg_idx], k=k_h).indices]
                parts.append(sel_h)
                hard_negs.append(sel_h)
                k_r = min(int(bg_idx.numel()), n_pos)
                parts.append(bg_idx[torch.randperm(bg_idx.numel(), device=device)[:k_r]])

            if not parts:
                continue
            sel_idx = torch.unique(torch.cat(parts))
            uh_sel = u_hat[b, sel_idx].clamp(1e-5, 1.0 - 1e-5)
            us_sel = u_star[sel_idx]
            qfl_w = (us_sel - uh_sel).abs().detach() ** 1.5 + torch.where(us_sel > 0.0, 0.35, 0.10)
            l_bce = (qfl_w * F.binary_cross_entropy(uh_sel, us_sel, reduction="none")).mean()
            if pos_idx.numel() > 0:
                l_l1 = self.smooth_l1_weight * F.smooth_l1_loss(u_hat[b, pos_idx], u_star[pos_idx])
            else:
                l_l1 = l_bce * 0.0
            qfl_losses.append(l_bce + l_l1)

            if pos_idx.numel() > 0 and hard_negs:
                hn_idx = torch.unique(torch.cat(hard_negs))
                s_cal = peak_p * ((1.0 - beta) + beta * u_hat[b])
                sp = s_cal[pos_idx]
                sn = s_cal[hn_idx]
                confusing = sn.unsqueeze(0) > (sp.unsqueeze(1) - 0.20)
                if confusing.any():
                    rel_diff = (sn.unsqueeze(0) - sp.unsqueeze(1)) / (sp.detach().unsqueeze(1) + 0.08) + 0.08
                    iou_w = u_star[pos_idx].unsqueeze(1).expand_as(rel_diff)
                    rank_losses.append((iou_w[confusing] * F.softplus(8.0 * rel_diff[confusing])).mean())

        zero = u_hat.sum() * 0.0
        l_q = torch.stack(qfl_losses).mean() if qfl_losses else zero
        l_r = torch.stack(rank_losses).mean() if rank_losses else zero
        total = l_q + self.ranking_weight * l_r
        return {
            "total_loss": total,
            "loss_iou_qfl": l_q,
            "loss_ranking": l_r,
        }
