"""Scheme 2: Training-Free Geometry-Gated Visual Prototype Adaptation (0 Params, 1x Speed).

Advances TDA (Training-Free Dynamic Adapter, Karmanov et al., CVPR 2024) to frozen
Open-Vocabulary Object Detectors (MM-Grounding-DINO / LLMDet) via ONE single Bayesian
log-odds equation with ZERO trainable parameters and strict 1x single-pass inference:

    logit(p_tilde_{q,c}) = logit(p_{q,c}^{(6)}) + log G_{q,c} + lambda_vis * G_{q,c} * M_{q,c}^{vis}

where ``G_{q,c} in (0, 1]`` is a parameter-free physical geometric gate combining:
  1. Cross-layer fixed-point box & representation convergence across Decoder Layers 4->5->6;
  2. Class-consistent spatial local-peak uniqueness (suppresses same-class DETR duplicate
     boxes while strictly preserving co-occurring different-class overlapping objects).

``G_{q,c}`` simultaneously:
  - Damps unconverged hallucinations & duplicate false positives (``log G_{q,c} <= 0``);
  - Guards the Top-K visual prototype cache against false-positive confirmation bias;
  - Weights the self-calibrated visual prototype rescue (``+lambda_vis * G_{q,c} * M_{q,c}^{vis}``)
    to recover genuine domain-shifted objects whose frozen text scores are under-confident.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from src.utils.geometry import box_cxcywh_to_xyxy, paired_nwd_cxcywh, pairwise_iou_xyxy


AdaptationMode = Literal[
    "paper",
    "vanilla_tda",
    "geo_gate_only",
    "gg_proto_single",
    "gg_proto_stream",
]


@dataclass
class GGTDAConfig:
    """Hyperparameters for 0-parameter Geometry-Gated Visual Prototype Adaptation."""

    sigma_grid: float = 0.016
    conv_hinge_thr: float = 0.78
    alpha_stab: float = 1.35
    max_stab_penalty: float = 0.55

    dup_iou_thr: float = 0.54
    alpha_dup: float = 3.20
    max_dup_penalty: float = 0.65

    anchor_min_prob: float = 0.28
    anchor_min_margin: float = 0.10
    anchor_min_gate: float = 0.86
    cache_top_k: int = 16

    bg_prob_ceil: float = 0.05
    bg_sigma_mult: float = 2.50
    inter_class_margin: float = 0.05
    min_abs_vis_sim: float = 0.25
    candidate_min_prob: float = 0.015
    lambda_vis: float = 1.85
    max_vis_bonus: float = 0.65
    intra_stream_blend: float = 0.65
    top_k_active_queries: int = 200


@dataclass
class GGTDAStepDiagnostics:
    """Per-image diagnostic counters for transparent scientific auditing."""

    anchors_accepted: int = 0
    anchors_blocked_by_geometry: int = 0
    queries_rescued_by_prototype: int = 0
    duplicates_suppressed: int = 0
    active_prototype_classes: int = 0


class GeometryGatedPrototypeAdapter:
    """Training-Free (0-parameter, 1x-speed) Geometry-Gated Visual Prototype Adapter."""

    def __init__(self, num_classes: int, config: GGTDAConfig | None = None) -> None:
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.num_classes = int(num_classes)
        self.config = config or GGTDAConfig()
        self.pos_cache: dict[int, list[tuple[float, torch.Tensor]]] = {
            c: [] for c in range(self.num_classes)
        }

    def reset_cache(self) -> None:
        """Clear online visual prototype memory bank (e.g. before a new dataset/video)."""
        for c in range(self.num_classes):
            self.pos_cache[c].clear()

    def compute_physical_gate(
        self,
        layer_boxes: torch.Tensor,          # (L, Q, 4) normalized cxcywh
        layer_hidden_states: torch.Tensor,  # (L, Q, D) decoder query hidden states
        phrase_probs_l6: torch.Tensor,      # (Q, C) Layer-6 per-class probabilities
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute parameter-free log geometric gate ``log_G`` (Q, C), ``G`` (Q, C), and ``C_conv`` (Q,)."""
        cfg = self.config
        boxes = layer_boxes.float().clamp(1e-4, 1.0 - 1e-4)
        hidden = layer_hidden_states.float()
        probs = phrase_probs_l6.float().clamp(1e-6, 1.0 - 1e-6)
        L, Q, _ = boxes.shape
        C = probs.shape[1]
        device = boxes.device

        # 1. Cross-layer fixed-point convergence C_conv(q) across final refinement steps
        if L >= 3:
            nwd_last = paired_nwd_cxcywh(boxes[-1].unsqueeze(0), boxes[-2].unsqueeze(0), sigma_grid=cfg.sigma_grid)[0]
            nwd_prev = paired_nwd_cxcywh(boxes[-1].unsqueeze(0), boxes[-3].unsqueeze(0), sigma_grid=cfg.sigma_grid)[0]
            nwd_comb = (0.75 * nwd_last + 0.25 * nwd_prev).clamp(1e-6, 1.0)
            h_cos = (0.5 * (1.0 + F.cosine_similarity(hidden[-1], hidden[-2], dim=-1, eps=1e-6))).clamp(1e-6, 1.0)
            c_conv = torch.sqrt(nwd_comb) * torch.sqrt(h_cos)
        elif L == 2:
            nwd_last = paired_nwd_cxcywh(boxes[-1].unsqueeze(0), boxes[-2].unsqueeze(0), sigma_grid=cfg.sigma_grid)[0]
            h_cos = (0.5 * (1.0 + F.cosine_similarity(hidden[-1], hidden[-2], dim=-1, eps=1e-6))).clamp(1e-6, 1.0)
            c_conv = torch.sqrt(nwd_last.clamp(1e-6, 1.0) * h_cos)
        else:
            c_conv = torch.ones((Q,), device=device, dtype=torch.float32)

        stab_pen = (cfg.alpha_stab * F.relu(cfg.conv_hinge_thr - c_conv)).clamp(0.0, cfg.max_stab_penalty)

        # 2. Class-consistent spatial uniqueness (only evaluate top-K active queries for <0.2ms speed)
        dup_pen = torch.zeros((Q, C), device=device, dtype=torch.float32)
        p_peak = probs.max(dim=-1).values
        k_act = min(Q, cfg.top_k_active_queries)
        if k_act >= 2:
            act_idx = torch.topk(p_peak, k=k_act).indices
            b_act = box_cxcywh_to_xyxy(boxes[-1, act_idx])
            iou_kk = pairwise_iou_xyxy(b_act, b_act)
            iou_kk.fill_diagonal_(0.0)

            if float(iou_kk.max().item()) > cfg.dup_iou_thr:
                p_act = probs[act_idx]  # (K, C)
                rank_idx = torch.arange(k_act, device=device)
                # Vectorized across all C classes: (C, K_row, K_col)
                p_t = p_act.t()  # (C, K)
                stronger = (p_t.unsqueeze(1) > p_t.unsqueeze(2)) | (
                    (p_t.unsqueeze(1) == p_t.unsqueeze(2))
                    & (rank_idx.view(1, 1, k_act) < rank_idx.view(1, k_act, 1))
                )
                masked_iou = iou_kk.unsqueeze(0).expand(C, k_act, k_act).masked_fill(~stronger, 0.0)
                dom_iou = masked_iou.max(dim=-1).values.t()  # (K, C)
                act_dup_pen = (cfg.alpha_dup * (F.relu(dom_iou - cfg.dup_iou_thr) ** 2)).clamp(
                    0.0, cfg.max_dup_penalty
                )
                dup_pen[act_idx] = act_dup_pen

        log_G = -(stab_pen.unsqueeze(-1) + dup_pen)
        G = torch.exp(log_G)
        return log_G, G, c_conv

    @staticmethod
    def center_and_normalize_embeddings(
        hidden_l6: torch.Tensor,   # (Q, D)
        p_peak: torch.Tensor,      # (Q,)
        bg_prob_ceil: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Subtract image-specific background query mean to remove LayerNorm anisotropy & scene tint."""
        h6 = hidden_l6.float()
        bg_mask = p_peak < bg_prob_ceil
        if int(bg_mask.sum().item()) >= 8:
            bg_indices = torch.where(bg_mask)[0]
            h_bg_mean = h6[bg_indices].mean(dim=0, keepdim=True)
        else:
            bg_indices = torch.argsort(p_peak)[: max(8, h6.shape[0] // 4)]
            h_bg_mean = h6[bg_indices].mean(dim=0, keepdim=True)
        h_hat = F.normalize(h6 - h_bg_mean, dim=-1, eps=1e-6)
        return h_hat, bg_indices

    @torch.no_grad()
    def adapt_single_image(
        self,
        layer_boxes: torch.Tensor,          # (L, Q, 4) normalized cxcywh
        layer_hidden_states: torch.Tensor,  # (L, Q, D)
        phrase_probs_l6: torch.Tensor,      # (Q, C)
        mode: AdaptationMode = "gg_proto_stream",
    ) -> tuple[torch.Tensor, GGTDAStepDiagnostics]:
        """Run 0-parameter 1x score adaptation under the specified ablation mode."""
        diag = GGTDAStepDiagnostics()
        probs = phrase_probs_l6.float().clamp(1e-6, 1.0 - 1e-6)
        if mode == "paper":
            return probs, diag

        cfg = self.config
        Q, C = probs.shape
        device = probs.device
        logits6 = torch.logit(probs, eps=1e-6)

        log_G, G, _ = self.compute_physical_gate(layer_boxes, layer_hidden_states, probs)
        diag.duplicates_suppressed = int((G < 0.85).any(dim=-1).sum().item())

        if mode == "geo_gate_only":
            return torch.sigmoid(logits6 + log_G), diag

        p_peak = probs.max(dim=-1).values
        h_hat, bg_indices = self.center_and_normalize_embeddings(
            layer_hidden_states[-1], p_peak, bg_prob_ceil=cfg.bg_prob_ceil
        )

        if C >= 2:
            top2 = torch.topk(probs, k=2, dim=-1)
            top1_p, top1_c = top2.values[:, 0], top2.indices[:, 0]
            sem_margin = top1_p - top2.values[:, 1]
        else:
            top1_p = probs[:, 0]
            top1_c = torch.zeros((Q,), dtype=torch.long, device=device)
            sem_margin = top1_p

        sem_cand_idx = torch.where((top1_p >= cfg.anchor_min_prob) & (sem_margin >= cfg.anchor_min_margin))[0]
        img_anchors: dict[int, list[tuple[float, torch.Tensor]]] = {c: [] for c in range(C)}

        use_geo_for_cache = mode != "vanilla_tda"
        update_stream_cache = mode in ("vanilla_tda", "gg_proto_stream")

        for q in sem_cand_idx.tolist():
            c = int(top1_c[q].item())
            g_val = float(G[q, c].item())
            if use_geo_for_cache and g_val < cfg.anchor_min_gate:
                diag.anchors_blocked_by_geometry += 1
                continue

            diag.anchors_accepted += 1
            purity = float(top1_p[q].item()) * (float(sem_margin[q].item()) ** 0.5) * (g_val if use_geo_for_cache else 1.0)
            vec_cpu = h_hat[q].detach().cpu()
            img_anchors[c].append((purity, h_hat[q]))
            if update_stream_cache:
                bucket = self.pos_cache[c]
                bucket.append((purity, vec_cpu))
                bucket.sort(key=lambda x: -x[0])
                if len(bucket) > cfg.cache_top_k:
                    del bucket[cfg.cache_top_k :]

        # Assemble active class visual prototypes in R^256
        protos_dict: dict[int, torch.Tensor] = {}
        for c in range(C):
            p_img = (
                F.normalize(sum(w * v for w, v in img_anchors[c]), dim=-1, eps=1e-6)  # type: ignore[arg-type]
                if img_anchors[c]
                else None
            )
            p_stream = (
                F.normalize(
                    sum(w * v.to(device) for w, v in self.pos_cache[c]),  # type: ignore[arg-type]
                    dim=-1,
                    eps=1e-6,
                )
                if (mode in ("vanilla_tda", "gg_proto_stream") and self.pos_cache[c])
                else None
            )
            if p_img is not None and p_stream is not None:
                alpha_b = cfg.intra_stream_blend
                protos_dict[c] = F.normalize(alpha_b * p_img + (1.0 - alpha_b) * p_stream, dim=-1, eps=1e-6)
            elif p_img is not None:
                protos_dict[c] = p_img
            elif p_stream is not None:
                protos_dict[c] = p_stream

        active_classes = sorted(protos_dict.keys())
        diag.active_prototype_classes = len(active_classes)
        vis_bonus = torch.zeros_like(logits6)

        if active_classes:
            proto_mat = torch.stack([protos_dict[c] for c in active_classes], dim=0)  # (|A|, D)
            sims = h_hat @ proto_mat.t()  # (Q, |A|)

            # Self-calibrated per-prototype null background threshold: mu_bg + 2.5 * sigma_bg
            bg_sims = sims[bg_indices]  # (N_bg, |A|)
            bg_mean = bg_sims.mean(dim=0)
            bg_std = bg_sims.std(dim=0, unbiased=False).clamp(min=0.04)
            null_floor = torch.clamp(bg_mean + cfg.bg_sigma_mult * bg_std, min=cfg.min_abs_vis_sim, max=0.72)

            num_a = len(active_classes)
            for idx_a, c in enumerate(active_classes):
                sc = sims[:, idx_a]
                if num_a > 1:
                    other_cols = [i for i in range(num_a) if i != idx_a]
                    comp_floor = sims[:, other_cols].max(dim=-1).values + cfg.inter_class_margin
                    eff_floor = torch.maximum(null_floor[idx_a].expand_as(sc), comp_floor)
                else:
                    eff_floor = null_floor[idx_a].expand_as(sc)

                margin_vis = F.relu(sc - eff_floor)
                gate_factor = G[:, c] if use_geo_for_cache else torch.ones_like(sc)

                # Candidate plausibility guard: never hijack queries confidently belonging to another class
                plausible = (probs[:, c] >= cfg.candidate_min_prob) & ~(
                    (top1_c != c) & (top1_p > 2.0 * probs[:, c]) & (top1_p > 0.25)
                )
                raw_bonus = (cfg.lambda_vis * gate_factor * margin_vis).clamp(0.0, cfg.max_vis_bonus)
                vis_bonus[:, c] = torch.where(plausible, raw_bonus, torch.zeros_like(sc))

        diag.queries_rescued_by_prototype = int((vis_bonus > 0.05).any(dim=-1).sum().item())

        if mode == "vanilla_tda":
            cal_logits = logits6 + vis_bonus
        else:
            cal_logits = logits6 + log_G + vis_bonus

        return torch.sigmoid(cal_logits), diag
