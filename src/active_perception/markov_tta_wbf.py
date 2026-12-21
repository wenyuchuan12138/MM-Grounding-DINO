"""Route 1: Zero-Training Markov Trajectory-Guided Test-Time Active Perception & Bayesian WBF.

100% Generalist Open-Vocabulary enhancement (0 trained parameters, 0 target-domain fine-tuning):
    1. **6-Layer Markov Epistemic Divergence Field U(x, y)**:
       Extracts deep-layer NWD box instability (Layer 4 -> Layer 6) and semantic entropy H(p^(6))
       directly from the frozen 6-layer decoder trajectory to locate high-uncertainty small/crowded
       regions where high-resolution re-observation has maximal Expected Information Gain (EIG).
    2. **Context-Preserving Macro-ROI Focus + Horizontal Flip TTA**:
       Crops up to K <= 2 large-context Macro-ROIs (~52% x 52% of image area -> 2x effective
       resolution while preserving full scene context) plus a horizontal flip view, executing all
       views in a single batched FP16 forward pass on GPU.
    3. **Coverage-Normalized Cross-View Bayesian Weighted Boxes Fusion (WBF)**:
       Fuses multi-view detections via confidence-weighted coordinate averaging and coverage-normalized
       consensus scoring Q_WBF, suppressing single-view hallucinations while boosting recall and
       localization precision (mAP@50:95 & AP_Small) across arbitrary vocabularies and scenes.
       Also emits per-box physical evidence weight W_i for downstream continuous-time video tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.ops import nms

from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.utils.geometry import binary_entropy, box_cxcywh_to_xyxy, paired_nwd_cxcywh


@dataclass
class ViewDetection:
    """Single-view normalized detection mapped back into full-image [0, 1]^4 coordinates."""

    box_xyxy: np.ndarray   # (4,) normalized [0, 1]
    score: float           # confidence in (0, 1)
    view_id: int           # 0 = global, 1 = hflip, 2+ = macro-ROIs
    view_weight: float     # relative reliability weight of this view
    stability: float       # 6-layer Markov NWD stability in [0.5, 1.0]


@dataclass
class ActiveWBFResult:
    """Unified zero-shot output for both static OVD benchmarks and video tracking."""

    boxes_xyxy_norm: np.ndarray     # (N, 4) fused boxes in [0, 1]
    scores: np.ndarray              # (N,) coverage-normalized Bayesian consensus Q_WBF
    class_ids: np.ndarray           # (N,) int64 class index in 0..C-1
    evidence_weights_W: np.ndarray  # (N,) physical evidence weight W_i in (0, 1) for video voting
    macro_rois: list[tuple[float, float, float, float]]  # normalized [x1, y1, x2, y2] crops executed
    num_views_run: int


def _iou_xyxy_np(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-9)


def select_markov_macro_rois(
    layer_boxes: torch.Tensor,    # (L, Q, 4) normalized cxcywh
    phrase_probs: torch.Tensor,   # (Q, C) layer-6 phrase probabilities
    max_rois: int = 2,
    roi_frac: float = 0.54,
    min_cluster_energy: float = 0.65,
    sigma_grid: float = 0.012,
    extra_grid: np.ndarray | None = None,
) -> list[tuple[float, float, float, float]]:
    """Build 8x6 Markov Epistemic Divergence Field U(x, y) and select up to K Context-Preserving Macro-ROIs.

    When ``extra_grid`` (shape ``(6, 8)``) is supplied (V2 unified spatio-temporal POMDP),
    it is added directly to the spatial uncertainty grid prior to 3x3 smoothing so both
    spatial and temporal uncertainties compete uniformly inside the exact same field.
    When ``extra_grid`` is ``None``, behavior is bit-for-bit identical to V1.
    """
    if max_rois <= 0 or layer_boxes.shape[0] < 2:
        return []

    b_last = layer_boxes[-1].float()  # (Q, 4)
    ref_idx = max(0, layer_boxes.shape[0] - 3)  # Layer 4 (0-indexed: 3)
    b_ref = layer_boxes[ref_idx].float()

    nwd_46 = paired_nwd_cxcywh(b_last, b_ref, sigma_grid=sigma_grid)  # (Q,)
    delta_nwd = (1.0 - nwd_46).clamp(0.0, 1.0)

    peak_p = phrase_probs.float().max(dim=-1).values.clamp(1e-6, 1.0 - 1e-6)  # (Q,)
    ent = binary_entropy(peak_p)
    area = b_last[:, 2].clamp(min=0.0) * b_last[:, 3].clamp(min=0.0)

    # Uncertain non-background small/medium queries carry highest Expected Information Gain under 2x zoom
    eligible = (peak_p >= 0.06) & (peak_p <= 0.45) & (area <= 0.08) & (area >= 1e-5)
    u_score = torch.where(eligible, ent * (0.5 + delta_nwd), torch.zeros_like(ent))

    extra_sum = float(np.asarray(extra_grid, dtype=np.float32).sum()) if extra_grid is not None else 0.0
    if float(u_score.sum().item()) + extra_sum < min_cluster_energy:
        return []

    gx_bins, gy_bins = 8, 6
    grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    cx_np = b_last[:, 0].clamp(0.0, 0.999).cpu().numpy()
    cy_np = b_last[:, 1].clamp(0.0, 0.999).cpu().numpy()
    u_np = u_score.cpu().numpy()

    for q_i in range(len(u_np)):
        if u_np[q_i] <= 0.0:
            continue
        gx = min(gx_bins - 1, max(0, int(cx_np[q_i] * gx_bins)))
        gy = min(gy_bins - 1, max(0, int(cy_np[q_i] * gy_bins)))
        grid[gy, gx] += float(u_np[q_i])

    if extra_grid is not None:
        eg = np.asarray(extra_grid, dtype=np.float32)
        if eg.shape == grid.shape:
            grid = grid + eg

    # 3x3 spatial smoothing to find dense uncertain clusters rather than isolated noise pixels
    padded = np.pad(grid, 1, mode="edge")
    smooth = np.zeros_like(grid)
    for dy in range(3):
        for dx in range(3):
            smooth += padded[dy : dy + gy_bins, dx : dx + gx_bins]

    rois: list[tuple[float, float, float, float]] = []
    half = 0.5 * roi_frac

    for _ in range(max_rois):
        flat_idx = int(np.argmax(smooth))
        peak_val = float(smooth.flat[flat_idx])
        if peak_val < min_cluster_energy:
            break
        py, px = divmod(flat_idx, gx_bins)
        rcx = (px + 0.5) / float(gx_bins)
        rcy = (py + 0.5) / float(gy_bins)

        rx1 = max(0.0, min(1.0 - roi_frac, rcx - half))
        ry1 = max(0.0, min(1.0 - roi_frac, rcy - half))
        rx2 = min(1.0, rx1 + roi_frac)
        ry2 = min(1.0, ry1 + roi_frac)
        cand = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)

        # Suppress peak neighborhood in smoothed grid
        y0, y1 = max(0, py - 2), min(gy_bins, py + 3)
        x0, x1 = max(0, px - 2), min(gx_bins, px + 3)
        smooth[y0:y1, x0:x1] = 0.0

        if all(_iou_xyxy_np(cand, np.array(prev, dtype=np.float32)) < 0.30 for prev in rois):
            rois.append((float(rx1), float(ry1), float(rx2), float(ry2)))

    return rois


def merge_priority_and_spatial_rois(
    priority_rois: Sequence[tuple[float, float, float, float]],
    spatial_rois: Sequence[tuple[float, float, float, float]],
    max_rois: int = 2,
    min_size: float = 0.12,
    iou_thr: float = 0.35,
) -> list[tuple[float, float, float, float]]:
    """Combine track-guided priority ROIs with spatial uncertainty ROIs within a fixed budget."""
    if max_rois <= 0:
        return []
    out: list[tuple[float, float, float, float]] = []

    for rx1, ry1, rx2, ry2 in priority_rois:
        if len(out) >= max_rois:
            break
        cx1 = float(min(max(rx1, 0.0), 1.0))
        cy1 = float(min(max(ry1, 0.0), 1.0))
        cx2 = float(min(max(rx2, 0.0), 1.0))
        cy2 = float(min(max(ry2, 0.0), 1.0))
        if (cx2 - cx1) < min_size or (cy2 - cy1) < min_size:
            continue
        cand = np.array([cx1, cy1, cx2, cy2], dtype=np.float32)
        if all(_iou_xyxy_np(cand, np.array(prev, dtype=np.float32)) < iou_thr for prev in out):
            out.append((cx1, cy1, cx2, cy2))

    for rx1, ry1, rx2, ry2 in spatial_rois:
        if len(out) >= max_rois:
            break
        cand = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
        if all(_iou_xyxy_np(cand, np.array(prev, dtype=np.float32)) < 0.30 for prev in out):
            out.append((float(rx1), float(ry1), float(rx2), float(ry2)))

    return out


def cross_view_bayesian_wbf(
    per_class_view_dets: dict[int, list[ViewDetection]],
    view_regions: list[tuple[float, float, float, float]],
    view_weights: list[float],
    iou_thr: float = 0.55,
    max_roi_box_area: float = 0.12,
    min_final_score: float = 0.005,
    max_per_image: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coverage-Normalized Cross-View Weighted Boxes Fusion (WBF).

    Returns:
        (boxes_xyxy_norm, scores_Q_wbf, class_ids, evidence_weights_W)
    """
    fused_entries: list[tuple[np.ndarray, float, int, float]] = []

    for cid, dets in per_class_view_dets.items():
        if not dets:
            continue
        dets_sorted = sorted(dets, key=lambda d: d.score * d.view_weight, reverse=True)

        # Each cluster holds list[ViewDetection], weighted box sum, total weight*score sum, and view_ids set
        clusters: list[dict[str, object]] = []

        for d in dets_sorted:
            best_c = -1
            best_iou = iou_thr
            for c_idx, cl in enumerate(clusters):
                # Prefer fusing across distinct views rather than merging two detections from the same view
                if d.view_id in cl["view_ids"]:  # type: ignore[operator]
                    continue
                iou_val = _iou_xyxy_np(d.box_xyxy, cl["fused_box"])  # type: ignore[arg-type]
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_c = c_idx

            if best_c >= 0:
                cl = clusters[best_c]
                ws = d.view_weight * d.score
                cl["items"].append(d)  # type: ignore[union-attr]
                cl["view_ids"].add(d.view_id)  # type: ignore[union-attr]
                cl["box_ws_sum"] = cl["box_ws_sum"] + ws * d.box_xyxy  # type: ignore[operator]
                cl["ws_sum"] = float(cl["ws_sum"]) + ws
                cl["fused_box"] = cl["box_ws_sum"] / max(float(cl["ws_sum"]), 1e-9)
            else:
                ws = d.view_weight * d.score
                clusters.append({
                    "items": [d],
                    "view_ids": {d.view_id},
                    "box_ws_sum": ws * d.box_xyxy.copy(),
                    "ws_sum": ws,
                    "fused_box": d.box_xyxy.copy(),
                })

        for cl in clusters:
            fbox: np.ndarray = cl["fused_box"]  # type: ignore[assignment]
            items: list[ViewDetection] = cl["items"]  # type: ignore[assignment]
            b_area = max(0.0, float((fbox[2] - fbox[0]) * (fbox[3] - fbox[1])))

            # Compute exact covering view weight W_cover for this fused box location & scale
            w_cover = 0.0
            for v_id, (vx1, vy1, vx2, vy2) in enumerate(view_regions):
                if v_id <= 1:
                    # Global & Horizontal Flip cover 100% of the image
                    w_cover += view_weights[v_id]
                else:
                    # Macro-ROI covers this box only if box fits cleanly inside ROI and is small/medium
                    margin = 0.015
                    inside_roi = (
                        fbox[0] >= vx1 + (margin if vx1 > 0.005 else 0.0)
                        and fbox[1] >= vy1 + (margin if vy1 > 0.005 else 0.0)
                        and fbox[2] <= vx2 - (margin if vx2 < 0.995 else 0.0)
                        and fbox[3] <= vy2 - (margin if vy2 < 0.995 else 0.0)
                    )
                    if inside_roi and b_area <= max_roi_box_area:
                        w_cover += view_weights[v_id]

            # Ensure denominator is at least the sum of contributing view weights
            w_contrib = sum(it.view_weight for it in items)
            w_cover = max(w_cover, w_contrib, 1e-6)

            # Coverage-normalized Bayesian consensus score Q_WBF
            q_wbf = float(cl["ws_sum"]) / w_cover
            if q_wbf < min_final_score:
                continue

            # Physical video evidence weight W_i = view consensus ratio * mean 6-layer NWD stability
            consensus_ratio = min(1.0, w_contrib / w_cover)
            mean_stab = float(np.mean([it.stability for it in items]))
            w_phys = float(np.clip(consensus_ratio * mean_stab, 0.10, 0.98))

            fused_entries.append((fbox.clip(0.0, 1.0), q_wbf, cid, w_phys))

    fused_entries.sort(key=lambda x: x[1], reverse=True)
    fused_entries = fused_entries[:max_per_image]

    if not fused_entries:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    boxes = np.stack([e[0] for e in fused_entries], axis=0).astype(np.float32)
    scores = np.array([e[1] for e in fused_entries], dtype=np.float32)
    cids = np.array([e[2] for e in fused_entries], dtype=np.int64)
    w_arr = np.array([e[3] for e in fused_entries], dtype=np.float32)
    return boxes, scores, cids, w_arr


class MarkovActiveWBFDetector:
    """Zero-Training Generalist Open-Vocabulary Detector using 6-Layer Markov Active Perception + WBF."""

    def __init__(
        self,
        extractor: LLMDetBackboneExtractor,
        device: str = "cuda",
        enable_hflip: bool = True,
        max_macro_rois: int = 2,
        roi_frac: float = 0.54,
        min_cluster_energy: float = 0.65,
        wbf_iou_thr: float = 0.55,
        per_view_min_score: float = 0.008,
        per_view_nms_iou: float = 0.65,
        global_weight: float = 1.0,
        hflip_weight: float = 0.95,
        roi_weight: float = 0.90,
        max_roi_box_area: float = 0.12,
    ) -> None:
        self.extractor = extractor
        self.device = device
        self.enable_hflip = enable_hflip
        self.max_macro_rois = max_macro_rois
        self.roi_frac = roi_frac
        self.min_cluster_energy = min_cluster_energy
        self.wbf_iou_thr = wbf_iou_thr
        self.per_view_min_score = per_view_min_score
        self.per_view_nms_iou = per_view_nms_iou
        self.global_weight = global_weight
        self.hflip_weight = hflip_weight
        self.roi_weight = roi_weight
        self.max_roi_box_area = max_roi_box_area

    def _extract_view_detections(
        self,
        layer_boxes: torch.Tensor,   # (L, Q, 4) cxcywh
        phrase_probs: torch.Tensor,  # (Q, C)
        view_id: int,
        view_weight: float,
        is_hflip: bool = False,
        roi_region: tuple[float, float, float, float] | None = None,
    ) -> dict[int, list[ViewDetection]]:
        b_last = layer_boxes[-1].float()
        ref_idx = max(0, layer_boxes.shape[0] - 3)
        nwd_46 = paired_nwd_cxcywh(b_last, layer_boxes[ref_idx].float(), sigma_grid=0.012)
        stability = (0.5 + 0.5 * nwd_46).clamp(0.5, 1.0)

        boxes_xyxy = box_cxcywh_to_xyxy(b_last).clamp(0.0, 1.0)
        if is_hflip:
            x1_new = 1.0 - boxes_xyxy[:, 2]
            x2_new = 1.0 - boxes_xyxy[:, 0]
            boxes_xyxy = torch.stack([x1_new, boxes_xyxy[:, 1], x2_new, boxes_xyxy[:, 3]], dim=-1)

        valid_mask = torch.ones((boxes_xyxy.shape[0],), dtype=torch.bool, device=boxes_xyxy.device)
        if roi_region is not None:
            rx1, ry1, rx2, ry2 = roi_region
            rw, rh = rx2 - rx1, ry2 - ry1
            # Reject boxes truncated by an internal crop boundary
            if rx1 > 0.005:
                valid_mask &= boxes_xyxy[:, 0] > 0.025
            if ry1 > 0.005:
                valid_mask &= boxes_xyxy[:, 1] > 0.025
            if rx2 < 0.995:
                valid_mask &= boxes_xyxy[:, 2] < 0.975
            if ry2 < 0.995:
                valid_mask &= boxes_xyxy[:, 3] < 0.975

            boxes_xyxy = torch.stack([
                rx1 + boxes_xyxy[:, 0] * rw,
                ry1 + boxes_xyxy[:, 1] * rh,
                rx1 + boxes_xyxy[:, 2] * rw,
                ry1 + boxes_xyxy[:, 3] * rh,
            ], dim=-1).clamp(0.0, 1.0)

            mapped_area = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
            valid_mask &= mapped_area <= self.max_roi_box_area

        per_cls: dict[int, list[ViewDetection]] = {}
        num_classes = phrase_probs.shape[1]

        for c in range(num_classes):
            sc = phrase_probs[:, c].float()
            keep = torch.where(valid_mask & (sc >= self.per_view_min_score))[0]
            if keep.numel() == 0:
                continue
            bc = boxes_xyxy[keep]
            scc = sc[keep]
            stc = stability[keep]
            if bc.shape[0] > 1:
                nk = nms(bc, scc, self.per_view_nms_iou)
                bc = bc[nk]
                scc = scc[nk]
                stc = stc[nk]

            b_np = bc.cpu().numpy()
            s_np = scc.cpu().numpy()
            st_np = stc.cpu().numpy()
            per_cls[c] = [
                ViewDetection(
                    box_xyxy=b_np[k],
                    score=float(s_np[k]),
                    view_id=view_id,
                    view_weight=view_weight,
                    stability=float(st_np[k]),
                )
                for k in range(len(s_np))
            ]

        return per_cls

    @torch.no_grad()
    def detect(
        self,
        image: Image.Image,
        text_labels: Sequence[str],
        global_traj: DecoderTrajectory | None = None,
        global_input_ids: torch.Tensor | None = None,
        max_per_image: int = 100,
        priority_rois: Sequence[tuple[float, float, float, float]] | None = None,
        temporal_uncertainty_grid: np.ndarray | None = None,
        temporal_lambda: float = 1.5,
    ) -> ActiveWBFResult:
        """Run zero-training Markov Active Perception + Cross-View WBF on one image.

        If ``global_traj`` and ``global_input_ids`` were already computed (e.g. during
        side-by-side baseline evaluation), reuses them directly so Global is never run twice!

        - When ``temporal_uncertainty_grid`` is provided (V2 unified spatio-temporal POMDP),
          adds ``temporal_lambda * temporal_uncertainty_grid`` directly into the 8x6 Markov
          epistemic field ``U_st(x, y, t)``.
        - When ``priority_rois`` is provided (V1 heuristic tracker feedback), those regions
          are prioritized ahead of spatial uncertainty ROIs within ``max_macro_rois``.
        - Static image callers leave both as ``None`` for bit-for-bit identical behavior.
        """
        use_fp16 = self.device.startswith("cuda")
        tokenizer = getattr(self.extractor.processor, "tokenizer", None)

        if global_traj is None or global_input_ids is None:
            g_in = self.extractor.prepare_inputs(image, text_labels, device=self.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                global_traj = self.extractor(
                    pixel_values=g_in["pixel_values"],
                    input_ids=g_in["input_ids"],
                    token_type_ids=g_in.get("token_type_ids"),
                    attention_mask=g_in.get("attention_mask"),
                    pixel_mask=g_in.get("pixel_mask"),
                )
            global_input_ids = g_in["input_ids"]

        g_probs = self.extractor.aggregate_phrase_scores(
            global_traj.layer_logits[0, -1].float(),
            global_input_ids,
            tokenizer=tokenizer,
            text_labels=text_labels,
        )

        # 1. Markov Epistemic Divergence Field selects up to K Context-Preserving Macro-ROIs
        extra_grid = (
            float(temporal_lambda) * np.asarray(temporal_uncertainty_grid, dtype=np.float32)
            if temporal_uncertainty_grid is not None
            else None
        )
        if priority_rois:
            spatial_rois = select_markov_macro_rois(
                layer_boxes=global_traj.layer_boxes[0],
                phrase_probs=g_probs,
                max_rois=self.max_macro_rois,
                roi_frac=self.roi_frac,
                min_cluster_energy=self.min_cluster_energy,
                extra_grid=extra_grid,
            )
            macro_rois = merge_priority_and_spatial_rois(
                priority_rois=priority_rois,
                spatial_rois=spatial_rois,
                max_rois=self.max_macro_rois,
            )
        else:
            macro_rois = select_markov_macro_rois(
                layer_boxes=global_traj.layer_boxes[0],
                phrase_probs=g_probs,
                max_rois=self.max_macro_rois,
                roi_frac=self.roi_frac,
                min_cluster_energy=self.min_cluster_energy,
                extra_grid=extra_grid,
            )

        # 2. Collect auxiliary views (Horizontal Flip + Macro-ROIs) and run in ONE batched GPU forward pass
        w_px, h_px = image.size
        aux_images: list[Image.Image] = []
        aux_meta: list[tuple[int, float, bool, tuple[float, float, float, float] | None]] = []

        view_regions: list[tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 1.0)]
        view_weights: list[float] = [self.global_weight]

        if self.enable_hflip:
            v_id = len(view_regions)
            aux_images.append(ImageOps.mirror(image))
            aux_meta.append((v_id, self.hflip_weight, True, None))
            view_regions.append((0.0, 0.0, 1.0, 1.0))
            view_weights.append(self.hflip_weight)

        for rx1, ry1, rx2, ry2 in macro_rois:
            px1 = max(0, int(round(rx1 * w_px)))
            py1 = max(0, int(round(ry1 * h_px)))
            px2 = min(w_px, int(round(rx2 * w_px)))
            py2 = min(h_px, int(round(ry2 * h_px)))
            if (px2 - px1) < 32 or (py2 - py1) < 32:
                continue
            actual_region = (px1 / float(w_px), py1 / float(h_px), px2 / float(w_px), py2 / float(h_px))
            v_id = len(view_regions)
            aux_images.append(image.crop((px1, py1, px2, py2)))
            aux_meta.append((v_id, self.roi_weight, False, actual_region))
            view_regions.append(actual_region)
            view_weights.append(self.roi_weight)

        merged_per_cls = self._extract_view_detections(
            layer_boxes=global_traj.layer_boxes[0],
            phrase_probs=g_probs,
            view_id=0,
            view_weight=self.global_weight,
        )

        if aux_images:
            labels_batch = [list(text_labels) for _ in aux_images]
            aux_in = self.extractor.prepare_inputs(aux_images, labels_batch, device=self.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                aux_traj = self.extractor(
                    pixel_values=aux_in["pixel_values"],
                    input_ids=aux_in["input_ids"],
                    token_type_ids=aux_in.get("token_type_ids"),
                    attention_mask=aux_in.get("attention_mask"),
                    pixel_mask=aux_in.get("pixel_mask"),
                )
            for b_idx, (v_id, v_w, is_flip, roi_reg) in enumerate(aux_meta):
                a_probs = self.extractor.aggregate_phrase_scores(
                    aux_traj.layer_logits[b_idx, -1].float(),
                    aux_in["input_ids"][b_idx : b_idx + 1],
                    tokenizer=tokenizer,
                    text_labels=text_labels,
                )
                a_dets = self._extract_view_detections(
                    layer_boxes=aux_traj.layer_boxes[b_idx],
                    phrase_probs=a_probs,
                    view_id=v_id,
                    view_weight=v_w,
                    is_hflip=is_flip,
                    roi_region=roi_reg,
                )
                for c, dlist in a_dets.items():
                    merged_per_cls.setdefault(c, []).extend(dlist)

        # 3. Coverage-Normalized Cross-View Bayesian WBF Fusion
        boxes, scores, cids, w_arr = cross_view_bayesian_wbf(
            per_class_view_dets=merged_per_cls,
            view_regions=view_regions,
            view_weights=view_weights,
            iou_thr=self.wbf_iou_thr,
            max_roi_box_area=self.max_roi_box_area,
            min_final_score=0.005,
            max_per_image=max_per_image,
        )

        return ActiveWBFResult(
            boxes_xyxy_norm=boxes,
            scores=scores,
            class_ids=cids,
            evidence_weights_W=w_arr,
            macro_rois=macro_rois,
            num_views_run=1 + len(aux_images),
        )
