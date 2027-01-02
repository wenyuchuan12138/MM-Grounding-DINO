"""Zero-HFlip Ambiguity-Driven Selective Crop-Zoom & Scale-Aware Cross-View Fusion ('Where to Look').

Uses the SAME ``DepthSharedTriStateHead``'s ambiguous/competing posterior ``P(s1)`` to decide:
  1. **WHETHER to zoom at all**: Easy images whose peak spatial ``s1`` cluster energy is below
     ``min_cluster_energy`` exit immediately at **strict 1.00x speed** (bit-identical to 1x output!).
  2. **WHERE & AT WHAT SCALE to zoom**: Centers adaptive-scale context-preserving Macro-ROIs on
     the continuous ``s1``-weighted centroid of unresolved small/medium object clusters (ZERO blind HFlip!).
  3. **HOW to fuse**: Scale-Aware Coverage-Normalized WBF accounts for optical global observability
     of tiny objects (so newly resolved small objects in 2x crops are not over-penalized by blurry
     1x global silence, while medium/large crop hallucinations are actively suppressed by global evidence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torchvision.ops import nms

from src.active_perception.markov_tta_wbf import ViewDetection, _iou_xyxy_np
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.tristate_calibrator.tristate_head import DepthSharedTriStateHead, TriStateOutput
from src.utils.geometry import box_cxcywh_to_xyxy


@dataclass
class SelectiveZoomResult:
    """Detection output of 0-HFlip Ambiguity-Driven Selective Zoom."""

    boxes_xyxy_norm: np.ndarray                         # (N, 4) in [0, 1]
    scores: np.ndarray                                  # (N,) calibrated scores
    class_ids: np.ndarray                               # (N,) int64
    zoom_rois: list[tuple[float, float, float, float]]  # triggered (rx1, ry1, rx2, ry2)
    num_views_run: int                                  # 1 (strict 1x exit) .. 1 + max_rois


def select_s1_zoom_rois(
    layer_boxes: torch.Tensor,       # (L, Q, 4) normalized cxcywh
    state_posteriors: torch.Tensor,  # (L, Q, 3) [P(s0), P(s1), P(s2)]
    phrase_probs: torch.Tensor | None = None,  # (Q, C) optional semantic activity filter
    max_rois: int = 2,
    min_cluster_energy: float = 0.45,
    min_roi_frac: float = 0.38,
    max_roi_frac: float = 0.56,
    default_roi_frac: float = 0.50,
    max_candidate_area: float = 0.050,
    solved_s2_thr: float = 0.36,
) -> list[tuple[float, float, float, float]]:
    """Select up to K continuous-centroid adaptive-scale ROIs from UNEXPLAINED P(s1) ambiguity.

    Crucially, any s1 duplicate/sub-part query that is already covered or contained inside a
    confident locked P(s2) global object of the *same class* has its zoom urgency zeroed out:
      - Easy images with already-solved large objects (e.g. PascalVOC dogs/cars) fast-exit at 1.00x;
      - Nested different-class small objects (e.g. HardHat 'helmet'/'head' inside 'person', or
        COCO 'tie'/'handbag' inside 'person') preserve 100% of their zoom urgency!
    """
    if max_rois <= 0 or state_posteriors.shape[0] == 0:
        return []

    b_last = layer_boxes[-1].detach().float()
    s1 = state_posteriors[-1, :, 1].detach().float()
    s2 = state_posteriors[-1, :, 2].detach().float()
    area = (b_last[:, 2].clamp(min=0.0) * b_last[:, 3].clamp(min=0.0)).clamp(min=1e-8)

    eligible = (area >= 1e-5) & (area <= max_candidate_area) & (s1 >= 0.18) & (s1 > s2)
    b_xy = box_cxcywh_to_xyxy(b_last).clamp(0.0, 1.0)

    if phrase_probs is not None and phrase_probs.numel() > 0:
        p_det = phrase_probs.detach().float()
        peak_p, dom_cls = p_det.max(dim=-1)
        eligible &= peak_p >= 0.04
        solved_anchor = (s2 >= solved_s2_thr) & (peak_p >= 0.28) & (area >= 0.008)
    else:
        dom_cls = None
        solved_anchor = (s2 >= solved_s2_thr) & (area >= 0.008)

    if bool(eligible.any().item()) and bool(solved_anchor.any().item()):
        anch_xy = b_xy[solved_anchor]  # (A, 4)
        lt = torch.maximum(b_xy[:, None, :2], anch_xy[None, :, :2])
        rb = torch.minimum(b_xy[:, None, 2:], anch_xy[None, :, 2:])
        wh = (rb - lt).clamp(min=0.0)
        inter = wh[:, :, 0] * wh[:, :, 1]  # (Q, A)
        anch_area = ((anch_xy[:, 2] - anch_xy[:, 0]).clamp(min=0.0) * (anch_xy[:, 3] - anch_xy[:, 1]).clamp(min=0.0)).clamp(min=1e-8)
        iou_qa = inter / (area[:, None] + anch_area[None, :] - inter).clamp(min=1e-6)
        # Containment IoA: catches small sub-part duplicate shadows (e.g. dog ear) inside a solved large dog!
        ioa_in_anchor = inter / area[:, None]
        geom_covered = (iou_qa >= 0.30) | ((ioa_in_anchor >= 0.55) & (anch_area[None, :] >= area[:, None]))
        if dom_cls is not None:
            same_cls = dom_cls[:, None] == dom_cls[solved_anchor][None, :]
            explained_by_s2 = (geom_covered & same_cls).any(dim=-1)
        else:
            explained_by_s2 = (iou_qa >= 0.45).any(dim=-1)
        eligible &= ~explained_by_s2

    # Small unresolved clusters carry higher expected resolution gain under 2x zoom
    small_boost = 1.0 + 0.25 * (1.0 - torch.sqrt(area / max(max_candidate_area, 1e-4)).clamp(0.0, 1.0))
    u_score = torch.where(eligible, s1 * small_boost, torch.zeros_like(s1))
    if float(u_score.sum().item()) < min_cluster_energy:
        return []

    gx_bins, gy_bins = 8, 6
    grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    wx_grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    wy_grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    scale_grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)

    cx_np = b_last[:, 0].clamp(0.0, 0.999).cpu().numpy()
    cy_np = b_last[:, 1].clamp(0.0, 0.999).cpu().numpy()
    u_np = u_score.cpu().numpy()
    s_np = torch.sqrt(area.clamp(min=1e-6)).cpu().numpy()

    for q_i in range(len(u_np)):
        wv = float(u_np[q_i])
        if wv <= 0.0:
            continue
        gx = min(gx_bins - 1, max(0, int(cx_np[q_i] * gx_bins)))
        gy = min(gy_bins - 1, max(0, int(cy_np[q_i] * gy_bins)))
        grid[gy, gx] += wv
        wx_grid[gy, gx] += wv * float(cx_np[q_i])
        wy_grid[gy, gx] += wv * float(cy_np[q_i])
        scale_grid[gy, gx] += wv * float(s_np[q_i])

    padded = np.pad(grid, 1, mode="edge")
    smooth = np.zeros_like(grid)
    for dy in range(3):
        for dx in range(3):
            smooth += padded[dy : dy + gy_bins, dx : dx + gx_bins]

    rois: list[tuple[float, float, float, float]] = []
    for _ in range(max_rois):
        flat_idx = int(np.argmax(smooth))
        peak_val = float(smooth.flat[flat_idx])
        if peak_val < min_cluster_energy:
            break
        py, px = divmod(flat_idx, gx_bins)
        y0, y1 = max(0, py - 1), min(gy_bins, py + 2)
        x0, x1 = max(0, px - 1), min(gx_bins, px + 2)

        loc_w = float(grid[y0:y1, x0:x1].sum())
        if loc_w > 1e-5:
            # Continuous s1-weighted centroid avoids coarse grid snapping & boundary clipping!
            rcx = float(wx_grid[y0:y1, x0:x1].sum()) / loc_w
            rcy = float(wy_grid[y0:y1, x0:x1].sum()) / loc_w
            mean_s = float(scale_grid[y0:y1, x0:x1].sum()) / loc_w
            frac_t = (mean_s - 0.035) / 0.065
            local_frac = float(np.clip(min_roi_frac + frac_t * (max_roi_frac - min_roi_frac), min_roi_frac, max_roi_frac))
        else:
            rcx = (px + 0.5) / float(gx_bins)
            rcy = (py + 0.5) / float(gy_bins)
            local_frac = float(default_roi_frac)

        half = 0.5 * local_frac
        rx1 = max(0.0, min(1.0 - local_frac, rcx - half))
        ry1 = max(0.0, min(1.0 - local_frac, rcy - half))
        rx2 = min(1.0, rx1 + local_frac)
        ry2 = min(1.0, ry1 + local_frac)
        cand = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)

        sy0, sy1 = max(0, py - 2), min(gy_bins, py + 3)
        sx0, sx1 = max(0, px - 2), min(gx_bins, px + 3)
        smooth[sy0:sy1, sx0:sx1] = 0.0

        if all(_iou_xyxy_np(cand, np.array(prev, dtype=np.float32)) < 0.30 for prev in rois):
            rois.append((float(rx1), float(ry1), float(rx2), float(ry2)))

    return rois


def scale_aware_cross_view_wbf(
    per_class_view_dets: dict[int, list[ViewDetection]],
    view_regions: list[tuple[float, float, float, float]],
    view_weights: list[float],
    iou_thr: float = 0.55,
    post_nms_iou: float = 0.65,
    max_roi_box_area: float = 0.12,
    small_ref_area: float = 0.005,
    min_final_score: float = 0.005,
    max_per_image: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-Aware Coverage-Normalized Cross-View Fusion (correctly handles 0-HFlip ROI views!).

    Fixes the full-image check (``is_full = (vx2 - vx1 >= 0.999) and (vy2 - vy1 >= 0.999)`` rather
    than ``v_id <= 1``) and scales global negative-evidence coverage weight by optical small-object
    observability so newly resolved tiny objects in 2x zoom crops are not crushed by blurry 1x silence.
    """
    fused_entries: list[tuple[int, float, np.ndarray]] = []
    is_full_view = [((vx2 - vx1) >= 0.999 and (vy2 - vy1) >= 0.999) for (vx1, vy1, vx2, vy2) in view_regions]

    for cid, dets in per_class_view_dets.items():
        if not dets:
            continue
        dets_sorted = sorted(dets, key=lambda d: d.score * d.view_weight, reverse=True)
        clusters: list[dict[str, object]] = []

        for d in dets_sorted:
            best_c = -1
            best_iou = iou_thr
            for c_idx, cl in enumerate(clusters):
                if d.view_id in cl["view_ids"]:  # type: ignore[operator]
                    continue
                iou_val = _iou_xyxy_np(d.box_xyxy, cl["fused_box"])  # type: ignore[arg-type]
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_c = c_idx

            ws = d.view_weight * d.score
            # High-resolution zoomed crop views (non-full) get 1.25x coordinate precision weight
            coord_w = ws * (1.0 if is_full_view[d.view_id] else 1.25) * d.stability
            if best_c >= 0:
                cl = clusters[best_c]
                cl["items"].append(d)  # type: ignore[union-attr]
                cl["view_ids"].add(d.view_id)  # type: ignore[union-attr]
                cl["ws_sum"] = float(cl["ws_sum"]) + ws
                cl["coord_ws_sum"] = float(cl["coord_ws_sum"]) + coord_w
                cl["box_sum"] = cl["box_sum"] + coord_w * d.box_xyxy  # type: ignore[operator]
                cl["fused_box"] = cl["box_sum"] / max(float(cl["coord_ws_sum"]), 1e-9)
            else:
                clusters.append({
                    "items": [d],
                    "view_ids": {d.view_id},
                    "ws_sum": ws,
                    "coord_ws_sum": coord_w,
                    "box_sum": coord_w * d.box_xyxy.copy(),
                    "fused_box": d.box_xyxy.copy(),
                })

        cls_boxes: list[np.ndarray] = []
        cls_scores: list[float] = []
        for cl in clusters:
            fbox: np.ndarray = cl["fused_box"]  # type: ignore[assignment]
            items: list[ViewDetection] = cl["items"]  # type: ignore[assignment]
            view_ids_set: set[int] = cl["view_ids"]  # type: ignore[assignment]
            b_area = max(0.0, float((fbox[2] - fbox[0]) * (fbox[3] - fbox[1])))
            max_stab = max(float(it.stability) for it in items)
            # Protect already-locked global detections (stability >= 0.72 -> P(s2) >= 0.44) from context-starved crop misses
            has_locked_global = any(is_full_view[it.view_id] for it in items) and (max_stab >= 0.72)
            miss_crop_factor = 1.0 - 0.65 * min(1.0, max(0.0, (max_stab - 0.72) / 0.23)) if has_locked_global else 1.0

            w_cover = 0.0
            for v_id, (vx1, vy1, vx2, vy2) in enumerate(view_regions):
                if is_full_view[v_id]:
                    if v_id in view_ids_set:
                        w_cover += view_weights[v_id]
                    else:
                        # Global view missed it: scale global negative evidence by optical observability of area b_area
                        obs_g = min(1.0, 0.35 + 0.65 * float(np.sqrt(b_area / max(small_ref_area, 1e-6))))
                        w_cover += view_weights[v_id] * obs_g
                else:
                    roi_area = max(1e-6, float((vx2 - vx1) * (vy2 - vy1)))
                    eff_max_area = min(max_roi_box_area, 0.32 * roi_area)
                    margin = 0.015
                    inside_roi = (
                        fbox[0] >= vx1 + (margin if vx1 > 0.005 else 0.0)
                        and fbox[1] >= vy1 + (margin if vy1 > 0.005 else 0.0)
                        and fbox[2] <= vx2 - (margin if vx2 < 0.995 else 0.0)
                        and fbox[3] <= vy2 - (margin if vy2 < 0.995 else 0.0)
                    )
                    if v_id in view_ids_set:
                        w_cover += view_weights[v_id]
                    elif inside_roi and b_area <= eff_max_area:
                        w_cover += view_weights[v_id] * miss_crop_factor

            w_contrib = sum(it.view_weight for it in items)
            w_cover = max(w_cover, w_contrib, 1e-6)
            q_wbf = float(cl["ws_sum"]) / w_cover
            if q_wbf >= min_final_score:
                cls_boxes.append(fbox.clip(0.0, 1.0))
                cls_scores.append(q_wbf)

        if cls_boxes:
            bt = torch.tensor(np.stack(cls_boxes, axis=0), dtype=torch.float32)
            st = torch.tensor(cls_scores, dtype=torch.float32)
            keep = nms(bt, st, post_nms_iou) if bt.shape[0] > 1 else torch.arange(bt.shape[0])
            for k_idx in keep.tolist():
                fused_entries.append((cid, float(st[k_idx].item()), bt[k_idx].numpy()))

    fused_entries.sort(key=lambda x: x[1], reverse=True)
    fused_entries = fused_entries[:max_per_image]
    if not fused_entries:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    return (
        np.stack([e[2] for e in fused_entries], axis=0).astype(np.float32),
        np.array([e[1] for e in fused_entries], dtype=np.float32),
        np.array([e[0] for e in fused_entries], dtype=np.int64),
    )


class SelectiveZoomDetector:
    """Zero-HFlip Ambiguity-Driven Selective Crop-Zoom Detector powered by a single Tri-State Head."""

    def __init__(
        self,
        extractor: LLMDetBackboneExtractor,
        tristate_head: DepthSharedTriStateHead,
        device: str = "cuda",
        max_rois: int = 2,
        min_cluster_energy: float = 0.55,
        wbf_iou_thr: float = 0.55,
        per_view_min_score: float = 0.005,
        per_view_nms_iou: float = 0.65,
        global_weight: float = 1.0,
        roi_weight: float = 0.92,
        max_roi_box_area: float = 0.12,
    ) -> None:
        self.extractor = extractor
        self.tristate_head = tristate_head
        self.device = device
        self.max_rois = int(max_rois)
        self.min_cluster_energy = float(min_cluster_energy)
        self.wbf_iou_thr = float(wbf_iou_thr)
        self.per_view_min_score = float(per_view_min_score)
        self.per_view_nms_iou = float(per_view_nms_iou)
        self.global_weight = float(global_weight)
        self.roi_weight = float(roi_weight)
        self.max_roi_box_area = float(max_roi_box_area)

    def _extract_view_detections(
        self,
        boxes_cxcywh: torch.Tensor,
        phrase_probs: torch.Tensor,
        last_posteriors: torch.Tensor,
        view_id: int,
        view_weight: float,
        roi_region: tuple[float, float, float, float] | None = None,
    ) -> dict[int, list[ViewDetection]]:
        cal_probs = self.tristate_head.calibrate_with_posteriors(phrase_probs, last_posteriors)
        s2_belief = last_posteriors[:, 2].float()
        stability = (0.5 + 0.5 * s2_belief).clamp(0.5, 1.0)
        boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh.float()).clamp(0.0, 1.0)

        valid_mask = torch.ones((boxes_xyxy.shape[0],), dtype=torch.bool, device=boxes_xyxy.device)
        if roi_region is not None:
            rx1, ry1, rx2, ry2 = roi_region
            rw, rh = rx2 - rx1, ry2 - ry1
            if rx1 > 0.005:
                valid_mask &= boxes_xyxy[:, 0] > 0.025
            if ry1 > 0.005:
                valid_mask &= boxes_xyxy[:, 1] > 0.025
            if rx2 < 0.995:
                valid_mask &= boxes_xyxy[:, 2] < 0.975
            if ry2 < 0.995:
                valid_mask &= boxes_xyxy[:, 3] < 0.975
            boxes_xyxy = torch.stack(
                [
                    rx1 + boxes_xyxy[:, 0] * rw,
                    ry1 + boxes_xyxy[:, 1] * rh,
                    rx1 + boxes_xyxy[:, 2] * rw,
                    ry1 + boxes_xyxy[:, 3] * rh,
                ],
                dim=-1,
            ).clamp(0.0, 1.0)
            mapped_area = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
            eff_max_area = min(self.max_roi_box_area, 0.32 * max(1e-6, rw * rh))
            valid_mask &= mapped_area <= eff_max_area

        per_cls: dict[int, list[ViewDetection]] = {}
        for c in range(cal_probs.shape[1]):
            sc = cal_probs[:, c].float()
            keep = torch.where(valid_mask & (sc >= self.per_view_min_score))[0]
            if keep.numel() == 0:
                continue
            bc, scc, stc = boxes_xyxy[keep], sc[keep], stability[keep]
            if bc.shape[0] > 1:
                nk = nms(bc, scc, self.per_view_nms_iou)
                bc, scc, stc = bc[nk], scc[nk], stc[nk]
            b_np, s_np, st_np = bc.detach().cpu().numpy(), scc.detach().cpu().numpy(), stc.detach().cpu().numpy()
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
        global_tristate: TriStateOutput | None = None,
        global_raw_probs: torch.Tensor | None = None,
        max_per_image: int = 100,
        precomputed_crop_cache: dict[tuple[int, int, int, int], tuple[DecoderTrajectory, torch.Tensor]] | None = None,
    ) -> SelectiveZoomResult:
        use_fp16 = self.device.startswith("cuda")
        tokenizer = getattr(self.extractor.processor, "tokenizer", None)
        self.tristate_head.eval()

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

        if global_tristate is None:
            global_tristate = self.tristate_head(global_traj)

        g_post = global_tristate.state_posteriors[0]
        g_boxes = global_tristate.stabilized_boxes[0]
        if global_raw_probs is None:
            global_raw_probs = self.extractor.aggregate_phrase_scores(
                global_traj.layer_logits[0, -1].float(), global_input_ids, tokenizer=tokenizer, text_labels=text_labels
            )

        rois = select_s1_zoom_rois(
            layer_boxes=global_traj.layer_boxes[0],
            state_posteriors=g_post,
            phrase_probs=global_raw_probs,
            max_rois=self.max_rois,
            min_cluster_energy=self.min_cluster_energy,
        )

        merged_per_cls = self._extract_view_detections(
            boxes_cxcywh=g_boxes,
            phrase_probs=global_raw_probs,
            last_posteriors=g_post[-1],
            view_id=0,
            view_weight=self.global_weight,
        )

        w_px, h_px = image.size
        crop_imgs: list[Image.Image] = []
        crop_keys: list[tuple[int, int, int, int]] = []
        crop_meta: list[tuple[int, float, tuple[float, float, float, float]]] = []
        view_regions: list[tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 1.0)]
        view_weights: list[float] = [self.global_weight]

        for rx1, ry1, rx2, ry2 in rois:
            px1, py1 = max(0, int(round(rx1 * w_px))), max(0, int(round(ry1 * h_px)))
            px2, py2 = min(w_px, int(round(rx2 * w_px))), min(h_px, int(round(ry2 * h_px)))
            if (px2 - px1) < 32 or (py2 - py1) < 32:
                continue
            reg = (px1 / float(w_px), py1 / float(h_px), px2 / float(w_px), py2 / float(h_px))
            r_w = 0.96 if (rx2 - rx1) <= 0.46 else self.roi_weight
            crop_imgs.append(image.crop((px1, py1, px2, py2)))
            crop_keys.append((px1, py1, px2, py2))
            crop_meta.append((len(view_regions), r_w, reg))
            view_regions.append(reg)
            view_weights.append(r_w)

        # Exact 1.00x fast-exit path when 0 ROIs trigger: bit-identical to 1.00x calibrated output!
        if not crop_imgs:
            cands: list[tuple[int, float, np.ndarray]] = []
            for cid, dlist in merged_per_cls.items():
                for d in dlist:
                    cands.append((cid, d.score, d.box_xyxy))
            cands.sort(key=lambda x: x[1], reverse=True)
            cands = cands[:max_per_image]
            if not cands:
                return SelectiveZoomResult(
                    boxes_xyxy_norm=np.zeros((0, 4), dtype=np.float32),
                    scores=np.zeros((0,), dtype=np.float32),
                    class_ids=np.zeros((0,), dtype=np.int64),
                    zoom_rois=[],
                    num_views_run=1,
                )
            return SelectiveZoomResult(
                boxes_xyxy_norm=np.stack([c[2] for c in cands], axis=0).astype(np.float32),
                scores=np.array([c[1] for c in cands], dtype=np.float32),
                class_ids=np.array([c[0] for c in cands], dtype=np.int64),
                zoom_rois=[],
                num_views_run=1,
            )

        if precomputed_crop_cache is None:
            precomputed_crop_cache = {}
        miss_idx = [i for i, k in enumerate(crop_keys) if k not in precomputed_crop_cache]
        if miss_idx:
            miss_imgs = [crop_imgs[i] for i in miss_idx]
            labels_batch = [list(text_labels) for _ in miss_imgs]
            miss_in = self.extractor.prepare_inputs(miss_imgs, labels_batch, device=self.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                miss_traj = self.extractor(
                    pixel_values=miss_in["pixel_values"],
                    input_ids=miss_in["input_ids"],
                    token_type_ids=miss_in.get("token_type_ids"),
                    attention_mask=miss_in.get("attention_mask"),
                    pixel_mask=miss_in.get("pixel_mask"),
                )
            for j, orig_i in enumerate(miss_idx):
                sub_ids = miss_in["input_ids"][j : j + 1]
                sub_traj = DecoderTrajectory(
                    layer_logits=miss_traj.layer_logits[j : j + 1],
                    layer_boxes=miss_traj.layer_boxes[j : j + 1],
                    layer_hidden_states=(
                        miss_traj.layer_hidden_states[j : j + 1]
                        if miss_traj.layer_hidden_states is not None
                        else None
                    ),
                    init_reference_points=(
                        miss_traj.init_reference_points[j : j + 1]
                        if miss_traj.init_reference_points is not None
                        else None
                    ),
                    text_token_mask=(
                        miss_traj.text_token_mask[j : j + 1]
                        if miss_traj.text_token_mask is not None
                        else None
                    ),
                    input_ids=sub_ids,
                )
                precomputed_crop_cache[crop_keys[orig_i]] = (sub_traj, sub_ids)

        for i, (v_id, v_w, roi_reg) in enumerate(crop_meta):
            sub_traj, sub_ids = precomputed_crop_cache[crop_keys[i]]
            sub_ts = self.tristate_head(sub_traj)
            a_probs = self.extractor.aggregate_phrase_scores(
                sub_traj.layer_logits[0, -1].float(), sub_ids, tokenizer=tokenizer, text_labels=text_labels
            )
            a_dets = self._extract_view_detections(
                boxes_cxcywh=sub_ts.stabilized_boxes[0],
                phrase_probs=a_probs,
                last_posteriors=sub_ts.state_posteriors[0, -1],
                view_id=v_id,
                view_weight=v_w,
                roi_region=roi_reg,
            )
            for c, dlist in a_dets.items():
                merged_per_cls.setdefault(c, []).extend(dlist)

        boxes_out, scores_out, cids_out = scale_aware_cross_view_wbf(
            per_class_view_dets=merged_per_cls,
            view_regions=view_regions,
            view_weights=view_weights,
            iou_thr=self.wbf_iou_thr,
            post_nms_iou=self.per_view_nms_iou,
            max_roi_box_area=self.max_roi_box_area,
            min_final_score=self.per_view_min_score,
            max_per_image=max_per_image,
        )
        return SelectiveZoomResult(
            boxes_xyxy_norm=boxes_out,
            scores=scores_out,
            class_ids=cids_out,
            zoom_rois=[m[2] for m in crop_meta],
            num_views_run=1 + len(crop_meta),
        )
