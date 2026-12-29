"""Route 2.5: Neural-HMM s1-Driven Adaptive-Scale POMDP Active Re-Observation Detector.

Uses the pure Forward-Backward Neural-HMM's exact latent states:
    - ``alpha^(6)(s1)`` (Transient / Ambiguous belief) -> drives WHERE and AT WHAT SCALE
      to crop context-preserving Macro-ROIs on an 8x6 POMDP information-gain grid.
    - ``alpha^(6)(s2)`` (Converged Object belief) -> weights each view detection inside
      coverage-normalized cross-view Bayesian WBF and calibrates scores via learned ``cal_beta``.
    - ``stabilized_boxes`` -> conservatively stabilizes early-converged Layer-5/6 boxes.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.ops import nms

from src.active_perception.markov_tta_wbf import (
    ActiveWBFResult,
    ViewDetection,
    _iou_xyxy_np,
    cross_view_bayesian_wbf,
)
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.hmm_decoder.neural_hmm import NeuralLatentHMMDecoder
from src.utils.geometry import box_cxcywh_to_xyxy


def select_hmm_s1_macro_rois(
    layer_boxes: torch.Tensor,       # (L, Q, 4) normalized cxcywh
    state_posteriors: torch.Tensor,  # (L, Q, 3) normalized alpha^(l)(s0, s1, s2)
    max_rois: int = 2,
    roi_frac: float = 0.54,
    min_cluster_energy: float = 0.45,
    extra_s1_grid: np.ndarray | None = None,
    adaptive_scale: bool = True,
    min_roi_frac: float = 0.38,
    max_roi_frac: float = 0.56,
) -> list[tuple[float, float, float, float]]:
    """Select up to K adaptive-scale Macro-ROIs maximizing 2D-HMM s1 (transient/occluded) belief."""
    if max_rois <= 0 or state_posteriors.shape[0] == 0:
        return []

    b_last = layer_boxes[-1].float()
    s1_belief = state_posteriors[-1, :, 1].float()
    area = b_last[:, 2].clamp(min=0.0) * b_last[:, 3].clamp(min=0.0)

    eligible = (area >= 1e-5) & (area <= 0.08) & (s1_belief >= 0.15)
    u_score = torch.where(eligible, s1_belief, torch.zeros_like(s1_belief))

    extra_sum = float(np.asarray(extra_s1_grid, dtype=np.float32).sum()) if extra_s1_grid is not None else 0.0
    if float(u_score.sum().item()) + extra_sum < min_cluster_energy:
        return []

    gx_bins, gy_bins = 8, 6
    grid = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    scale_sum = np.zeros((gy_bins, gx_bins), dtype=np.float32)
    depth_energy = np.zeros((gy_bins, gx_bins), dtype=np.float32)

    cx_np = b_last[:, 0].clamp(0.0, 0.999).cpu().numpy()
    cy_np = b_last[:, 1].clamp(0.0, 0.999).cpu().numpy()
    u_np = u_score.cpu().numpy()
    s_np = torch.sqrt(area.clamp(min=1e-6)).cpu().numpy()

    for q_i in range(len(u_np)):
        if u_np[q_i] <= 0.0:
            continue
        gx = min(gx_bins - 1, max(0, int(cx_np[q_i] * gx_bins)))
        gy = min(gy_bins - 1, max(0, int(cy_np[q_i] * gy_bins)))
        w_val = float(u_np[q_i])
        grid[gy, gx] += w_val
        depth_energy[gy, gx] += w_val
        scale_sum[gy, gx] += w_val * float(s_np[q_i])

    if extra_s1_grid is not None:
        eg = np.asarray(extra_s1_grid, dtype=np.float32)
        if eg.shape == grid.shape:
            grid = grid + eg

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
        rcx = (px + 0.5) / float(gx_bins)
        rcy = (py + 0.5) / float(gy_bins)

        y0, y1 = max(0, py - 1), min(gy_bins, py + 2)
        x0, x1 = max(0, px - 1), min(gx_bins, px + 2)
        if adaptive_scale:
            local_de = float(depth_energy[y0:y1, x0:x1].sum())
            if local_de > 1e-4:
                mean_s = float(scale_sum[y0:y1, x0:x1].sum()) / local_de
                frac_t = (mean_s - 0.04) / 0.06
                local_frac = float(np.clip(min_roi_frac + frac_t * (max_roi_frac - min_roi_frac), min_roi_frac, max_roi_frac))
            else:
                local_frac = float(roi_frac)
        else:
            local_frac = float(roi_frac)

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


class NeuralHMMPOMDPDetector:
    """Route 2.5 Detector: Forward-Backward Neural-HMM Adaptive-Scale s1-POMDP + s2 Bayesian WBF."""

    def __init__(
        self,
        extractor: LLMDetBackboneExtractor,
        neural_hmm: NeuralLatentHMMDecoder,
        device: str = "cuda",
        enable_hflip: bool = True,
        max_macro_rois: int = 2,
        roi_frac: float = 0.54,
        min_cluster_energy: float = 0.45,
        belief_beta: float | None = None,
        adaptive_scale: bool = True,
        wbf_iou_thr: float = 0.55,
        per_view_min_score: float = 0.008,
        per_view_nms_iou: float = 0.65,
        global_weight: float = 1.0,
        hflip_weight: float = 0.95,
        roi_weight: float = 0.90,
        max_roi_box_area: float = 0.12,
    ) -> None:
        self.extractor = extractor
        self.neural_hmm = neural_hmm
        self.device = device
        self.enable_hflip = enable_hflip
        self.max_macro_rois = max_macro_rois
        self.roi_frac = roi_frac
        self.min_cluster_energy = min_cluster_energy
        self.belief_beta = belief_beta
        self.adaptive_scale = adaptive_scale
        self.wbf_iou_thr = wbf_iou_thr
        self.per_view_min_score = per_view_min_score
        self.per_view_nms_iou = per_view_nms_iou
        self.global_weight = global_weight
        self.hflip_weight = hflip_weight
        self.roi_weight = roi_weight
        self.max_roi_box_area = max_roi_box_area

    def _effective_beta(self) -> float:
        if self.belief_beta is not None:
            return float(self.belief_beta)
        return float(self.neural_hmm.get_cal_beta().item())

    def _extract_view_detections(
        self,
        boxes_cxcywh: torch.Tensor,      # (Q, 4) stabilized boxes
        phrase_probs: torch.Tensor,      # (Q, C)
        s2_belief: torch.Tensor,         # (Q,)
        view_id: int,
        view_weight: float,
        is_hflip: bool = False,
        roi_region: tuple[float, float, float, float] | None = None,
        last_posteriors: torch.Tensor | None = None,  # (Q, 3) optional full [P(s0), P(s1), P(s2)]
    ) -> dict[int, list[ViewDetection]]:
        if (
            self.belief_beta is None
            and last_posteriors is not None
            and hasattr(self.neural_hmm, "calibrate_with_posteriors")
        ):
            cal_probs = self.neural_hmm.calibrate_with_posteriors(phrase_probs, last_posteriors)  # type: ignore[operator]
        else:
            cal_probs = self.neural_hmm.calibrate_phrase_probs(phrase_probs, s2_belief, beta=self._effective_beta())
        stability = (0.5 + 0.5 * s2_belief.float()).clamp(0.5, 1.0)

        boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh.float()).clamp(0.0, 1.0)
        if is_hflip:
            boxes_xyxy = torch.stack(
                [1.0 - boxes_xyxy[:, 2], boxes_xyxy[:, 1], 1.0 - boxes_xyxy[:, 0], boxes_xyxy[:, 3]], dim=-1
            )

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
            valid_mask &= mapped_area <= self.max_roi_box_area

        per_cls: dict[int, list[ViewDetection]] = {}
        for c in range(cal_probs.shape[1]):
            sc = cal_probs[:, c].float()
            keep = torch.where(valid_mask & (sc >= self.per_view_min_score))[0]
            if keep.numel() == 0:
                continue
            bc = boxes_xyxy[keep]
            scc = sc[keep]
            stc = stability[keep]
            if bc.shape[0] > 1:
                nk = nms(bc, scc, self.per_view_nms_iou)
                bc, scc, stc = bc[nk], scc[nk], stc[nk]
            b_np, s_np, st_np = bc.cpu().numpy(), scc.cpu().numpy(), stc.cpu().numpy()
            per_cls[c] = [
                ViewDetection(box_xyxy=b_np[k], score=float(s_np[k]), view_id=view_id, view_weight=view_weight, stability=float(st_np[k]))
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
        global_hmm_posteriors: torch.Tensor | None = None,
        global_stabilized_boxes: torch.Tensor | None = None,
        max_per_image: int = 100,
        temporal_s1_grid: np.ndarray | None = None,
        temporal_lambda: float = 1.4,
        precomputed_view_cache: dict[tuple[str, tuple[int, int, int, int]], tuple[DecoderTrajectory, torch.Tensor]] | None = None,
    ) -> ActiveWBFResult:
        use_fp16 = self.device.startswith("cuda")
        tokenizer = getattr(self.extractor.processor, "tokenizer", None)
        self.neural_hmm.eval()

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

        if global_hmm_posteriors is None or global_stabilized_boxes is None:
            g_hmm = self.neural_hmm(global_traj)
            g_post = g_hmm.state_posteriors[0]
            g_boxes_cxcywh = g_hmm.stabilized_boxes[0]
        else:
            g_post = global_hmm_posteriors
            g_boxes_cxcywh = global_stabilized_boxes

        g_probs = self.extractor.aggregate_phrase_scores(
            global_traj.layer_logits[0, -1].float(), global_input_ids, tokenizer=tokenizer, text_labels=text_labels
        )

        extra_s1 = (
            float(temporal_lambda) * np.asarray(temporal_s1_grid, dtype=np.float32)
            if temporal_s1_grid is not None
            else None
        )
        macro_rois = select_hmm_s1_macro_rois(
            layer_boxes=global_traj.layer_boxes[0],
            state_posteriors=g_post,
            max_rois=self.max_macro_rois,
            roi_frac=self.roi_frac,
            min_cluster_energy=self.min_cluster_energy,
            extra_s1_grid=extra_s1,
            adaptive_scale=self.adaptive_scale,
        )

        w_px, h_px = image.size
        aux_images: list[Image.Image] = []
        aux_keys: list[tuple[str, tuple[int, int, int, int]]] = []
        aux_meta: list[tuple[int, float, bool, tuple[float, float, float, float] | None]] = []
        view_regions: list[tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 1.0)]
        view_weights: list[float] = [self.global_weight]

        if self.enable_hflip:
            aux_images.append(ImageOps.mirror(image))
            aux_keys.append(("hflip", (0, 0, w_px, h_px)))
            aux_meta.append((len(view_regions), self.hflip_weight, True, None))
            view_regions.append((0.0, 0.0, 1.0, 1.0))
            view_weights.append(self.hflip_weight)

        for rx1, ry1, rx2, ry2 in macro_rois:
            px1, py1 = max(0, int(round(rx1 * w_px))), max(0, int(round(ry1 * h_px)))
            px2, py2 = min(w_px, int(round(rx2 * w_px))), min(h_px, int(round(ry2 * h_px)))
            if (px2 - px1) < 32 or (py2 - py1) < 32:
                continue
            reg = (px1 / float(w_px), py1 / float(h_px), px2 / float(w_px), py2 / float(h_px))
            r_w = 0.95 if (rx2 - rx1) <= 0.46 else self.roi_weight
            aux_images.append(image.crop((px1, py1, px2, py2)))
            aux_keys.append(("crop", (px1, py1, px2, py2)))
            aux_meta.append((len(view_regions), r_w, False, reg))
            view_regions.append(reg)
            view_weights.append(r_w)

        merged_per_cls = self._extract_view_detections(
            boxes_cxcywh=g_boxes_cxcywh,
            phrase_probs=g_probs,
            s2_belief=g_post[-1, :, 2],
            view_id=0,
            view_weight=self.global_weight,
            last_posteriors=g_post[-1],
        )

        if aux_images:
            if precomputed_view_cache is None:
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
                aux_hmm = self.neural_hmm(aux_traj)
                for b_idx, (v_id, v_w, is_flip, roi_reg) in enumerate(aux_meta):
                    a_probs = self.extractor.aggregate_phrase_scores(
                        aux_traj.layer_logits[b_idx, -1].float(),
                        aux_in["input_ids"][b_idx : b_idx + 1],
                        tokenizer=tokenizer,
                        text_labels=text_labels,
                    )
                    a_dets = self._extract_view_detections(
                        boxes_cxcywh=aux_hmm.stabilized_boxes[b_idx],
                        phrase_probs=a_probs,
                        s2_belief=aux_hmm.converged_belief[b_idx],
                        view_id=v_id,
                        view_weight=v_w,
                        is_hflip=is_flip,
                        roi_region=roi_reg,
                        last_posteriors=aux_hmm.state_posteriors[b_idx, -1],
                    )
                    for c, dlist in a_dets.items():
                        merged_per_cls.setdefault(c, []).extend(dlist)
            else:
                missing_idx = [i for i, k in enumerate(aux_keys) if k not in precomputed_view_cache]
                if missing_idx:
                    miss_imgs = [aux_images[i] for i in missing_idx]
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
                    for j, orig_i in enumerate(missing_idx):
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
                        )
                        precomputed_view_cache[aux_keys[orig_i]] = (sub_traj, miss_in["input_ids"][j : j + 1])

                for i, (v_id, v_w, is_flip, roi_reg) in enumerate(aux_meta):
                    sub_traj, sub_ids = precomputed_view_cache[aux_keys[i]]
                    sub_hmm = self.neural_hmm(sub_traj)
                    a_probs = self.extractor.aggregate_phrase_scores(
                        sub_traj.layer_logits[0, -1].float(),
                        sub_ids,
                        tokenizer=tokenizer,
                        text_labels=text_labels,
                    )
                    a_dets = self._extract_view_detections(
                        boxes_cxcywh=sub_hmm.stabilized_boxes[0],
                        phrase_probs=a_probs,
                        s2_belief=sub_hmm.converged_belief[0],
                        view_id=v_id,
                        view_weight=v_w,
                        is_hflip=is_flip,
                        roi_region=roi_reg,
                        last_posteriors=sub_hmm.state_posteriors[0, -1],
                    )
                    for c, dlist in a_dets.items():
                        merged_per_cls.setdefault(c, []).extend(dlist)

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
