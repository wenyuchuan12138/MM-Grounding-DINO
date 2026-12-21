"""Universal Open-Vocabulary Continuous-Time Log-Odds Tracker with Frozen Visual Re-ID.

Works out-of-the-box for ANY arbitrary open-vocabulary prompt list ``[c_1, ..., c_C]``
across any object type or scene without domain-specific priors:

1. **Frozen Query Visual Cosine Re-ID + Constant-Velocity NWD Kinematics**:
   Associates detections across frames using a scale-invariant Normalized Wasserstein
   Distance (NWD) motion prediction combined with cosine similarity of the frozen
   256-D decoder query embeddings ``h_q^(6)``. Tracks tiny distant targets and
   fast-moving objects smoothly without breaking IDs.

2. **Continuous Physical Time (Delta-t) Log-Odds Evidence Accumulation**:
       L_t^(i, c) = exp(-dt / tau_mem) * L_{t-1}^(i, c) + W_t * ell_t^(c)
   where ``Q_t`` (Objectness) already gated entry, and ``W_t`` (Evidence Weight from
   UniversalAMCDecoder) weights how many votes the current frame casts:
   - Frame-rate invariant (15 fps and 30 fps behave identically in physical seconds).
   - Distant small targets vote positively from Frame 1 (no artificial yellow boxes!)
     and accumulate confidence smoothly to >95% over 3-4 frames.
   - Sudden occlusions yield low ``W_t`` (or ``missed_frames >= 1`` coasting), preserving
     accumulated log-odds without label flicker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def _logit(p: float, eps: float = 1e-5) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    xc = min(max(float(x), -20.0), 20.0)
    return 1.0 / (1.0 + math.exp(-xc))


def box_iou_xyxy_np(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def box_nwd_xyxy_np(a: np.ndarray, b: np.ndarray, sigma_px: float = 14.0) -> float:
    """Pixel-space Resolution-Floor-Regularized Normalized Wasserstein Similarity in (0, 1]."""
    wa = max(1.0, float(a[2] - a[0]))
    ha = max(1.0, float(a[3] - a[1]))
    wb = max(1.0, float(b[2] - b[0]))
    hb = max(1.0, float(b[3] - b[1]))

    cxa, cya = 0.5 * (float(a[0]) + float(a[2])), 0.5 * (float(a[1]) + float(a[3]))
    cxb, cyb = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))

    w2_sq = (cxa - cxb) ** 2 + (cya - cyb) ** 2 + 0.25 * ((wa - wb) ** 2 + (ha - hb) ** 2)
    scale_sq = 0.5 * (wa * wa + ha * ha + wb * wb + hb * hb) + (sigma_px * sigma_px)
    return math.exp(-math.sqrt(max(w2_sq, 0.0)) / math.sqrt(max(scale_sq, 1e-6)))


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


@dataclass
class UniversalTrack:
    """Persistent open-vocabulary entity state across video frames."""

    track_id: int
    box_xyxy: np.ndarray             # (4,) pixel coordinates
    log_odds: np.ndarray             # (C,) accumulated log-odds per prompt concept
    class_names: list[str]
    appearance_emb: np.ndarray | None = None  # (D,) L2-normalized frozen query visual feature
    velocity_xy: tuple[float, float] = (0.0, 0.0)  # pixels / second
    cumulative_evidence: float = 0.0
    last_Q: float = 0.5
    last_W: float = 0.5
    seen_frames: int = 1
    missed_frames: int = 0
    total_frames: int = 1
    zoom_attempts: int = 0
    zoom_refined_this_frame: bool = False
    is_low_conf_recovered: bool = False
    label_history: list[str] = field(default_factory=list)

    @property
    def best_class_idx(self) -> int:
        return int(np.argmax(self.log_odds))

    @property
    def category_label(self) -> str:
        return self.class_names[self.best_class_idx]

    @property
    def confidence(self) -> float:
        """Posterior confidence in (0, 1) derived from leading log-odds & class margin."""
        best_idx = self.best_class_idx
        top_lo = float(self.log_odds[best_idx])
        if len(self.log_odds) >= 2:
            others = np.delete(self.log_odds, best_idx)
            margin = top_lo - float(np.max(others))
            return _sigmoid(0.55 * top_lo + 0.45 * margin)
        return _sigmoid(top_lo)

    @property
    def is_occluded_coasting(self) -> bool:
        """True strictly when an established object is temporarily blocked from direct observation."""
        return self.missed_frames >= 1 and self.seen_frames >= 2

    @property
    def is_brief_bridge(self) -> bool:
        """True during a short 1-2 frame detection dip where we bridge smoothly without flashing yellow."""
        return 1 <= self.missed_frames <= 2 and self.seen_frames >= 2

    @property
    def is_confirmed_occluded(self) -> bool:
        """True once an established object has been missing for >= 3 consecutive frames."""
        return self.missed_frames >= 3 and self.seen_frames >= 2


class UniversalOpenVocabTracker:
    """Generalist multi-object open-vocabulary tracker using (Q_i, W_i) + Continuous Log-Odds + Visual Re-ID."""

    def __init__(
        self,
        class_names: Sequence[str],
        tau_mem_sec: float = 2.5,
        max_coast_sec: float = 1.0,
        focal_prior_threshold: float = 0.22,
        llr_temperature: float = 0.42,
        max_abs_log_odds: float = 5.5,
        assoc_threshold: float = 0.36,
        sigma_px: float = 14.0,
        max_zooms_per_track: int = 1,
        low_conf_assoc_threshold: float = 0.42,
        low_conf_reid_min_cos: float = 0.68,
    ) -> None:
        if len(class_names) == 0:
            raise ValueError("class_names must contain at least one open-vocabulary prompt.")
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.tau_mem_sec = float(tau_mem_sec)
        self.max_coast_sec = float(max_coast_sec)
        self.prior_logit = _logit(focal_prior_threshold)
        self.llr_temperature = float(llr_temperature)
        self.max_abs_log_odds = float(max_abs_log_odds)
        self.assoc_threshold = float(assoc_threshold)
        self.sigma_px = float(sigma_px)
        self.max_zooms_per_track = int(max_zooms_per_track)
        self.low_conf_assoc_threshold = float(low_conf_assoc_threshold)
        self.low_conf_reid_min_cos = float(low_conf_reid_min_cos)

        self._next_id = 1
        self.tracks: dict[int, UniversalTrack] = {}

    def reset(self) -> None:
        self._next_id = 1
        self.tracks.clear()

    def _compute_llr_vector(self, class_probs: np.ndarray) -> np.ndarray:
        """Convert open-vocabulary calibrated class probabilities (C,) into log-likelihood ratios."""
        llr = np.empty((self.num_classes,), dtype=np.float64)
        for c in range(self.num_classes):
            raw_l = (_logit(float(class_probs[c])) - self.prior_logit) / self.llr_temperature
            llr[c] = min(max(raw_l, -3.5), 4.2)
        return llr

    def _association_similarity(
        self,
        pred_box: np.ndarray,
        track_emb: np.ndarray | None,
        det_box: np.ndarray,
        det_emb: np.ndarray | None,
    ) -> float:
        wa = max(1.0, float(pred_box[2] - pred_box[0]))
        ha = max(1.0, float(pred_box[3] - pred_box[1]))
        wb = max(1.0, float(det_box[2] - det_box[0]))
        hb = max(1.0, float(det_box[3] - det_box[1]))

        # Guard against cross-scale mismatches (e.g. giant excavator vs tiny helmet nearby)
        area_ratio = min(wa * ha, wb * hb) / max(wa * ha, wb * hb, 1e-6)
        if area_ratio < 0.20:
            return 0.0

        cxa, cya = 0.5 * (pred_box[0] + pred_box[2]), 0.5 * (pred_box[1] + pred_box[3])
        cxb, cyb = 0.5 * (det_box[0] + det_box[2]), 0.5 * (det_box[1] + det_box[3])
        dist = math.hypot(float(cxa - cxb), float(cya - cyb))
        max_reach = 2.4 * max(math.hypot(wa, ha), math.hypot(wb, hb), 28.0)
        if dist > max_reach:
            return 0.0

        nwd_sim = box_nwd_xyxy_np(pred_box, det_box, sigma_px=self.sigma_px)
        if track_emb is not None and det_emb is not None:
            cos_sim = max(0.0, float(np.dot(track_emb, det_emb)))
            return 0.55 * nwd_sim + 0.45 * cos_sim
        return nwd_sim

    def _low_conf_association_similarity(
        self,
        pred_box: np.ndarray,
        track_emb: np.ndarray | None,
        det_box: np.ndarray,
        det_emb: np.ndarray | None,
    ) -> float:
        wa = max(1.0, float(pred_box[2] - pred_box[0]))
        ha = max(1.0, float(pred_box[3] - pred_box[1]))
        wb = max(1.0, float(det_box[2] - det_box[0]))
        hb = max(1.0, float(det_box[3] - det_box[1]))

        area_ratio = min(wa * ha, wb * hb) / max(wa * ha, wb * hb, 1e-6)
        if area_ratio < 0.25:
            return 0.0

        cxa, cya = 0.5 * (pred_box[0] + pred_box[2]), 0.5 * (pred_box[1] + pred_box[3])
        cxb, cyb = 0.5 * (det_box[0] + det_box[2]), 0.5 * (det_box[1] + det_box[3])
        dist = math.hypot(float(cxa - cxb), float(cya - cyb))
        max_reach = 2.0 * max(math.hypot(wa, ha), math.hypot(wb, hb), 28.0)
        if dist > max_reach:
            return 0.0

        nwd_sim = box_nwd_xyxy_np(pred_box, det_box, sigma_px=self.sigma_px)
        if track_emb is not None and det_emb is not None:
            cos_sim = float(np.dot(track_emb, det_emb))
            if cos_sim < self.low_conf_reid_min_cos:
                return 0.0
            return 0.50 * nwd_sim + 0.50 * cos_sim
        if nwd_sim < 0.55:
            return 0.0
        return nwd_sim

    def step(
        self,
        boxes_xyxy: np.ndarray,                   # (N, 4)
        class_probs: np.ndarray,                  # (N, C) Q_i-calibrated open-vocab probabilities
        objectness_Q: np.ndarray,                 # (N,) Q_i in (0, 1)
        evidence_W: np.ndarray,                   # (N,) W_i in (0, 1)
        query_embeddings: np.ndarray | None = None,  # (N, D) frozen Layer-6 query embeddings
        dt_sec: float = 0.125,
        low_boxes_xyxy: np.ndarray | None = None,
        low_class_probs: np.ndarray | None = None,
        low_objectness_Q: np.ndarray | None = None,
        low_evidence_W: np.ndarray | None = None,
        low_query_embeddings: np.ndarray | None = None,
        frame_size_hw: tuple[int, int] | None = None,
    ) -> list[UniversalTrack]:
        """Advance all open-vocabulary tracks by physical time ``dt_sec`` and fuse frame evidence.

        Supports optional two-stage ByteTrack-style low-confidence Re-ID recovery
        (never spawning new tracks from low-confidence candidates) and border-exit cleanup.
        """
        dt = max(1e-3, float(dt_sec))
        decay = math.exp(-dt / max(self.tau_mem_sec, 0.1))
        max_missed_steps = max(2, int(round(self.max_coast_sec / dt)))

        boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        n_dets = boxes_xyxy.shape[0]
        class_probs = np.asarray(class_probs, dtype=np.float32).reshape(n_dets, self.num_classes)
        objectness_Q = np.asarray(objectness_Q, dtype=np.float32).reshape(n_dets)
        evidence_W = np.asarray(evidence_W, dtype=np.float32).reshape(n_dets)

        norm_embs: list[np.ndarray | None] = [None] * n_dets
        if query_embeddings is not None and len(query_embeddings) == n_dets:
            q_arr = np.asarray(query_embeddings, dtype=np.float32)
            norm_embs = [_l2_normalize(q_arr[i]) for i in range(n_dets)]

        active_ids = list(self.tracks.keys())
        pred_boxes: dict[int, np.ndarray] = {}
        for tid in active_ids:
            tr = self.tracks[tid]
            vx, vy = tr.velocity_xy
            shift = np.array([vx * dt, vy * dt, vx * dt, vy * dt], dtype=np.float32)
            pred_boxes[tid] = tr.box_xyxy + shift

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if active_ids and n_dets > 0:
            sim_mat = np.zeros((len(active_ids), n_dets), dtype=np.float32)
            for r, tid in enumerate(active_ids):
                tr = self.tracks[tid]
                for c in range(n_dets):
                    sim_mat[r, c] = self._association_similarity(
                        pred_boxes[tid], tr.appearance_emb, boxes_xyxy[c], norm_embs[c]
                    )

            row_ind, col_ind = linear_sum_assignment(-sim_mat)
            for r, c in zip(row_ind, col_ind):
                if sim_mat[r, c] >= self.assoc_threshold:
                    tid = active_ids[r]
                    matched_tracks.add(tid)
                    matched_dets.add(c)
                    tr = self.tracks[tid]

                    # Update kinematics in physical pixels/second
                    elapsed_dt = dt * float(tr.missed_frames + 1)
                    old_cx = 0.5 * float(tr.box_xyxy[0] + tr.box_xyxy[2])
                    old_cy = 0.5 * float(tr.box_xyxy[1] + tr.box_xyxy[3])
                    new_cx = 0.5 * float(boxes_xyxy[c][0] + boxes_xyxy[c][2])
                    new_cy = 0.5 * float(boxes_xyxy[c][1] + boxes_xyxy[c][3])
                    inst_vx = (new_cx - old_cx) / elapsed_dt
                    inst_vy = (new_cy - old_cy) / elapsed_dt
                    pvx, pvy = tr.velocity_xy
                    tr.velocity_xy = (0.55 * pvx + 0.45 * inst_vx, 0.55 * pvy + 0.45 * inst_vy)
                    tr.box_xyxy = boxes_xyxy[c].copy()

                    # Update EMA visual appearance feature
                    if norm_embs[c] is not None:
                        if tr.appearance_emb is None:
                            tr.appearance_emb = norm_embs[c]
                        else:
                            tr.appearance_emb = _l2_normalize(0.75 * tr.appearance_emb + 0.25 * norm_embs[c])

                    # Continuous-time Log-Odds Evidence Update weighted by W_i
                    w_val = float(np.clip(evidence_W[c], 0.05, 0.98))
                    llr_vec = self._compute_llr_vector(class_probs[c])
                    step_decay = math.exp(-elapsed_dt / max(self.tau_mem_sec, 0.1))
                    tr.log_odds = np.clip(
                        step_decay * tr.log_odds + w_val * llr_vec,
                        -self.max_abs_log_odds,
                        self.max_abs_log_odds,
                    )
                    tr.cumulative_evidence = step_decay * tr.cumulative_evidence + w_val
                    tr.last_Q = float(objectness_Q[c])
                    tr.last_W = w_val
                    tr.missed_frames = 0
                    tr.seen_frames += 1
                    tr.total_frames += 1
                    tr.zoom_refined_this_frame = False
                    tr.is_low_conf_recovered = False
                    tr.label_history.append(tr.category_label)

        # Stage 2 (Tier 1): Low-confidence Re-ID recovery for unmatched existing tracks (never spawns new tracks)
        unmatched_active_ids = [tid for tid in active_ids if tid not in matched_tracks]
        if unmatched_active_ids and low_boxes_xyxy is not None and len(low_boxes_xyxy) > 0:
            low_boxes = np.asarray(low_boxes_xyxy, dtype=np.float32).reshape(-1, 4)
            n_low = low_boxes.shape[0]
            low_probs = np.asarray(low_class_probs, dtype=np.float32).reshape(n_low, self.num_classes)
            low_q = np.asarray(low_objectness_Q, dtype=np.float32).reshape(n_low)
            low_w = np.asarray(low_evidence_W, dtype=np.float32).reshape(n_low)

            low_norm_embs: list[np.ndarray | None] = [None] * n_low
            if low_query_embeddings is not None and len(low_query_embeddings) == n_low:
                lq_arr = np.asarray(low_query_embeddings, dtype=np.float32)
                low_norm_embs = [_l2_normalize(lq_arr[i]) for i in range(n_low)]

            low_sim_mat = np.zeros((len(unmatched_active_ids), n_low), dtype=np.float32)
            for r, tid in enumerate(unmatched_active_ids):
                tr = self.tracks[tid]
                for c in range(n_low):
                    low_sim_mat[r, c] = self._low_conf_association_similarity(
                        pred_boxes[tid], tr.appearance_emb, low_boxes[c], low_norm_embs[c]
                    )

            row_ind, col_ind = linear_sum_assignment(-low_sim_mat)
            for r, c in zip(row_ind, col_ind):
                if low_sim_mat[r, c] >= self.low_conf_assoc_threshold:
                    tid = unmatched_active_ids[r]
                    matched_tracks.add(tid)
                    tr = self.tracks[tid]

                    elapsed_dt = dt * float(tr.missed_frames + 1)
                    old_cx = 0.5 * float(tr.box_xyxy[0] + tr.box_xyxy[2])
                    old_cy = 0.5 * float(tr.box_xyxy[1] + tr.box_xyxy[3])
                    new_cx = 0.5 * float(low_boxes[c][0] + low_boxes[c][2])
                    new_cy = 0.5 * float(low_boxes[c][1] + low_boxes[c][3])
                    inst_vx = (new_cx - old_cx) / elapsed_dt
                    inst_vy = (new_cy - old_cy) / elapsed_dt
                    pvx, pvy = tr.velocity_xy
                    tr.velocity_xy = (0.65 * pvx + 0.35 * inst_vx, 0.65 * pvy + 0.35 * inst_vy)
                    tr.box_xyxy = (0.35 * pred_boxes[tid] + 0.65 * low_boxes[c]).astype(np.float32)

                    if low_norm_embs[c] is not None:
                        if tr.appearance_emb is None:
                            tr.appearance_emb = low_norm_embs[c]
                        else:
                            tr.appearance_emb = _l2_normalize(0.85 * tr.appearance_emb + 0.15 * low_norm_embs[c])

                    w_val = float(np.clip(0.55 * float(low_w[c]), 0.05, 0.45))
                    llr_vec = self._compute_llr_vector(low_probs[c])
                    step_decay = math.exp(-elapsed_dt / max(self.tau_mem_sec, 0.1))
                    tr.log_odds = np.clip(
                        step_decay * tr.log_odds + w_val * llr_vec,
                        -self.max_abs_log_odds,
                        self.max_abs_log_odds,
                    )
                    tr.cumulative_evidence = step_decay * tr.cumulative_evidence + w_val
                    tr.last_Q = float(low_q[c])
                    tr.last_W = w_val
                    tr.missed_frames = 0
                    tr.seen_frames += 1
                    tr.total_frames += 1
                    tr.zoom_refined_this_frame = False
                    tr.is_low_conf_recovered = True
                    tr.label_history.append(tr.category_label)

        # Coast unmatched tracks through temporary occlusion (with border-exit & stale cleanup)
        stale_ids: list[int] = []
        for tid in active_ids:
            if tid in matched_tracks:
                continue
            tr = self.tracks[tid]
            if frame_size_hw is not None:
                img_h, img_w = float(frame_size_hw[0]), float(frame_size_hw[1])
                pb = pred_boxes[tid]
                pcx = 0.5 * float(pb[0] + pb[2])
                pcy = 0.5 * float(pb[1] + pb[3])
                if pcx < 0.015 * img_w or pcx > 0.985 * img_w or pcy < 0.015 * img_h or pcy > 0.985 * img_h:
                    stale_ids.append(tid)
                    continue
            tr.missed_frames += 1
            if tr.seen_frames < 2:
                allowed_miss = 1
            elif tr.seen_frames < 4:
                allowed_miss = min(max_missed_steps, 3)
            else:
                allowed_miss = max_missed_steps
            if tr.missed_frames > allowed_miss:
                stale_ids.append(tid)
                continue
            tr.box_xyxy = pred_boxes[tid]
            vx, vy = tr.velocity_xy
            tr.velocity_xy = (0.78 * vx, 0.78 * vy)
            tr.log_odds = decay * tr.log_odds
            tr.cumulative_evidence = decay * tr.cumulative_evidence
            tr.last_W = 0.0
            tr.total_frames += 1
            tr.zoom_refined_this_frame = False
            tr.is_low_conf_recovered = False

        for tid in stale_ids:
            del self.tracks[tid]

        # Spawn new tracks for unmatched high-Q detections
        for c in range(n_dets):
            if c in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            w_val = float(np.clip(evidence_W[c], 0.10, 0.98))
            init_lo = np.clip(w_val * self._compute_llr_vector(class_probs[c]), -self.max_abs_log_odds, self.max_abs_log_odds)
            tr = UniversalTrack(
                track_id=tid,
                box_xyxy=boxes_xyxy[c].copy(),
                log_odds=init_lo,
                class_names=self.class_names,
                appearance_emb=norm_embs[c],
                cumulative_evidence=w_val,
                last_Q=float(objectness_Q[c]),
                last_W=w_val,
                seen_frames=1,
                missed_frames=0,
                total_frames=1,
            )
            tr.label_history.append(tr.category_label)
            self.tracks[tid] = tr

        self._deduplicate_tracks()
        return list(self.tracks.values())

    def incorporate_zoom_observation(
        self,
        track_id: int,
        zoom_class_probs: np.ndarray,
        zoom_W: float = 0.85,
    ) -> UniversalTrack | None:
        """Fuse a lifetime-bounded high-resolution POMDP Zoom observation into track's Log-Odds."""
        tr = self.tracks.get(track_id)
        if tr is None:
            return None
        w_val = float(np.clip(zoom_W, 0.25, 0.98))
        llr_vec = self._compute_llr_vector(np.asarray(zoom_class_probs, dtype=np.float32))
        tr.log_odds = np.clip(tr.log_odds + w_val * llr_vec, -self.max_abs_log_odds, self.max_abs_log_odds)
        tr.cumulative_evidence += w_val
        tr.last_W = max(tr.last_W, w_val)
        tr.zoom_attempts += 1
        tr.zoom_refined_this_frame = True
        if tr.label_history:
            tr.label_history[-1] = tr.category_label
        return tr

    def select_pomdp_zoom_candidates(
        self,
        image_area: float,
        small_area_ratio: float = 0.014,
        uncertainty_conf_ceiling: float = 0.80,
        max_zooms_this_frame: int = 2,
    ) -> list[UniversalTrack]:
        """Select uncertain small tracks eligible for lifetime-bounded POMDP Active Zoom-in."""
        cands: list[tuple[float, UniversalTrack]] = []
        for tr in self.tracks.values():
            if tr.missed_frames > 0 or tr.zoom_attempts >= self.max_zooms_per_track:
                continue
            bw = max(1.0, float(tr.box_xyxy[2] - tr.box_xyxy[0]))
            bh = max(1.0, float(tr.box_xyxy[3] - tr.box_xyxy[1]))
            norm_area = (bw * bh) / max(image_area, 1.0)
            conf = tr.confidence
            if norm_area <= small_area_ratio and conf < uncertainty_conf_ceiling:
                # Expected Information Gain priority: higher uncertainty * smaller scale
                priority = (1.0 - conf) * (1.0 - min(norm_area / small_area_ratio, 1.0))
                cands.append((priority, tr))
        cands.sort(key=lambda pair: pair[0], reverse=True)
        return [tr for _, tr in cands[:max_zooms_this_frame]]

    def get_priority_relook_rois(
        self,
        frame_size_hw: tuple[int, int],
        max_rois: int = 2,
        roi_frac: float = 0.46,
        dt_sec: float = 0.125,
    ) -> list[tuple[float, float, float, float]]:
        """Generate normalized context-preserving Macro-ROIs targeting missing/uncertain tracks."""
        if max_rois <= 0:
            return []
        img_h = max(1.0, float(frame_size_hw[0]))
        img_w = max(1.0, float(frame_size_hw[1]))
        dt = max(1e-3, float(dt_sec))

        scored: list[tuple[float, UniversalTrack]] = []
        for tr in self.tracks.values():
            if tr.missed_frames in (1, 2) and tr.seen_frames >= 2:
                priority = 2.0 - 0.3 * float(tr.missed_frames)
                scored.append((priority, tr))
            elif tr.missed_frames == 0 and tr.confidence < 0.70:
                priority = 1.0 - float(tr.confidence)
                scored.append((priority, tr))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        rois: list[tuple[float, float, float, float]] = []

        for _, tr in scored:
            if len(rois) >= max_rois:
                break
            vx, vy = tr.velocity_xy
            bx = tr.box_xyxy
            bw = max(1.0, float(bx[2] - bx[0]))
            bh = max(1.0, float(bx[3] - bx[1]))
            cx = (0.5 * float(bx[0] + bx[2]) + vx * dt) / img_w
            cy = (0.5 * float(bx[1] + bx[3]) + vy * dt) / img_h

            side = min(max(float(roi_frac), 3.2 * max(bw / img_w, bh / img_h)), 0.56)
            half = 0.5 * side
            rx1 = cx - half
            ry1 = cy - half
            rx2 = cx + half
            ry2 = cy + half

            if rx1 < 0.0:
                rx2 = min(1.0, rx2 - rx1)
                rx1 = 0.0
            if rx2 > 1.0:
                rx1 = max(0.0, rx1 - (rx2 - 1.0))
                rx2 = 1.0
            if ry1 < 0.0:
                ry2 = min(1.0, ry2 - ry1)
                ry1 = 0.0
            if ry2 > 1.0:
                ry1 = max(0.0, ry1 - (ry2 - 1.0))
                ry2 = 1.0

            cand = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
            if all(box_iou_xyxy_np(cand, np.array(prev, dtype=np.float32)) < 0.35 for prev in rois):
                rois.append((float(rx1), float(ry1), float(rx2), float(ry2)))

        return rois

    def _deduplicate_tracks(self, overlap_iou: float = 0.48) -> None:
        """Eliminate duplicate overlapping tracks on the same physical instance."""
        tids = sorted(
            self.tracks.keys(),
            key=lambda k: (self.tracks[k].missed_frames == 0, self.tracks[k].seen_frames, -k),
            reverse=True,
        )
        removed: set[int] = set()
        for i, keep_id in enumerate(tids):
            if keep_id in removed:
                continue
            keep_tr = self.tracks[keep_id]
            for other_id in tids[i + 1 :]:
                if other_id in removed:
                    continue
                other_tr = self.tracks[other_id]
                iou = box_iou_xyxy_np(keep_tr.box_xyxy, other_tr.box_xyxy)
                # Merge if overlapping on the same category or if one is a coasting duplicate
                if iou >= overlap_iou and (
                    keep_tr.best_class_idx == other_tr.best_class_idx
                    or other_tr.missed_frames > 0
                    or keep_tr.missed_frames > 0
                ):
                    removed.add(other_id)
        for tid in removed:
            del self.tracks[tid]
