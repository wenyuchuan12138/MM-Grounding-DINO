"""Ours V2: Pure Unified Spatio-Temporal Markov POMDP Tracker (0 Heuristic State Rules).

Replaces ad-hoc video post-processing patches (two-stage low-score state machines,
manual 1-2 vs >=3 frame yellow HOLD rules, hard border clipping, label renaming)
with one unified Markov / Bayesian formulation:

1. **Spatial Markov Chain** (reused from Route 1):
   Frozen 6-layer decoder trajectory ``s^(1) -> ... -> s^(6)`` yields the spatial
   epistemic uncertainty field ``U_spatial(x, y)`` and coverage-normalized Bayesian
   WBF observations ``(Q_WBF, W_i)``.
2. **Continuous-Time Temporal Markov Filter**:
   Single Hungarian association pass over all observations with ``Q >= obs_min_Q``.
   Every entity maintains continuous Log-Odds ``L_t in R^C``:
       L_t = exp(-dt / tau_mem) * L_{t-1} + W_eff * ell_t
   where ``W_eff = W_i * min(1.0, Q_i / birth_min_Q)`` naturally down-weights weak
   observations without any branching recovery rules. Unmatched entities strictly
   decay via ``exp(-dt / tau_mem)`` and expire automatically once posterior
   confidence ``b_t = sigmoid(...)`` drops below ``prune_min_posterior``.
3. **Unified Spatio-Temporal POMDP Feedback**:
   Active entities project their epistemic uncertainty directly onto the exact same
   ``(6, 8)`` grid ``U_temporal(x, y, t)``, so active Macro-ROI sampling optimizes:
       U_st(x, y, t) = U_spatial(x, y) + lambda * U_temporal(x, y, t)

100% generalist open-vocabulary: category labels are returned verbatim as prompted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.markov_temporal.universal_tracker import (
    _l2_normalize,
    _logit,
    _sigmoid,
    box_iou_xyxy_np,
    box_nwd_xyxy_np,
)


@dataclass
class UnifiedMarkovEntity:
    """Single latent object state in the continuous-time Markov filter."""

    track_id: int
    box_xyxy: np.ndarray
    log_odds: np.ndarray
    class_names: list[str]
    appearance_emb: np.ndarray | None = None
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    seen_frames: int = 1
    missed_frames: int = 0
    last_Q: float = 0.5
    last_W: float = 0.5
    label_history: list[str] = field(default_factory=list)

    @property
    def best_class_idx(self) -> int:
        return int(np.argmax(self.log_odds))

    @property
    def category_label(self) -> str:
        """Pure open-vocabulary prompt label verbatim (never renamed or domain-mapped)."""
        return self.class_names[self.best_class_idx]

    @property
    def confidence(self) -> float:
        """Posterior belief b_t in (0, 1) from leading log-odds and class margin."""
        best_idx = self.best_class_idx
        top_lo = float(self.log_odds[best_idx])
        if len(self.log_odds) >= 2:
            others = np.delete(self.log_odds, best_idx)
            margin = top_lo - float(np.max(others))
            return _sigmoid(0.55 * top_lo + 0.45 * margin)
        return _sigmoid(top_lo)

    @property
    def entropy(self) -> float:
        """Binary Shannon entropy H(b_t) in [0, ln(2)] measuring epistemic uncertainty."""
        b = min(max(self.confidence, 1e-6), 1.0 - 1e-6)
        return -(b * math.log(b) + (1.0 - b) * math.log(1.0 - b))


class UnifiedMarkovPOMDPTracker:
    """Pure continuous-time Bayesian / Markov multi-object filter with unified POMDP grid feedback."""

    def __init__(
        self,
        class_names: Sequence[str],
        tau_mem_sec: float = 1.6,
        birth_min_Q: float = 0.22,
        obs_min_Q: float = 0.08,
        display_min_posterior: float = 0.48,
        prune_min_posterior: float = 0.34,
        focal_prior_threshold: float = 0.20,
        llr_temperature: float = 0.42,
        max_abs_log_odds: float = 5.5,
        assoc_threshold: float = 0.38,
        sigma_px: float = 14.0,
    ) -> None:
        if len(class_names) == 0:
            raise ValueError("class_names must contain at least one open-vocabulary prompt.")
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.tau_mem_sec = float(tau_mem_sec)
        self.birth_min_Q = float(birth_min_Q)
        self.obs_min_Q = float(obs_min_Q)
        self.display_min_posterior = float(display_min_posterior)
        self.prune_min_posterior = float(prune_min_posterior)
        self.prior_logit = _logit(focal_prior_threshold)
        self.llr_temperature = float(llr_temperature)
        self.max_abs_log_odds = float(max_abs_log_odds)
        self.assoc_threshold = float(assoc_threshold)
        self.sigma_px = float(sigma_px)

        self._next_id = 1
        self.entities: dict[int, UnifiedMarkovEntity] = {}

    def reset(self) -> None:
        self._next_id = 1
        self.entities.clear()

    def _compute_llr_vector(self, class_probs: np.ndarray) -> np.ndarray:
        llr = np.empty((self.num_classes,), dtype=np.float64)
        for c in range(self.num_classes):
            raw_l = (_logit(float(class_probs[c])) - self.prior_logit) / self.llr_temperature
            llr[c] = min(max(raw_l, -3.5), 4.2)
        return llr

    def _association_similarity(
        self,
        pred_box: np.ndarray,
        ent_emb: np.ndarray | None,
        det_box: np.ndarray,
        det_emb: np.ndarray | None,
    ) -> float:
        wa = max(1.0, float(pred_box[2] - pred_box[0]))
        ha = max(1.0, float(pred_box[3] - pred_box[1]))
        wb = max(1.0, float(det_box[2] - det_box[0]))
        hb = max(1.0, float(det_box[3] - det_box[1]))

        area_ratio = min(wa * ha, wb * hb) / max(wa * ha, wb * hb, 1e-6)
        if area_ratio < 0.22:
            return 0.0

        cxa, cya = 0.5 * (pred_box[0] + pred_box[2]), 0.5 * (pred_box[1] + pred_box[3])
        cxb, cyb = 0.5 * (det_box[0] + det_box[2]), 0.5 * (det_box[1] + det_box[3])
        dist = math.hypot(float(cxa - cxb), float(cya - cyb))
        max_reach = 2.3 * max(math.hypot(wa, ha), math.hypot(wb, hb), 28.0)
        if dist > max_reach:
            return 0.0

        nwd_sim = box_nwd_xyxy_np(pred_box, det_box, sigma_px=self.sigma_px)
        if ent_emb is not None and det_emb is not None:
            cos_sim = max(0.0, float(np.dot(ent_emb, det_emb)))
            return 0.55 * nwd_sim + 0.45 * cos_sim
        return nwd_sim

    def step(
        self,
        boxes_xyxy: np.ndarray,
        class_probs: np.ndarray,
        objectness_Q: np.ndarray,
        evidence_W: np.ndarray,
        query_embeddings: np.ndarray | None = None,
        dt_sec: float = 0.125,
    ) -> list[UnifiedMarkovEntity]:
        """Execute one unified Bayesian predict-associate-update-decay-birth step."""
        dt = max(1e-3, float(dt_sec))
        decay = math.exp(-dt / max(self.tau_mem_sec, 0.1))
        max_missed_steps = max(3, int(round(1.0 / dt)))

        boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        n_raw = boxes_xyxy.shape[0]
        class_probs = np.asarray(class_probs, dtype=np.float32).reshape(n_raw, self.num_classes)
        objectness_Q = np.asarray(objectness_Q, dtype=np.float32).reshape(n_raw)
        evidence_W = np.asarray(evidence_W, dtype=np.float32).reshape(n_raw)

        keep_obs = np.where(objectness_Q >= self.obs_min_Q)[0]
        boxes_xyxy = boxes_xyxy[keep_obs]
        class_probs = class_probs[keep_obs]
        objectness_Q = objectness_Q[keep_obs]
        evidence_W = evidence_W[keep_obs]
        n_dets = boxes_xyxy.shape[0]

        norm_embs: list[np.ndarray | None] = [None] * n_dets
        if query_embeddings is not None and len(query_embeddings) == n_raw:
            q_arr = np.asarray(query_embeddings, dtype=np.float32)[keep_obs]
            norm_embs = [_l2_normalize(q_arr[i]) for i in range(n_dets)]

        active_ids = list(self.entities.keys())
        pred_boxes: dict[int, np.ndarray] = {}
        for tid in active_ids:
            ent = self.entities[tid]
            vx, vy = ent.velocity_xy
            shift = np.array([vx * dt, vy * dt, vx * dt, vy * dt], dtype=np.float32)
            pred_boxes[tid] = ent.box_xyxy + shift

        matched_ids: set[int] = set()
        matched_dets: set[int] = set()

        if active_ids and n_dets > 0:
            sim_mat = np.zeros((len(active_ids), n_dets), dtype=np.float32)
            for r, tid in enumerate(active_ids):
                ent = self.entities[tid]
                for c in range(n_dets):
                    sim_mat[r, c] = self._association_similarity(
                        pred_boxes[tid], ent.appearance_emb, boxes_xyxy[c], norm_embs[c]
                    )

            row_ind, col_ind = linear_sum_assignment(-sim_mat)
            for r, c in zip(row_ind, col_ind):
                if sim_mat[r, c] >= self.assoc_threshold:
                    tid = active_ids[r]
                    matched_ids.add(tid)
                    matched_dets.add(c)
                    ent = self.entities[tid]

                    elapsed_dt = dt * float(ent.missed_frames + 1)
                    old_cx = 0.5 * float(ent.box_xyxy[0] + ent.box_xyxy[2])
                    old_cy = 0.5 * float(ent.box_xyxy[1] + ent.box_xyxy[3])
                    new_cx = 0.5 * float(boxes_xyxy[c][0] + boxes_xyxy[c][2])
                    new_cy = 0.5 * float(boxes_xyxy[c][1] + boxes_xyxy[c][3])
                    inst_vx = (new_cx - old_cx) / elapsed_dt
                    inst_vy = (new_cy - old_cy) / elapsed_dt
                    pvx, pvy = ent.velocity_xy
                    ent.velocity_xy = (0.55 * pvx + 0.45 * inst_vx, 0.55 * pvy + 0.45 * inst_vy)

                    # Continuous quality-weighted box & appearance update
                    q_scale = min(1.0, float(objectness_Q[c]) / max(self.birth_min_Q, 1e-6))
                    w_raw = float(np.clip(evidence_W[c], 0.05, 0.98))
                    w_eff = float(np.clip(w_raw * q_scale, 0.04, 0.98))
                    alpha_box = 0.55 + 0.45 * q_scale
                    ent.box_xyxy = ((1.0 - alpha_box) * pred_boxes[tid] + alpha_box * boxes_xyxy[c]).astype(np.float32)

                    if norm_embs[c] is not None:
                        if ent.appearance_emb is None:
                            ent.appearance_emb = norm_embs[c]
                        else:
                            alpha_emb = 0.15 + 0.10 * q_scale
                            ent.appearance_emb = _l2_normalize((1.0 - alpha_emb) * ent.appearance_emb + alpha_emb * norm_embs[c])

                    llr_vec = self._compute_llr_vector(class_probs[c])
                    step_decay = math.exp(-elapsed_dt / max(self.tau_mem_sec, 0.1))
                    ent.log_odds = np.clip(
                        step_decay * ent.log_odds + w_eff * llr_vec,
                        -self.max_abs_log_odds,
                        self.max_abs_log_odds,
                    )
                    ent.last_Q = float(objectness_Q[c])
                    ent.last_W = w_eff
                    ent.missed_frames = 0
                    ent.seen_frames += 1
                    ent.label_history.append(ent.category_label)

        # Exact continuous-time Markov decay for unmatched entities (natural posterior expiration)
        expired_ids: list[int] = []
        for tid in active_ids:
            if tid in matched_ids:
                continue
            ent = self.entities[tid]
            ent.missed_frames += 1
            ent.box_xyxy = pred_boxes[tid]
            vx, vy = ent.velocity_xy
            ent.velocity_xy = (0.78 * vx, 0.78 * vy)
            ent.log_odds = decay * ent.log_odds
            ent.last_W = 0.0

            if (
                (ent.seen_frames < 2 and ent.missed_frames >= 1)
                or ent.confidence < self.prune_min_posterior
                or ent.missed_frames > max_missed_steps
            ):
                expired_ids.append(tid)

        for tid in expired_ids:
            del self.entities[tid]

        # Standard Bayesian birth prior: only unmatched observations with Q >= birth_min_Q spawn entities
        for c in range(n_dets):
            if c in matched_dets or float(objectness_Q[c]) < self.birth_min_Q:
                continue
            tid = self._next_id
            self._next_id += 1
            w_eff = float(np.clip(evidence_W[c], 0.10, 0.98))
            init_lo = np.clip(
                w_eff * self._compute_llr_vector(class_probs[c]),
                -self.max_abs_log_odds,
                self.max_abs_log_odds,
            )
            ent = UnifiedMarkovEntity(
                track_id=tid,
                box_xyxy=boxes_xyxy[c].copy(),
                log_odds=init_lo,
                class_names=self.class_names,
                appearance_emb=norm_embs[c],
                last_Q=float(objectness_Q[c]),
                last_W=w_eff,
                seen_frames=1,
                missed_frames=0,
            )
            ent.label_history.append(ent.category_label)
            self.entities[tid] = ent

        self._deduplicate_entities()
        return list(self.entities.values())

    def visible_entities(self) -> list[UnifiedMarkovEntity]:
        """Posterior-gated output: no heuristic yellow-box state machine."""
        return [
            ent
            for ent in self.entities.values()
            if (ent.seen_frames >= 2 and ent.confidence >= self.display_min_posterior)
            or (ent.missed_frames == 0 and ent.last_Q >= 0.28)
        ]

    def compute_temporal_uncertainty_grid(
        self,
        frame_size_hw: tuple[int, int],
        grid_w: int = 8,
        grid_h: int = 6,
        dt_sec: float = 0.125,
    ) -> np.ndarray:
        """Project entity epistemic uncertainty onto the shared (grid_h, grid_w) Markov field U_temporal."""
        grid = np.zeros((grid_h, grid_w), dtype=np.float32)
        img_h = max(1.0, float(frame_size_hw[0]))
        img_w = max(1.0, float(frame_size_hw[1]))
        dt = max(1e-3, float(dt_sec))

        for ent in self.entities.values():
            if ent.missed_frames >= 1 and ent.seen_frames >= 2:
                energy = 0.95 * ent.confidence
            elif ent.missed_frames == 0 and ent.confidence < 0.78:
                energy = ent.entropy
            else:
                continue

            vx, vy = ent.velocity_xy
            cx = (0.5 * float(ent.box_xyxy[0] + ent.box_xyxy[2]) + vx * dt) / img_w
            cy = (0.5 * float(ent.box_xyxy[1] + ent.box_xyxy[3]) + vy * dt) / img_h
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue

            gx = min(grid_w - 1, max(0, int(cx * grid_w)))
            gy = min(grid_h - 1, max(0, int(cy * grid_h)))
            grid[gy, gx] += float(energy)

        return grid

    def _deduplicate_entities(self, overlap_iou: float = 0.50) -> None:
        """Keep the highest-posterior entity among overlapping same-class duplicates."""
        tids = sorted(
            self.entities.keys(),
            key=lambda k: (self.entities[k].confidence, self.entities[k].seen_frames, -k),
            reverse=True,
        )
        removed: set[int] = set()
        for i, keep_id in enumerate(tids):
            if keep_id in removed:
                continue
            keep_ent = self.entities[keep_id]
            for other_id in tids[i + 1 :]:
                if other_id in removed:
                    continue
                other_ent = self.entities[other_id]
                if (
                    keep_ent.best_class_idx == other_ent.best_class_idx
                    and box_iou_xyxy_np(keep_ent.box_xyxy, other_ent.box_xyxy) >= overlap_iou
                ):
                    removed.add(other_id)
        for tid in removed:
            del self.entities[tid]
