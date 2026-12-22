"""Step 3: 2D Coupled Latent-State HMM — Continuous-Time Markov Chain (CTMC) Video Filter.

Couples the exact same 3-state latent ontology from the depth Neural-HMM:
    s_0 : Absent / Background
    s_1 : Occluded / Transient  (feeds back into the shared 8x6 s1-POMDP Macro-ROI grid!)
    s_2 : Visible / Converged Object

across arbitrary frame rates via the physical CTMC matrix exponential:
    A(dt) = exp(Q * dt)
where ``Q`` is a 3x3 rate generator matrix (row sums == 0, off-diagonals >= 0).
Zero heuristic yellow HOLD state machines, zero domain-specific label renaming.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from src.markov_temporal.universal_tracker import (
    _l2_normalize,
    _logit,
    _sigmoid,
    box_iou_xyxy_np,
    box_nwd_xyxy_np,
)


@dataclass
class CTMCHMMConfig:
    """Physical rate generator Q and Bayesian filtering parameters for (s0=Absent, s1=Occluded, s2=Visible)."""

    # Off-diagonal transition rates (events per physical second)
    q01: float = 0.05  # Absent -> Transient (spontaneous re-appearance)
    q02: float = 0.01  # Absent -> Visible
    q10: float = 0.85  # Occluded -> Absent (leaves scene)
    q12: float = 1.10  # Occluded -> Visible (re-emerges)
    q20: float = 0.15  # Visible -> Absent
    q21: float = 0.45  # Visible -> Occluded

    birth_min_Q: float = 0.26
    birth_min_W: float = 0.55
    obs_min_Q: float = 0.15
    prune_absent_prob: float = 0.62
    display_min_presence: float = 0.50
    display_min_score: float = 0.22
    assoc_threshold: float = 0.36
    tau_cls_sec: float = 2.0
    focal_prior_threshold: float = 0.20
    llr_temperature: float = 0.42
    max_abs_log_odds: float = 5.5
    sigma_px: float = 14.0

    def generator_matrix(self) -> np.ndarray:
        """Build 3x3 CTMC rate generator Q with exact zero row sums."""
        return np.array(
            [
                [-(self.q01 + self.q02), self.q01, self.q02],
                [self.q10, -(self.q10 + self.q12), self.q12],
                [self.q20, self.q21, -(self.q20 + self.q21)],
            ],
            dtype=np.float64,
        )


@dataclass
class CTMCHMMEntity:
    """Persistent latent entity tracked by the 3-state CTMC video HMM."""

    track_id: int
    box_xyxy: np.ndarray
    state_belief: np.ndarray         # (3,) posterior [P(s0), P(s1), P(s2)]
    class_log_odds: np.ndarray       # (C,) accumulated open-vocab log-odds
    class_names: list[str]
    appearance_emb: np.ndarray | None = None
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    seen_frames: int = 1
    missed_frames: int = 0
    last_Q: float = 0.5
    last_W: float = 0.5
    ema_score: float = 0.5
    label_history: list[str] = field(default_factory=list)

    @property
    def best_class_idx(self) -> int:
        return int(np.argmax(self.class_log_odds))

    @property
    def category_label(self) -> str:
        """Verbatim open-vocabulary prompt label (never renamed)."""
        return self.class_names[self.best_class_idx]

    @property
    def absent_prob(self) -> float:
        return float(self.state_belief[0])

    @property
    def occluded_prob(self) -> float:
        return float(self.state_belief[1])

    @property
    def visible_prob(self) -> float:
        return float(self.state_belief[2])

    @property
    def presence_prob(self) -> float:
        return float(1.0 - self.state_belief[0])

    @property
    def display_score(self) -> float:
        """Calibrated 0.XX detection confidence comparable to baseline (never saturates to fake 100%)."""
        return float(np.clip(self.ema_score * (0.30 + 0.70 * self.visible_prob), 0.0, 0.99))

    @property
    def class_confidence(self) -> float:
        best_idx = self.best_class_idx
        top_lo = float(self.class_log_odds[best_idx])
        if len(self.class_log_odds) >= 2:
            others = np.delete(self.class_log_odds, best_idx)
            margin = top_lo - float(np.max(others))
            return _sigmoid(0.55 * top_lo + 0.45 * margin)
        return _sigmoid(top_lo)


class CTMCHMMVideoTracker:
    """Exact matrix-exponential CTMC 3-state video HMM coupled to Neural-HMM s1-POMDP."""

    def __init__(self, class_names: Sequence[str], config: CTMCHMMConfig | None = None) -> None:
        if len(class_names) == 0:
            raise ValueError("class_names must contain at least one open-vocabulary prompt.")
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.config = config or CTMCHMMConfig()
        self.Q = self.config.generator_matrix()
        self.prior_logit = _logit(self.config.focal_prior_threshold)

        self._next_id = 1
        self.entities: dict[int, CTMCHMMEntity] = {}

    def reset(self) -> None:
        self._next_id = 1
        self.entities.clear()

    def transition_matrix(self, dt_sec: float) -> np.ndarray:
        """Compute exact row-stochastic CTMC transition matrix A(dt) = exp(Q * dt)."""
        dt = max(0.0, float(dt_sec))
        A = np.asarray(expm(self.Q * dt), dtype=np.float64)
        A = np.clip(A, 0.0, 1.0)
        row_sums = np.maximum(A.sum(axis=-1, keepdims=True), 1e-12)
        return A / row_sums

    def _compute_llr_vector(self, class_probs: np.ndarray) -> np.ndarray:
        llr = np.empty((self.num_classes,), dtype=np.float64)
        for c in range(self.num_classes):
            raw_l = (_logit(float(class_probs[c])) - self.prior_logit) / self.config.llr_temperature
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

        if min(wa * ha, wb * hb) / max(wa * ha, wb * hb, 1e-6) < 0.22:
            return 0.0

        cxa, cya = 0.5 * (pred_box[0] + pred_box[2]), 0.5 * (pred_box[1] + pred_box[3])
        cxb, cyb = 0.5 * (det_box[0] + det_box[2]), 0.5 * (det_box[1] + det_box[3])
        if math.hypot(float(cxa - cxb), float(cya - cyb)) > 2.3 * max(math.hypot(wa, ha), math.hypot(wb, hb), 28.0):
            return 0.0

        nwd_sim = box_nwd_xyxy_np(pred_box, det_box, sigma_px=self.config.sigma_px)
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
    ) -> list[CTMCHMMEntity]:
        dt = max(1e-3, float(dt_sec))
        A_dt = self.transition_matrix(dt)
        cls_decay = math.exp(-dt / max(self.config.tau_cls_sec, 0.1))

        boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        n_raw = boxes_xyxy.shape[0]
        class_probs = np.asarray(class_probs, dtype=np.float32).reshape(n_raw, self.num_classes)
        objectness_Q = np.asarray(objectness_Q, dtype=np.float32).reshape(n_raw)
        evidence_W = np.asarray(evidence_W, dtype=np.float32).reshape(n_raw)

        keep = np.where(objectness_Q >= self.config.obs_min_Q)[0]
        boxes_xyxy = boxes_xyxy[keep]
        class_probs = class_probs[keep]
        objectness_Q = objectness_Q[keep]
        evidence_W = evidence_W[keep]
        n_dets = boxes_xyxy.shape[0]

        norm_embs: list[np.ndarray | None] = [None] * n_dets
        if query_embeddings is not None and len(query_embeddings) == n_raw:
            q_arr = np.asarray(query_embeddings, dtype=np.float32)[keep]
            norm_embs = [_l2_normalize(q_arr[i]) for i in range(n_dets)]

        active_ids = list(self.entities.keys())
        pred_boxes: dict[int, np.ndarray] = {}
        pred_beliefs: dict[int, np.ndarray] = {}
        for tid in active_ids:
            ent = self.entities[tid]
            vx, vy = ent.velocity_xy
            pred_boxes[tid] = ent.box_xyxy + np.array([vx * dt, vy * dt, vx * dt, vy * dt], dtype=np.float32)
            pred_beliefs[tid] = ent.state_belief @ A_dt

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
                if sim_mat[r, c] >= self.config.assoc_threshold:
                    tid = active_ids[r]
                    matched_ids.add(tid)
                    matched_dets.add(c)
                    ent = self.entities[tid]

                    elapsed_dt = dt * float(ent.missed_frames + 1)
                    old_cx = 0.5 * float(ent.box_xyxy[0] + ent.box_xyxy[2])
                    old_cy = 0.5 * float(ent.box_xyxy[1] + ent.box_xyxy[3])
                    new_cx = 0.5 * float(boxes_xyxy[c][0] + boxes_xyxy[c][2])
                    new_cy = 0.5 * float(boxes_xyxy[c][1] + boxes_xyxy[c][3])
                    pvx, pvy = ent.velocity_xy
                    ent.velocity_xy = (
                        0.55 * pvx + 0.45 * (new_cx - old_cx) / elapsed_dt,
                        0.55 * pvy + 0.45 * (new_cy - old_cy) / elapsed_dt,
                    )

                    q_scale = min(1.0, float(objectness_Q[c]) / max(self.config.birth_min_Q, 1e-6))
                    w_val = float(np.clip(evidence_W[c], 0.05, 0.98))
                    w_eff = float(np.clip(w_val * q_scale, 0.04, 0.98))
                    alpha_box = 0.55 + 0.45 * q_scale
                    ent.box_xyxy = ((1.0 - alpha_box) * pred_boxes[tid] + alpha_box * boxes_xyxy[c]).astype(np.float32)

                    if norm_embs[c] is not None:
                        if ent.appearance_emb is None:
                            ent.appearance_emb = norm_embs[c]
                        else:
                            alpha_e = 0.15 + 0.10 * q_scale
                            ent.appearance_emb = _l2_normalize((1.0 - alpha_e) * ent.appearance_emb + alpha_e * norm_embs[c])

                    # Quality-dependent Bayesian detection emission likelihood P(o | s0, s1, s2)
                    q_val = float(np.clip(objectness_Q[c], 0.05, 0.95))
                    p_o_s0 = float(np.clip(1.0 - 1.35 * q_val, 0.12, 0.88))
                    p_o_s1 = float(np.clip(0.35 + 0.35 * (1.0 - w_eff), 0.25, 0.70))
                    p_o_s2 = float(np.clip(0.20 + 0.80 * math.sqrt(q_val * w_eff), 0.20, 0.96))
                    emit = np.array([p_o_s0, p_o_s1, p_o_s2], dtype=np.float64)
                    post = pred_beliefs[tid] * emit
                    ent.state_belief = post / max(float(post.sum()), 1e-12)

                    step_decay = math.exp(-elapsed_dt / max(self.config.tau_cls_sec, 0.1))
                    ent.class_log_odds = np.clip(
                        step_decay * ent.class_log_odds + w_eff * self._compute_llr_vector(class_probs[c]),
                        -self.config.max_abs_log_odds,
                        self.config.max_abs_log_odds,
                    )
                    ent.last_Q = float(objectness_Q[c])
                    ent.last_W = w_eff
                    ent.ema_score = 0.60 * ent.ema_score + 0.40 * float(objectness_Q[c])
                    ent.missed_frames = 0
                    ent.seen_frames += 1
                    ent.label_history.append(ent.category_label)

        # Bayesian non-detection emission update P(empty | s0, s1, s2)
        emit_empty = np.array([0.92, 0.55, 0.08], dtype=np.float64)
        pruned: list[int] = []
        for tid in active_ids:
            if tid in matched_ids:
                continue
            ent = self.entities[tid]
            ent.missed_frames += 1
            ent.box_xyxy = pred_boxes[tid]
            vx, vy = ent.velocity_xy
            ent.velocity_xy = (0.78 * vx, 0.78 * vy)

            post = pred_beliefs[tid] * emit_empty
            ent.state_belief = post / max(float(post.sum()), 1e-12)
            ent.class_log_odds = cls_decay * ent.class_log_odds
            ent.ema_score *= 0.90
            ent.last_W = 0.0

            if (ent.seen_frames < 2 and ent.missed_frames >= 1) or ent.absent_prob > self.config.prune_absent_prob:
                pruned.append(tid)

        for tid in pruned:
            del self.entities[tid]

        # Standard Bayesian birth from unmatched high-Q & high-W detections
        for c in range(n_dets):
            if (
                c in matched_dets
                or float(objectness_Q[c]) < self.config.birth_min_Q
                or float(evidence_W[c]) < self.config.birth_min_W
            ):
                continue
            tid = self._next_id
            self._next_id += 1
            w_eff = float(np.clip(evidence_W[c], 0.10, 0.98))
            init_lo = np.clip(
                w_eff * self._compute_llr_vector(class_probs[c]),
                -self.config.max_abs_log_odds,
                self.config.max_abs_log_odds,
            )
            ent = CTMCHMMEntity(
                track_id=tid,
                box_xyxy=boxes_xyxy[c].copy(),
                state_belief=np.array([0.10, 0.30, 0.60], dtype=np.float64),
                class_log_odds=init_lo,
                class_names=self.class_names,
                appearance_emb=norm_embs[c],
                last_Q=float(objectness_Q[c]),
                last_W=w_eff,
                ema_score=float(objectness_Q[c]),
                seen_frames=1,
                missed_frames=0,
            )
            ent.label_history.append(ent.category_label)
            self.entities[tid] = ent

        self._deduplicate_entities()
        return list(self.entities.values())

    def visible_entities(self) -> list[CTMCHMMEntity]:
        return [
            ent
            for ent in self.entities.values()
            if (
                ent.seen_frames >= 2
                and ent.presence_prob >= self.config.display_min_presence
                and ent.ema_score >= self.config.display_min_score
            )
            or (
                ent.missed_frames == 0
                and ent.last_Q >= max(self.config.birth_min_Q, 0.28)
                and ent.last_W >= self.config.birth_min_W
            )
        ]

    def get_occluded_s1_grid(
        self,
        frame_size_hw: tuple[int, int],
        grid_w: int = 8,
        grid_h: int = 6,
        dt_sec: float = 0.125,
    ) -> np.ndarray:
        """Project CTMC occluded/transient belief P(s1) onto the shared (6, 8) POMDP Macro-ROI grid."""
        grid = np.zeros((grid_h, grid_w), dtype=np.float32)
        img_h = max(1.0, float(frame_size_hw[0]))
        img_w = max(1.0, float(frame_size_hw[1]))
        dt = max(1e-3, float(dt_sec))

        for ent in self.entities.values():
            if ent.occluded_prob < 0.22:
                continue
            vx, vy = ent.velocity_xy
            cx = (0.5 * float(ent.box_xyxy[0] + ent.box_xyxy[2]) + vx * dt) / img_w
            cy = (0.5 * float(ent.box_xyxy[1] + ent.box_xyxy[3]) + vy * dt) / img_h
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue
            gx = min(grid_w - 1, max(0, int(cx * grid_w)))
            gy = min(grid_h - 1, max(0, int(cy * grid_h)))
            grid[gy, gx] += float(ent.occluded_prob)
        return grid

    def _deduplicate_entities(self, overlap_iou: float = 0.40, containment_thr: float = 0.75) -> None:
        tids = sorted(
            self.entities.keys(),
            key=lambda k: (self.entities[k].ema_score * self.entities[k].presence_prob, self.entities[k].seen_frames, -k),
            reverse=True,
        )
        removed: set[int] = set()
        for i, keep_id in enumerate(tids):
            if keep_id in removed:
                continue
            keep_ent = self.entities[keep_id]
            ka = keep_ent.box_xyxy
            area_k = max(0.0, float(ka[2] - ka[0])) * max(0.0, float(ka[3] - ka[1]))
            for other_id in tids[i + 1 :]:
                if other_id in removed:
                    continue
                other_ent = self.entities[other_id]
                if keep_ent.best_class_idx != other_ent.best_class_idx:
                    continue
                ob = other_ent.box_xyxy
                iou = box_iou_xyxy_np(ka, ob)
                x1, y1 = max(float(ka[0]), float(ob[0])), max(float(ka[1]), float(ob[1]))
                x2, y2 = min(float(ka[2]), float(ob[2])), min(float(ka[3]), float(ob[3]))
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                area_o = max(0.0, float(ob[2] - ob[0])) * max(0.0, float(ob[3] - ob[1]))
                containment = inter / max(min(area_k, area_o), 1e-9)
                if iou >= overlap_iou or containment >= containment_thr:
                    removed.add(other_id)
        for tid in removed:
            del self.entities[tid]
