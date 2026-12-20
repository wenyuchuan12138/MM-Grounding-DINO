"""Route 2: Visibility-Conditioned HMM for occlusion-robust temporal belief filtering.

Implements the exact visibility-modulated observation channel:
    P(O_t | S_t, V_t) = V_t * P_det(O_t | S_t) + (1 - V_t) * (1 / |S|)
where V_t in (0, 1) is the principled Markov Convergence Observability output by Route 3.

When V_t -> 0 (heavy occlusion, backview, or distant blur), P(O_t | S_t, V_t) -> 0.5,
so the Bayesian filter smoothly carries forward the prior belief without corrupting it
with occluded noise, and naturally emits the third state 'Unobservable' when entropy
H(b_t) rises above threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def _binary_entropy_scalar(p: float, eps: float = 1e-9) -> float:
    p_c = min(max(p, eps), 1.0 - eps)
    return -(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c))


def calibrate_focal_score(
    raw_score: float,
    center_threshold: float = 0.30,
    temperature: float = 0.35,
    eps: float = 1e-5,
) -> float:
    """Calibrate Focal-Loss sigmoid score (centered around ~0.30 in Grounding DINO / LLMDet) to [0, 1] centered at 0.5.

    Maps raw_score == center_threshold -> 0.50, raw_score == 0.45 -> ~0.86, raw_score == 0.22 -> ~0.23.
    """
    s = min(max(float(raw_score), eps), 1.0 - eps)
    tau = min(max(float(center_threshold), eps), 1.0 - eps)
    logit_s = math.log(s / (1.0 - s))
    logit_tau = math.log(tau / (1.0 - tau))
    z = max(min((logit_s - logit_tau) / max(float(temperature), 1e-3), 20.0), -20.0)
    return 1.0 / (1.0 + math.exp(-z))


def _box_iou_xyxy_np(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = max(area_a + area_b - inter, 1e-9)
    return inter / union


def _track_association_score_np(a: np.ndarray, b: np.ndarray) -> float:
    """Motion-tolerant association similarity for small head/helmet boxes across sampled frames."""
    iou = _box_iou_xyxy_np(a, b)
    wa = max(1.0, float(a[2] - a[0]))
    ha = max(1.0, float(a[3] - a[1]))
    wb = max(1.0, float(b[2] - b[0]))
    hb = max(1.0, float(b[3] - b[1]))

    area_a = wa * ha
    area_b = wb * hb
    size_ratio = min(area_a, area_b) / max(area_a, area_b, 1e-6)
    if size_ratio < 0.28:
        return iou

    cxa, cya = 0.5 * (float(a[0]) + float(a[2])), 0.5 * (float(a[1]) + float(a[3]))
    cxb, cyb = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
    dist = math.hypot(cxa - cxb, cya - cyb)
    ref_size = max(0.25 * (wa + ha + wb + hb), 16.0)
    if dist > 1.35 * ref_size:
        return iou

    pad = 0.35 * ref_size
    pa = np.array([a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad], dtype=np.float32)
    pb = np.array([b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad], dtype=np.float32)
    return max(iou, 0.85 * _box_iou_xyxy_np(pa, pb))


@dataclass
class TrackBeliefState:
    """Persistent HMM belief state for a single tracked target across video frames."""

    track_id: int
    box_xyxy: np.ndarray                  # (4,) last known pixel or normalized xyxy box
    belief_present: float = 0.5           # P(S_t = Present | O_{1:t}, V_{1:t})
    last_observability: float = 0.5       # Last V_t from Route 3
    last_observation: float = 0.5         # Last O_t detector score
    entropy: float = math.log(2.0)        # Current belief entropy H(b_t)
    state_label: str = "Unobservable"     # "Present" | "Absent" | "Unobservable"
    age_since_seen: int = 0
    total_frames: int = 0
    seen_frames: int = 1
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    zoom_refined: bool = False
    history: list[dict[str, float | str]] = field(default_factory=list)


class VisibilityConditionedHMM:
    """Single-target Visibility-Conditioned binary HMM filter."""

    def __init__(
        self,
        eps_10: float = 0.02,
        eps_01: float = 0.02,
        init_present_prior: float = 0.5,
        min_observability: float = 0.05,
        max_observability: float = 0.99,
        unobservable_entropy_threshold: float = 0.62,
    ) -> None:
        self.eps_10 = float(eps_10)  # P(Present -> Absent)
        self.eps_01 = float(eps_01)  # P(Absent -> Present)
        self.init_present_prior = float(init_present_prior)
        self.min_observability = float(min_observability)
        self.max_observability = float(max_observability)
        self.unobservable_entropy_threshold = float(unobservable_entropy_threshold)

    def predict_step(self, belief_present: float) -> float:
        """Apply Markov temporal transition T to obtain prior P(S_t = 1 | O_{1:t-1})."""
        p_prev_1 = min(max(belief_present, 1e-6), 1.0 - 1e-6)
        p_prev_0 = 1.0 - p_prev_1
        p_pred_1 = p_prev_1 * (1.0 - self.eps_10) + p_prev_0 * self.eps_01
        return min(max(p_pred_1, 1e-6), 1.0 - 1e-6)

    def observation_likelihoods(self, obs_prob: float, observability: float) -> tuple[float, float]:
        """Compute visibility-modulated likelihoods (P(O_t | S=0, V_t), P(O_t | S=1, V_t))."""
        o = min(max(obs_prob, 1e-4), 1.0 - 1e-4)
        v = min(max(observability, self.min_observability), self.max_observability)
        like_present = v * o + (1.0 - v) * 0.5
        like_absent = v * (1.0 - o) + (1.0 - v) * 0.5
        return like_absent, like_present

    def update(
        self,
        prev_belief_present: float,
        obs_prob: float,
        observability: float,
        apply_transition: bool = True,
    ) -> tuple[float, float, str]:
        """Run one Bayesian filter step and return (posterior_present, entropy, tri_state_label).

        Set ``apply_transition=False`` when incorporating a same-frame secondary observation
        (e.g., from POMDP Active Zoom-in or VLM verification on the same frame t).
        """
        prior_1 = self.predict_step(prev_belief_present) if apply_transition else prev_belief_present
        prior_0 = 1.0 - prior_1

        like_0, like_1 = self.observation_likelihoods(obs_prob, observability)
        unnorm_1 = like_1 * prior_1
        unnorm_0 = like_0 * prior_0
        denom = max(unnorm_1 + unnorm_0, 1e-12)
        post_1 = min(max(unnorm_1 / denom, 1e-6), 1.0 - 1e-6)

        ent = _binary_entropy_scalar(post_1)
        label = self.classify_belief(post_1, ent)
        return post_1, ent, label

    def predict_only(self, prev_belief_present: float) -> tuple[float, float, str]:
        """Advance belief through an unobserved/missing frame (equivalent to V_t = 0)."""
        prior_1 = self.predict_step(prev_belief_present)
        ent = _binary_entropy_scalar(prior_1)
        label = self.classify_belief(prior_1, ent)
        return prior_1, ent, label

    def classify_belief(self, belief_present: float, entropy: float | None = None) -> str:
        """Map posterior belief and entropy to tri-state output: Present / Absent / Unobservable."""
        ent = _binary_entropy_scalar(belief_present) if entropy is None else entropy
        if ent >= self.unobservable_entropy_threshold:
            return "Unobservable"
        return "Present" if belief_present >= 0.5 else "Absent"


class MultiTrackHMMManager:
    """Associates per-frame detections to persistent tracks and updates each track's HMM belief."""

    def __init__(
        self,
        hmm: VisibilityConditionedHMM | None = None,
        iou_threshold: float = 0.30,
        max_track_age: int = 15,
    ) -> None:
        self.hmm = hmm or VisibilityConditionedHMM()
        self.iou_threshold = iou_threshold
        self.max_track_age = max_track_age
        self._next_track_id = 1
        self.tracks: dict[int, TrackBeliefState] = {}

    def reset(self) -> None:
        self._next_track_id = 1
        self.tracks.clear()

    def step(
        self,
        boxes_xyxy: np.ndarray,       # (N, 4)
        obs_probs: np.ndarray,        # (N,) O_t in (0, 1)
        observabilities: np.ndarray,  # (N,) V_t in (0, 1)
    ) -> list[TrackBeliefState]:
        """Associate N detections in the current frame and update all active HMM tracks."""
        boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        obs_probs = np.asarray(obs_probs, dtype=np.float32).reshape(-1)
        observabilities = np.asarray(observabilities, dtype=np.float32).reshape(-1)

        active_ids = list(self.tracks.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if active_ids and len(boxes_xyxy) > 0:
            iou_matrix = np.zeros((len(active_ids), len(boxes_xyxy)), dtype=np.float32)
            for r, tid in enumerate(active_ids):
                t_box = self.tracks[tid].box_xyxy
                for c in range(len(boxes_xyxy)):
                    iou_matrix[r, c] = _track_association_score_np(t_box, boxes_xyxy[c])

            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            for r, c in zip(row_ind, col_ind):
                if iou_matrix[r, c] >= self.iou_threshold:
                    tid = active_ids[r]
                    matched_tracks.add(tid)
                    matched_dets.add(c)
                    track = self.tracks[tid]
                    post_1, ent, label = self.hmm.update(
                        track.belief_present,
                        float(obs_probs[c]),
                        float(observabilities[c]),
                        apply_transition=True,
                    )
                    old_cx = 0.5 * float(track.box_xyxy[0] + track.box_xyxy[2])
                    old_cy = 0.5 * float(track.box_xyxy[1] + track.box_xyxy[3])
                    new_cx = 0.5 * float(boxes_xyxy[c][0] + boxes_xyxy[c][2])
                    new_cy = 0.5 * float(boxes_xyxy[c][1] + boxes_xyxy[c][3])
                    dt = max(1, track.age_since_seen + 1)
                    inst_vx = (new_cx - old_cx) / float(dt)
                    inst_vy = (new_cy - old_cy) / float(dt)
                    prev_vx, prev_vy = track.velocity_xy
                    track.velocity_xy = (0.5 * prev_vx + 0.5 * inst_vx, 0.5 * prev_vy + 0.5 * inst_vy)

                    track.box_xyxy = boxes_xyxy[c].copy()
                    track.belief_present = post_1
                    track.last_observation = float(obs_probs[c])
                    track.last_observability = float(observabilities[c])
                    track.entropy = ent
                    track.state_label = label
                    track.age_since_seen = 0
                    track.total_frames += 1
                    track.seen_frames += 1
                    track.zoom_refined = False
                    track.history.append({
                        "obs": float(obs_probs[c]),
                        "vis": float(observabilities[c]),
                        "belief": post_1,
                        "entropy": ent,
                        "label": label,
                    })

        # Unmatched existing tracks: advance via predict_only + damped constant-velocity coasting
        stale_ids: list[int] = []
        for tid in active_ids:
            if tid in matched_tracks:
                continue
            track = self.tracks[tid]
            track.age_since_seen += 1
            # Drop unconfirmed 1-frame blips faster so transient noise never lingers
            effective_max_age = 1 if track.seen_frames < 2 else self.max_track_age
            if track.age_since_seen > effective_max_age:
                stale_ids.append(tid)
                continue
            vx, vy = track.velocity_xy
            track.box_xyxy = track.box_xyxy + np.array([vx, vy, vx, vy], dtype=np.float32)
            track.velocity_xy = (0.75 * vx, 0.75 * vy)
            post_1, ent, label = self.hmm.predict_only(track.belief_present)
            track.belief_present = post_1
            track.last_observability = 0.0
            track.entropy = ent
            track.state_label = label
            track.total_frames += 1
            track.zoom_refined = False
            track.history.append({
                "obs": float("nan"),
                "vis": 0.0,
                "belief": post_1,
                "entropy": ent,
                "label": label,
            })

        for tid in stale_ids:
            del self.tracks[tid]

        # Create new tracks for unmatched detections
        for c in range(len(boxes_xyxy)):
            if c in matched_dets:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            post_1, ent, label = self.hmm.update(
                self.hmm.init_present_prior,
                float(obs_probs[c]),
                float(observabilities[c]),
                apply_transition=False,
            )
            track = TrackBeliefState(
                track_id=tid,
                box_xyxy=boxes_xyxy[c].copy(),
                belief_present=post_1,
                last_observability=float(observabilities[c]),
                last_observation=float(obs_probs[c]),
                entropy=ent,
                state_label=label,
                age_since_seen=0,
                total_frames=1,
                seen_frames=1,
                history=[{
                    "obs": float(obs_probs[c]),
                    "vis": float(observabilities[c]),
                    "belief": post_1,
                    "entropy": ent,
                    "label": label,
                }],
            )
            self.tracks[tid] = track

        # Deduplicate overlapping tracks (e.g. if a coasting occluded track overlaps a newly re-detected track)
        self._deduplicate_overlapping_tracks()
        return list(self.tracks.values())

    def _deduplicate_overlapping_tracks(self, overlap_iou: float = 0.45) -> None:
        """Merge duplicate tracks overlapping on the same physical head, keeping the more established track."""
        tids = sorted(
            self.tracks.keys(),
            key=lambda k: (self.tracks[k].age_since_seen == 0, self.tracks[k].seen_frames, -k),
            reverse=True,
        )
        removed: set[int] = set()
        for i, tid_keep in enumerate(tids):
            if tid_keep in removed:
                continue
            box_keep = self.tracks[tid_keep].box_xyxy
            for tid_other in tids[i + 1 :]:
                if tid_other in removed:
                    continue
                if _box_iou_xyxy_np(box_keep, self.tracks[tid_other].box_xyxy) >= overlap_iou:
                    removed.add(tid_other)
        for tid in removed:
            del self.tracks[tid]

    def incorporate_secondary_observation(
        self,
        track_id: int,
        obs_prob: float,
        observability: float,
    ) -> TrackBeliefState:
        """Fuse a same-frame Active Zoom-in or VLM verification observation into an existing track."""
        track = self.tracks[track_id]
        post_1, ent, label = self.hmm.update(
            track.belief_present,
            obs_prob,
            observability,
            apply_transition=False,
        )
        track.belief_present = post_1
        track.last_observation = float(obs_prob)
        track.last_observability = float(observability)
        track.entropy = ent
        track.state_label = label
        if track.history:
            track.history[-1]["belief_refined"] = post_1
            track.history[-1]["entropy_refined"] = ent
            track.history[-1]["label_refined"] = label
        return track
