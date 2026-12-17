"""Route 2 (Part B): POMDP Active Vision Router over {Accept, Active Zoom-in, VLM Verify}.

Computes the exact Expected Information Gain (EIG) of each observation action under the
current HMM belief b_t and Route 3 observability V_t:
    a_t* = argmax_{a in A} [ lambda * EIG(b_t, a; V_t, area_t) - c(a) ]

Replaces brute-force full-image 25-tile slicing with targeted, information-theoretic
ROI Zoom-in (for small uncertain objects) and selective VLM verification (for heavily
occluded or fine-grained ambiguous objects).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np


class ActionType(str, Enum):
    ACCEPT = "accept"
    ACTIVE_ZOOM_IN = "active_zoom_in"
    VLM_VERIFY = "vlm_verify"


@dataclass
class RoutingDecision:
    action: ActionType
    expected_utility: float
    eig_by_action: dict[ActionType, float]
    utility_by_action: dict[ActionType, float]
    belief_entropy: float
    reason: str


def _binary_entropy(p: float, eps: float = 1e-9) -> float:
    p_c = min(max(p, eps), 1.0 - eps)
    return -(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c))


class POMDPActiveRouter:
    """Belief-space POMDP policy deciding between Accept, Local ROI Zoom-in, and VLM Verify."""

    def __init__(
        self,
        cost_accept: float = 0.0,
        cost_zoom_in: float = 0.12,
        cost_vlm_verify: float = 0.35,
        eig_weight: float = 1.0,
        zoom_expected_observability: float = 0.85,
        vlm_expected_observability: float = 0.95,
        small_area_threshold: float = 0.015,
        zoom_crop_scale: float = 2.2,
        zoom_min_size_px: int = 160,
    ) -> None:
        self.costs = {
            ActionType.ACCEPT: float(cost_accept),
            ActionType.ACTIVE_ZOOM_IN: float(cost_zoom_in),
            ActionType.VLM_VERIFY: float(cost_vlm_verify),
        }
        self.eig_weight = float(eig_weight)
        self.zoom_expected_observability = float(zoom_expected_observability)
        self.vlm_expected_observability = float(vlm_expected_observability)
        self.small_area_threshold = float(small_area_threshold)
        self.zoom_crop_scale = float(zoom_crop_scale)
        self.zoom_min_size_px = int(zoom_min_size_px)

    @staticmethod
    def expected_information_gain_binary_channel(belief_present: float, effective_visibility: float) -> float:
        """Exact EIG = H(b) - E_{o in {0, 1}}[H(b' | o)] for a binary symmetric channel of quality q.

        With effective visibility v in [0, 1], the channel accuracy is q = 0.5 + 0.5 * v in [0.5, 1.0].
        """
        b = min(max(belief_present, 1e-6), 1.0 - 1e-6)
        v = min(max(effective_visibility, 0.0), 1.0)
        if v <= 1e-6:
            return 0.0

        h_prior = _binary_entropy(b)
        q = 0.5 + 0.5 * v  # P(O=s | S=s)

        # Marginal probability of observing o=1 and o=0
        p_o1 = b * q + (1.0 - b) * (1.0 - q)
        p_o0 = 1.0 - p_o1

        # Posterior P(S=1 | o=1) and P(S=1 | o=0)
        post_given_o1 = (b * q) / max(p_o1, 1e-12)
        post_given_o0 = (b * (1.0 - q)) / max(p_o0, 1e-12)

        expected_post_h = p_o1 * _binary_entropy(post_given_o1) + p_o0 * _binary_entropy(post_given_o0)
        return max(0.0, h_prior - expected_post_h)

    def decide(
        self,
        belief_present: float,
        observability: float,
        norm_box_area: float,
    ) -> RoutingDecision:
        """Select optimal action a_t* maximizing lambda * EIG - c(a)."""
        h_cur = _binary_entropy(belief_present)

        # Effective information quality of Zoom-in depends strongly on whether target is small:
        # zooming into a tiny distant target restores resolution dramatically, whereas zooming
        # into an already-large occluded target yields limited additional resolution gain.
        if norm_box_area <= self.small_area_threshold:
            zoom_v_eff = self.zoom_expected_observability
        else:
            # Smoothly decay zoom effectiveness for already-large boxes (occlusion/semantic ambiguity)
            scale_factor = max(0.25, math.sqrt(self.small_area_threshold / max(norm_box_area, 1e-6)))
            zoom_v_eff = max(0.0, (self.zoom_expected_observability - observability) * scale_factor)

        # VLM verification excels when the target is already large enough to inspect semantically
        # or when observability remains very low due to occlusion/confusing clothing.
        vlm_v_eff = self.vlm_expected_observability

        eig_map = {
            ActionType.ACCEPT: 0.0,
            ActionType.ACTIVE_ZOOM_IN: self.expected_information_gain_binary_channel(belief_present, zoom_v_eff),
            ActionType.VLM_VERIFY: self.expected_information_gain_binary_channel(belief_present, vlm_v_eff),
        }

        utility_map = {
            act: self.eig_weight * eig_map[act] - self.costs[act]
            for act in ActionType
        }

        best_action = max(utility_map.keys(), key=lambda a: utility_map[a])
        best_utility = utility_map[best_action]

        if best_action == ActionType.ACCEPT:
            reason = f"Low belief entropy ({h_cur:.3f}) or EIG below action cost; accept directly."
        elif best_action == ActionType.ACTIVE_ZOOM_IN:
            reason = (
                f"Uncertain small target (H={h_cur:.3f}, area={norm_box_area:.4f}, V={observability:.2f}); "
                f"trigger local ROI zoom-in (EIG={eig_map[best_action]:.3f})."
            )
        else:
            reason = (
                f"High-entropy occluded/ambiguous target (H={h_cur:.3f}, area={norm_box_area:.4f}, V={observability:.2f}); "
                f"route to VLM verification (EIG={eig_map[best_action]:.3f})."
            )

        return RoutingDecision(
            action=best_action,
            expected_utility=best_utility,
            eig_by_action=eig_map,
            utility_by_action=utility_map,
            belief_entropy=h_cur,
            reason=reason,
        )

    def compute_zoom_crop_box(
        self,
        box_xyxy: np.ndarray | tuple[float, float, float, float],
        image_width: int,
        image_height: int,
    ) -> tuple[int, int, int, int]:
        """Expand a detection box into a clamped pixel ROI crop (x1, y1, x2, y2) for local re-detection."""
        x1, y1, x2, y2 = map(float, box_xyxy)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)

        crop_w = max(bw * self.zoom_crop_scale, float(self.zoom_min_size_px))
        crop_h = max(bh * self.zoom_crop_scale, float(self.zoom_min_size_px))

        nx1 = int(max(0, math.floor(cx - 0.5 * crop_w)))
        ny1 = int(max(0, math.floor(cy - 0.5 * crop_h)))
        nx2 = int(min(image_width, math.ceil(cx + 0.5 * crop_w)))
        ny2 = int(min(image_height, math.ceil(cy + 0.5 * crop_h)))
        return nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)
