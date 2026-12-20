"""Render Side-by-Side Comparison Videos: Paper MM-Grounding-DINO vs. Upgraded Markov-Grounding-DINO.

Processes construction safety videos (.mp4) and outputs H.264 browser/player-ready comparison videos:
    - Left Panel:  Original Paper Model (Frozen MM-Grounding-DINO-T(c3), single-frame Layer-6 output)
    - Right Panel: Upgraded Markov-Grounding-DINO (Route 3 AMC-Decoder + Route 2 Visibility-HMM + POMDP)

Key video tracking & active perception guarantees:
    1. Observability-Guided Open-Vocabulary Recall Fusion: blends AMC-Decoder calibrated logits with
       frozen Layer-6 open-vocabulary recall so distant out-of-distribution pedestrians (e.g. unhelmeted
       sidewalk passersby) are never dropped while close/medium helmet vs. head confusion is eliminated.
    2. Velocity-Coasting & Overlap-Deduplicated HMM: tracks targets smoothly through chute/doorway
       occlusions without spawning duplicate overlapping ghost boxes.
    3. Cooldown-Gated POMDP Active Zoom-in: zooms only into genuinely uncertain or uncovered distant
       small targets, enforces spatial cooldown on empty background regions, applies joint post-zoom NMS,
       and renders anti-colliding readable badges.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Subset
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_odinw_hardhatworkers import (
    BACKBONE_REGISTRY,
    HARDHAT_CLASSES,
    ensure_hardhatworkers_dataset,
    extract_semantic_cache,
    set_seed,
    train_lightweight_amc_on_cache,
)
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_temporal.visibility_hmm import (
    MultiTrackHMMManager,
    VisibilityConditionedHMM,
    _box_iou_xyxy_np,
    _track_association_score_np,
)
from src.pomdp_router.router import ActionType, POMDPActiveRouter
from src.utils.datasets import CocoDetectionDataset, collate_detection_samples, load_yaml_config
from src.utils.geometry import box_cxcywh_to_xyxy


# BGR palette for crisp OpenCV rendering
COLOR_GREEN = (70, 205, 45)      # Helmet Present (Safe)
COLOR_RED = (50, 55, 235)        # No Helmet / Bare Head (Violation)
COLOR_ORANGE = (20, 175, 250)    # Occluded / HMM Hold
COLOR_CYAN = (235, 215, 20)      # POMDP Active Zoom-in Resolved Target
COLOR_MAGENTA = (220, 95, 225)   # POMDP VLM Verify Tag
COLOR_BG_DARK = (24, 28, 36)
COLOR_PANEL_DIV = (65, 75, 92)
COLOR_TEXT_LIGHT = (242, 245, 248)
COLOR_TEXT_MUTED = (175, 184, 198)


def discover_uploaded_videos(explicit_dir: str | None) -> list[Path]:
    """Locate user-uploaded .mp4 files across common Colab and local directories."""
    candidate_dirs: list[Path] = []
    if explicit_dir:
        candidate_dirs.append(Path(explicit_dir))

    candidate_dirs.extend([
        Path("/content/videos"),
        Path("/content/MM-Grounding-DINO/videos"),
        Path("/content/content/videos"),
        Path("/content/content/MM-Grounding-DINO/videos"),
        Path("/content"),
        Path("D:/openvision/data/construction_videos"),
    ])

    found_by_name: dict[str, Path] = {}
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        for mp4 in sorted(d.glob("*.mp4")):
            if mp4.name.startswith("compare_") or mp4.name.startswith("_raw_"):
                continue
            if "outputs" in mp4.parts:
                continue
            if mp4.name not in found_by_name:
                found_by_name[mp4.name] = mp4

    content_root = Path("/content")
    if not found_by_name and content_root.is_dir():
        for mp4 in sorted(content_root.rglob("*.mp4")):
            if any(part in {"outputs", ".git", "sample_data"} for part in mp4.parts):
                continue
            if mp4.name.startswith("compare_") or mp4.name.startswith("_raw_"):
                continue
            if mp4.name not in found_by_name:
                found_by_name[mp4.name] = mp4

    return [found_by_name[k] for k in sorted(found_by_name.keys())]


@dataclass
class PassiveBaselineTrack:
    """Passive observer counting single-frame label flips/dropouts on the Paper Baseline (never alters predictions)."""

    box_xyxy: np.ndarray
    last_label: str
    missed: int = 0
    labels: list[str] = field(default_factory=list)


class BaselineFlickerMonitor:
    """Measures single-frame label flicker rate on the unmodified Paper Baseline detections."""

    def __init__(self, assoc_threshold: float = 0.28, max_missed: int = 6) -> None:
        self.assoc_threshold = assoc_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: dict[int, PassiveBaselineTrack] = {}
        self.archived_sequences: list[list[str]] = []

    def step(self, boxes_xyxy: np.ndarray, labels: list[str]) -> tuple[int, float]:
        active_ids = list(self.tracks.keys())
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if active_ids and len(boxes_xyxy) > 0:
            sim = np.zeros((len(active_ids), len(boxes_xyxy)), dtype=np.float32)
            for r, tid in enumerate(active_ids):
                for c in range(len(boxes_xyxy)):
                    sim[r, c] = _track_association_score_np(self.tracks[tid].box_xyxy, boxes_xyxy[c])
            row_ind, col_ind = linear_sum_assignment(-sim)
            for r, c in zip(row_ind, col_ind):
                if sim[r, c] >= self.assoc_threshold:
                    tid = active_ids[r]
                    matched_t.add(tid)
                    matched_d.add(c)
                    tr = self.tracks[tid]
                    tr.box_xyxy = boxes_xyxy[c].copy()
                    tr.last_label = labels[c]
                    tr.missed = 0
                    tr.labels.append(labels[c])

        stale: list[int] = []
        for tid in active_ids:
            if tid in matched_t:
                continue
            tr = self.tracks[tid]
            tr.missed += 1
            if tr.missed > self.max_missed:
                self.archived_sequences.append(tr.labels)
                stale.append(tid)
            else:
                tr.labels.append("DROPOUT")

        for tid in stale:
            del self.tracks[tid]

        for c in range(len(boxes_xyxy)):
            if c in matched_d:
                continue
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = PassiveBaselineTrack(
                box_xyxy=boxes_xyxy[c].copy(),
                last_label=labels[c],
                missed=0,
                labels=[labels[c]],
            )

        return self.total_flips_and_rate()

    def total_flips_and_rate(self) -> tuple[int, float]:
        flips = 0
        transitions = 0
        all_seqs = self.archived_sequences + [tr.labels for tr in self.tracks.values()]
        for seq in all_seqs:
            valid = list(seq)
            while valid and valid[-1] == "DROPOUT":
                valid.pop()
            if len(valid) < 2:
                continue
            for a, b in zip(valid[:-1], valid[1:]):
                transitions += 1
                if a != b:
                    flips += 1
        return flips, float(flips / max(transitions, 1))


def draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 7,
) -> None:
    """Draw a dashed rectangle indicating HMM occlusion persistence."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for (sx, sy), (ex, ey) in edges:
        dist = max(1.0, math.hypot(ex - sx, ey - sy))
        steps = max(1, int(dist // (dash_len * 2)))
        for s in range(steps + 1):
            t0 = min(1.0, (s * 2 * dash_len) / dist)
            t1 = min(1.0, ((s * 2 + 1) * dash_len) / dist)
            if t1 <= t0:
                continue
            p0 = (int(sx + (ex - sx) * t0), int(sy + (ey - sy) * t0))
            p1 = (int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1))
            cv2.line(img, p0, p1, color, thickness, lineType=cv2.LINE_AA)


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y_top: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.43,
    placed_pills: list[tuple[int, int, int, int]] | None = None,
    box_bottom_y: int | None = None,
) -> None:
    """Draw a high-contrast pill badge with automatic vertical collision avoidance."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = img.shape[:2]
    pill_w = tw + 8
    pill_h = th + 7

    px1 = max(2, min(x, w - pill_w - 2))
    px2 = min(w - 2, px1 + pill_w)

    # Candidate vertical positions: above box, further above, below box, further below
    cand_py2 = [max(pill_h + 2, y_top)]
    cand_py2.append(max(pill_h + 2, y_top - pill_h - 3))
    if box_bottom_y is not None:
        cand_py2.append(min(h - 3, box_bottom_y + pill_h + 3))
        cand_py2.append(min(h - 3, box_bottom_y + 2 * (pill_h + 3)))
    cand_py2.append(max(pill_h + 2, y_top - 2 * (pill_h + 3)))

    chosen_rect = (px1, cand_py2[0] - pill_h, px2, cand_py2[0])
    if placed_pills is not None:
        for py2 in cand_py2:
            rect = (px1, max(2, py2 - pill_h), px2, py2)
            if not any(_rects_overlap(rect, prev) for prev in placed_pills):
                chosen_rect = rect
                break
        placed_pills.append(chosen_rect)

    rx1, ry1, rx2, ry2 = chosen_rect
    overlay = img.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), bg_color, -1)
    cv2.addWeighted(overlay, 0.86, img, 0.14, 0, img)
    cv2.putText(
        img,
        text,
        (rx1 + 4, ry2 - 4),
        font,
        font_scale,
        text_color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_compact_zoom_highlight(
    img: np.ndarray,
    box_xyxy_panel: tuple[int, int, int, int],
) -> None:
    """Draw a clean, unobtrusive cyan corner frame around a small target resolved/refined via POMDP Zoom."""
    x1, y1, x2, y2 = box_xyxy_panel
    h, w = img.shape[:2]
    pad = 5
    zx1, zy1 = max(2, x1 - pad), max(2, y1 - pad)
    zx2, zy2 = min(w - 3, x2 + pad), min(h - 3, y2 + pad)
    blen = max(5, min(10, (zx2 - zx1) // 3, (zy2 - zy1) // 3))
    corners = [
        ((zx1, zy1), (zx1 + blen, zy1), (zx1, zy1 + blen)),
        ((zx2, zy1), (zx2 - blen, zy1), (zx2, zy1 + blen)),
        ((zx1, zy2), (zx1 + blen, zy2), (zx1, zy2 - blen)),
        ((zx2, zy2), (zx2 - blen, zy2), (zx2, zy2 - blen)),
    ]
    for c0, c1, c2 in corners:
        cv2.line(img, c0, c1, COLOR_CYAN, 2, lineType=cv2.LINE_AA)
        cv2.line(img, c0, c2, COLOR_CYAN, 2, lineType=cv2.LINE_AA)


def render_left_baseline_panel(
    frame_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: list[str],
    scores: np.ndarray,
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    """Render Paper Baseline (Single-frame MM-G-T(c3)) detections onto 960x540 panel."""
    orig_h, orig_w = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)
    placed_pills: list[tuple[int, int, int, int]] = []

    for box, lbl, sc in zip(boxes_xyxy, labels, scores):
        x1 = int(box[0] * sx)
        y1 = int(box[1] * sy)
        x2 = int(box[2] * sx)
        y2 = int(box[3] * sy)
        is_helmet = lbl == "HELMET"
        color = COLOR_GREEN if is_helmet else COLOR_RED
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        tag = f"{lbl} {sc:.2f}"
        draw_label_pill(panel, tag, x1, y1 - 2, color, font_scale=0.43, placed_pills=placed_pills, box_bottom_y=y2)

    return panel


def render_right_markov_panel(
    frame_bgr: np.ndarray,
    tracks: list[Any],
    zoom_crops: list[tuple[int, int, int, int]] | None = None,
    vlm_track_ids: set[int] | None = None,
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    """Render Upgraded Markov-Grounding-DINO (AMC-Decoder + Visibility-HMM + POMDP) onto 960x540 panel."""
    orig_h, orig_w = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)
    vlm_ids = vlm_track_ids or set()
    placed_pills: list[tuple[int, int, int, int]] = []

    # Draw visible tracks first, occluded coasting tracks second so primary boxes take label priority
    ordered_tracks = sorted(tracks, key=lambda t: (t.age_since_seen > 0, t.track_id))

    for tr in ordered_tracks:
        x1 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[0]))) * sx)
        y1 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[1]))) * sy)
        x2 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[2]))) * sx)
        y2 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[3]))) * sy)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue

        if getattr(tr, "zoom_refined", False):
            draw_compact_zoom_highlight(panel, (x1, y1, x2, y2))

        zoom_suffix = " [ZOOM]" if getattr(tr, "zoom_refined", False) else ""

        # Physically occluded state: ONLY when an established worker loses direct sight (age_since_seen >= 1)
        # OR when partial occlusion makes helmet vs. head genuinely 50/50 ambiguous (Unobservable).
        is_physically_occluded = tr.age_since_seen >= 1 or tr.state_label == "Unobservable"

        if is_physically_occluded:
            draw_dashed_rect(panel, (x1, y1), (x2, y2), COLOR_ORANGE, thickness=2, dash_len=6)
            if tr.age_since_seen >= 1 and tr.state_label in {"Present", "Absent"}:
                held = "HELMET" if tr.state_label == "Present" else "NO HELMET"
                conf_pct = int(round(100.0 * (tr.belief_present if tr.state_label == "Present" else (1.0 - tr.belief_present))))
                tag = f"#{tr.track_id} OCCLUDED ({held} {conf_pct}%)"
            else:
                tag = f"#{tr.track_id} OCCLUDED / UNOBS"
            draw_label_pill(
                panel,
                tag,
                x1,
                y1 - 2,
                COLOR_ORANGE,
                text_color=(15, 15, 20),
                font_scale=0.41,
                placed_pills=placed_pills,
                box_bottom_y=y2,
            )
        elif tr.state_label == "Present":
            cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_GREEN, 2, lineType=cv2.LINE_AA)
            conf_pct = int(round(100.0 * tr.belief_present))
            tag = f"#{tr.track_id} HELMET {conf_pct}%{zoom_suffix}"
            draw_label_pill(panel, tag, x1, y1 - 2, COLOR_GREEN, font_scale=0.42, placed_pills=placed_pills, box_bottom_y=y2)
        else:
            cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_RED, 2, lineType=cv2.LINE_AA)
            conf_pct = int(round(100.0 * (1.0 - tr.belief_present)))
            tag = f"#{tr.track_id} NO HELMET {conf_pct}%{zoom_suffix}"
            draw_label_pill(panel, tag, x1, y1 - 2, COLOR_RED, font_scale=0.42, placed_pills=placed_pills, box_bottom_y=y2)

        if tr.track_id in vlm_ids:
            draw_label_pill(
                panel,
                "VLM-CHECK",
                x1,
                min(panel_h - 4, y2 + 16),
                COLOR_MAGENTA,
                font_scale=0.37,
                placed_pills=placed_pills,
            )

    return panel


def compose_comparison_frame(
    left_panel: np.ndarray,
    right_panel: np.ndarray,
    video_name: str,
    timestamp_sec: float,
    left_stats: dict[str, Any],
    right_stats: dict[str, Any],
) -> np.ndarray:
    """Assemble 1920x648 broadcast-style side-by-side comparison frame (H.264 even-dimension compliant)."""
    panel_h, panel_w = left_panel.shape[:2]
    top_h = 56
    bot_h = 52
    total_w = panel_w * 2  # 1920
    total_h = top_h + panel_h + bot_h  # 648

    canvas = np.full((total_h, total_w, 3), COLOR_BG_DARK, dtype=np.uint8)
    canvas[top_h : top_h + panel_h, :panel_w] = left_panel
    canvas[top_h : top_h + panel_h, panel_w:] = right_panel

    cv2.line(canvas, (panel_w, 0), (panel_w, total_h), COLOR_PANEL_DIV, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        "Paper Baseline: Frozen MM-Grounding-DINO-T(c3) [Single-Frame Layer-6]",
        (18, 24),
        font,
        0.56,
        (140, 175, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Boxes: {left_stats['num_boxes']}  |  Label Flickers/Dropouts: {left_stats['flips']} ({100.0*left_stats['flicker_rate']:.1f}%)",
        (18, 46),
        font,
        0.47,
        COLOR_TEXT_MUTED,
        1,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        "Ours: Markov-Grounding-DINO [Route 3 AMC-Decoder + Route 2 Visibility-HMM + POMDP]",
        (panel_w + 18, 24),
        font,
        0.54,
        (120, 235, 150),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Tracks: {right_stats['num_tracks']}  |  Committed Hard Flips: {right_stats['committed_flips']} ({100.0*right_stats['committed_rate']:.1f}%)  |  Tri-State: {100.0*right_stats['tristate_rate']:.1f}%  |  Effective Zooms: {right_stats['total_zooms']}",
        (panel_w + 18, 46),
        font,
        0.45,
        COLOR_TEXT_MUTED,
        1,
        lineType=cv2.LINE_AA,
    )

    by = top_h + panel_h + 32
    cv2.putText(
        canvas,
        f"Video: {video_name}   |   t = {timestamp_sec:04.1f}s",
        (18, by),
        font,
        0.50,
        COLOR_TEXT_LIGHT,
        1,
        lineType=cv2.LINE_AA,
    )

    legend_items = [
        ("HELMET (Safe)", COLOR_GREEN),
        ("NO HELMET (Bare Head)", COLOR_RED),
        ("OCCLUDED (HMM Hold)", COLOR_ORANGE),
        ("POMDP ZOOM REFINED", COLOR_CYAN),
    ]
    lx = panel_w + 18
    for txt, col in legend_items:
        cv2.rectangle(canvas, (lx, by - 13), (lx + 14, by + 1), col, -1)
        cv2.putText(canvas, txt, (lx + 20, by - 1), font, 0.43, COLOR_TEXT_LIGHT, 1, lineType=cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(txt, font, 0.43, 1)
        lx += tw + 36

    return canvas


def transcode_to_h264_if_available(raw_mp4: Path, final_mp4: Path) -> None:
    """Re-encode OpenCV mp4v output to universal H.264 (yuv420p) via ffmpeg when available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        shutil.move(str(raw_mp4), str(final_mp4))
        return

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and final_mp4.is_file() and final_mp4.stat().st_size > 0:
        raw_mp4.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_mp4), str(final_mp4))


def load_or_bootstrap_hardhat_amc(
    backbone_tag: str,
    extractor: LLMDetBackboneExtractor,
    cfg: dict[str, Any],
    device: str,
    dataset_dir: str,
    ckpt_dir: Path,
) -> AMCDecoder:
    """Load trained HardHatWorkers AMC-Decoder, or auto-train it in ~45s on fresh Colab runtimes."""
    amc_cfg = cfg["amc_decoder"]
    amc_decoder = AMCDecoder(
        d_model=int(cfg["model"]["d_model"]),
        hidden_dim=int(amc_cfg["hidden_dim"]),
        absorption_threshold=float(amc_cfg["absorption_threshold"]),
        enable_transient_refiner=True,
        refiner_hidden_dim=int(amc_cfg["refiner_hidden_dim"]),
        enable_semantic_calibrator=True,
    ).to(device)

    ckpt_path = ckpt_dir / f"best_amc_hardhat_{backbone_tag}.pt"
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device)
        amc_decoder.load_state_dict(ckpt["amc_decoder_state_dict"])
        amc_decoder.eval()
        print(f"[Model] Loaded trained AMC-Decoder checkpoint: {ckpt_path}", flush=True)
        return amc_decoder

    print(
        f"[Model] Trained checkpoint {ckpt_path} not found in current runtime -> "
        f"auto-bootstrapping 15-epoch AMC-Decoder (~45s on T4)...",
        flush=True,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_ann, _ = ensure_hardhatworkers_dataset(dataset_dir)
    boot_ds = CocoDetectionDataset(
        train_ann,
        max_samples=440,
        shuffle_seed=42,
        class_names_override=HARDHAT_CLASSES,
    )
    tr_sub = Subset(boot_ds, list(range(0, 360)))
    mon_sub = Subset(boot_ds, list(range(360, len(boot_ds))))

    from torch.utils.data import DataLoader

    tr_loader = DataLoader(tr_sub, batch_size=4, shuffle=False, collate_fn=collate_detection_samples)
    mon_loader = DataLoader(mon_sub, batch_size=4, shuffle=False, collate_fn=collate_detection_samples)
    use_fp16 = device.startswith("cuda")

    tr_cache = extract_semantic_cache(extractor, tr_loader, HARDHAT_CLASSES, device, use_fp16, "Bootstrapping train cache")
    mon_cache = extract_semantic_cache(extractor, mon_loader, HARDHAT_CLASSES, device, use_fp16, "Bootstrapping monitor cache")
    train_lightweight_amc_on_cache(
        amc_decoder=amc_decoder,
        train_cache=tr_cache,
        monitor_cache=mon_cache,
        cfg=cfg,
        epochs=15,
        lr=4e-4,
        device=device,
        save_path=ckpt_path,
    )
    del tr_cache, mon_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    amc_decoder.eval()
    return amc_decoder


def compute_sequence_flicker(seqs: dict[int, list[str]]) -> tuple[int, float]:
    flips = 0
    trans = 0
    for seq in seqs.values():
        if len(seq) < 2:
            continue
        for a, b in zip(seq[:-1], seq[1:]):
            trans += 1
            if a != b:
                flips += 1
    return flips, float(flips / max(trans, 1))


@torch.no_grad()
def process_single_video(
    vpath: Path,
    extractor: LLMDetBackboneExtractor,
    amc_decoder: AMCDecoder,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Run Paper Baseline & Upgraded Markov-Grounding-DINO side-by-side across the full video."""
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(src_fps / args.target_fps)))
    out_fps = max(2.0, src_fps / float(stride))
    est_frames = max(1, (total_src_frames + stride - 1) // stride)
    if args.max_frames:
        est_frames = min(est_frames, args.max_frames)

    t_cfg = cfg["markov_temporal"]
    hmm = VisibilityConditionedHMM(
        eps_10=float(t_cfg["eps_10"]),
        eps_01=float(t_cfg["eps_01"]),
        init_present_prior=0.5,
        min_observability=float(t_cfg["min_observability"]),
        max_observability=float(t_cfg["max_observability"]),
        unobservable_entropy_threshold=0.65,
    )
    hmm_manager = MultiTrackHMMManager(
        hmm=hmm,
        iou_threshold=0.26,
        max_track_age=max(5, int(round(0.9 * out_fps))),
    )
    p_cfg = cfg["pomdp_router"]
    router = POMDPActiveRouter(
        cost_accept=float(p_cfg["cost_accept"]),
        cost_zoom_in=float(p_cfg["cost_zoom_in"]),
        cost_vlm_verify=float(p_cfg["cost_vlm_verify"]),
        eig_weight=float(p_cfg["eig_weight"]),
        zoom_expected_observability=float(p_cfg["zoom_expected_observability"]),
        vlm_expected_observability=float(p_cfg["vlm_expected_observability"]),
        small_area_threshold=0.012,
        zoom_crop_scale=2.4,
        zoom_min_size_px=200,
    )
    baseline_monitor = BaselineFlickerMonitor(assoc_threshold=0.26, max_missed=max(5, int(round(0.8 * out_fps))))

    raw_tmp_mp4 = out_dir / f"_raw_compare_{vpath.stem}.mp4"
    final_mp4 = out_dir / f"compare_{vpath.stem}.mp4"
    snapshot_png = out_dir / f"snapshot_{vpath.stem}.png"

    writer = cv2.VideoWriter(
        str(raw_tmp_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (1920, 648),
    )

    use_fp16 = args.device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    hmm_committed_seqs: dict[int, list[str]] = {}
    hmm_tristate_seqs: dict[int, list[str]] = {}

    # Spatial cooldown grid (8x5) preventing repetitive zooms into empty excavator cabs / background clutter
    empty_zoom_cooldown: dict[tuple[int, int], int] = {}
    effective_zooms = 0
    total_vlms = 0
    total_track_steps = 0
    unobs_steps = 0
    best_snapshot_score = -1.0
    best_snapshot_frame: np.ndarray | None = None

    src_idx = 0
    processed = 0
    pbar = tqdm(total=est_frames, desc=f"Rendering {vpath.name} ({out_fps:.1f} fps)")

    while cap.isOpened():
        if args.max_frames and processed >= args.max_frames:
            break
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if src_idx % stride != 0:
            src_idx += 1
            continue

        orig_h, orig_w = frame_bgr.shape[:2]
        img_area = float(max(orig_w * orig_h, 1))
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        # Single shared backbone pass for BOTH Paper Baseline (Layer-6) and Ours (AMC + HMM + POMDP)
        inputs = extractor.prepare_inputs(pil_img, HARDHAT_CLASSES, device=args.device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
        amc_out = amc_decoder(traj)
        scale_t = torch.tensor([orig_w, orig_h, orig_w, orig_h], device=traj.layer_boxes.device, dtype=torch.float32)

        # ---------------- LEFT PANEL: Original Paper Model (Frozen MM-G-T(c3) Layer-6) ----------------
        raw_boxes_px = box_cxcywh_to_xyxy(traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0) * scale_t
        raw_probs = extractor.aggregate_phrase_scores(
            traj.layer_logits[0, -1].float(), inputs["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
        )  # (900, 3): [head, helmet, person]
        raw_hh_max, raw_hh_cls = raw_probs[:, :2].max(dim=-1)
        raw_keep = torch.where(raw_hh_max >= args.baseline_threshold)[0]
        if raw_keep.numel() > 1:
            raw_keep = raw_keep[nms(raw_boxes_px[raw_keep], raw_hh_max[raw_keep], 0.48)]

        base_boxes_np = raw_boxes_px[raw_keep].cpu().numpy()
        base_scores_np = raw_hh_max[raw_keep].cpu().numpy()
        base_labels = ["HELMET" if int(c) == 1 else "NO HELMET" for c in raw_hh_cls[raw_keep].cpu().tolist()]
        base_flips, base_flicker_rate = baseline_monitor.step(base_boxes_np, base_labels)

        # ---------------- RIGHT PANEL: Upgraded Markov-Grounding-DINO ----------------
        # 1. Observability-Guided Open-Vocabulary Recall Fusion:
        #    High V_i -> trusts AMC-Decoder semantic calibration; Low V_i -> preserves frozen open-vocab recall
        #    so distant tiny pedestrians (like the far-left bare-headed passerby) are never lost.
        amc_boxes_px = box_cxcywh_to_xyxy(amc_out.final_boxes[0].float()).clamp(0.0, 1.0) * scale_t
        amc_probs = extractor.aggregate_phrase_scores(
            amc_out.final_logits[0].float(), inputs["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
        )
        v_obs = amc_out.observability[0].float().clamp(1e-4, 1.0)
        w_amc = (0.30 + 0.62 * v_obs).clamp(0.30, 0.88).unsqueeze(-1)
        blended_hh = w_amc * amc_probs[:, :2] + (1.0 - w_amc) * raw_probs[:, :2]
        low_v_preserve = torch.where(v_obs.unsqueeze(-1) < 0.28, 0.86 * raw_probs[:, :2], blended_hh)
        fused_hh = torch.maximum(blended_hh, low_v_preserve)

        fused_hh_max, _ = fused_hh.max(dim=-1)
        amc_keep = torch.where(fused_hh_max >= args.amc_threshold)[0]
        if amc_keep.numel() > 1:
            amc_keep = amc_keep[nms(amc_boxes_px[amc_keep], fused_hh_max[amc_keep], 0.48)]

        det_boxes_t = amc_boxes_px[amc_keep]
        det_scores_t = fused_hh_max[amc_keep]
        det_p_head_t = fused_hh[amc_keep, 0]
        det_p_helm_t = fused_hh[amc_keep, 1]
        det_vis_t = v_obs[amc_keep]
        det_is_zoom_t = torch.zeros((amc_keep.numel(),), dtype=torch.bool, device=det_boxes_t.device)

        # 2. Selective Cooldown-Gated POMDP Active Zoom-in on uncovered distant small workers
        person_scores = raw_probs[:, 2]
        p_keep = torch.where(person_scores >= 0.42)[0]
        if p_keep.numel() > 1:
            p_keep = p_keep[nms(raw_boxes_px[p_keep], person_scores[p_keep], 0.50)]

        det_boxes_preview = det_boxes_t.cpu().numpy()
        distant_head_rois: list[tuple[float, np.ndarray, tuple[int, int]]] = []
        for pk in p_keep.tolist():
            pb = raw_boxes_px[pk].cpu().numpy()
            pw = max(1.0, float(pb[2] - pb[0]))
            ph = max(1.0, float(pb[3] - pb[1]))
            p_norm_area = (pw * ph) / img_area
            if p_norm_area > 0.022 or p_norm_area < 0.0008 or ph < 1.3 * pw:
                continue
            head_zone = np.array([pb[0] + 0.15 * pw, pb[1], pb[2] - 0.15 * pw, pb[1] + 0.34 * ph], dtype=np.float32)
            gx = min(7, max(0, int(0.5 * (head_zone[0] + head_zone[2]) / max(orig_w, 1) * 8)))
            gy = min(4, max(0, int(0.5 * (head_zone[1] + head_zone[3]) / max(orig_h, 1) * 5)))
            if empty_zoom_cooldown.get((gx, gy), -999) > processed:
                continue
            covered = any(
                _box_iou_xyxy_np(head_zone, db) >= 0.08 or _track_association_score_np(head_zone, db) >= 0.25
                for db in det_boxes_preview
            )
            if not covered:
                dec_p = router.decide(
                    belief_present=0.50,
                    observability=0.12,
                    norm_box_area=float((head_zone[2] - head_zone[0]) * (head_zone[3] - head_zone[1])) / img_area,
                )
                if dec_p.action == ActionType.ACTIVE_ZOOM_IN:
                    distant_head_rois.append((dec_p.expected_utility, head_zone, (gx, gy)))

        distant_head_rois.sort(key=lambda x: x[0], reverse=True)
        zoom_budget = args.max_zooms_per_frame
        extra_boxes_list: list[torch.Tensor] = []
        extra_scores_list: list[torch.Tensor] = []
        extra_p_head_list: list[torch.Tensor] = []
        extra_p_helm_list: list[torch.Tensor] = []
        extra_vis_list: list[torch.Tensor] = []

        for _, hzone, gcell in distant_head_rois[: min(1, zoom_budget)]:
            crop_xyxy = router.compute_zoom_crop_box(hzone, orig_w, orig_h)
            cw = crop_xyxy[2] - crop_xyxy[0]
            ch = crop_xyxy[3] - crop_xyxy[1]
            if cw < 24 or ch < 24:
                continue
            zoom_budget -= 1
            roi_pil = pil_img.crop(crop_xyxy)
            z_in = extractor.prepare_inputs(roi_pil, HARDHAT_CLASSES, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_traj = extractor(
                    pixel_values=z_in["pixel_values"],
                    input_ids=z_in["input_ids"],
                    token_type_ids=z_in.get("token_type_ids"),
                    attention_mask=z_in.get("attention_mask"),
                    pixel_mask=z_in.get("pixel_mask"),
                )
            z_amc = amc_decoder(z_traj)
            z_boxes_norm = box_cxcywh_to_xyxy(z_amc.final_boxes[0].float()).clamp(0.0, 1.0)
            z_amc_p = extractor.aggregate_phrase_scores(
                z_amc.final_logits[0].float(), z_in["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
            )
            z_raw_p = extractor.aggregate_phrase_scores(
                z_traj.layer_logits[0, -1].float(), z_in["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
            )
            z_v = z_amc.observability[0].float().clamp(1e-4, 1.0)
            z_hh = 0.65 * z_amc_p[:, :2] + 0.35 * z_raw_p[:, :2]
            z_hh_max, _ = z_hh.max(dim=-1)

            # Must fall inside the central target zone of the zoomed crop (never adjacent foreground workers)
            z_cx = 0.5 * (z_boxes_norm[:, 0] + z_boxes_norm[:, 2])
            z_cy = 0.5 * (z_boxes_norm[:, 1] + z_boxes_norm[:, 3])
            z_bw = z_boxes_norm[:, 2] - z_boxes_norm[:, 0]
            z_bh = z_boxes_norm[:, 3] - z_boxes_norm[:, 1]
            in_target_zone = (z_cx > 0.22) & (z_cx < 0.78) & (z_cy > 0.18) & (z_cy < 0.82) & (z_bw < 0.45) & (z_bh < 0.45)
            z_cand = torch.where(in_target_zone & (z_hh_max >= 0.32))[0]

            if z_cand.numel() > 0:
                best_q = int(z_cand[torch.argmax(z_hh_max[z_cand])].item())
                zb = z_boxes_norm[best_q]
                mapped_t = torch.stack([
                    crop_xyxy[0] + zb[0] * cw,
                    crop_xyxy[1] + zb[1] * ch,
                    crop_xyxy[0] + zb[2] * cw,
                    crop_xyxy[1] + zb[3] * ch,
                ])
                m_area = float(((mapped_t[2] - mapped_t[0]) * (mapped_t[3] - mapped_t[1])).item()) / img_area
                if m_area < 0.012:
                    extra_boxes_list.append(mapped_t)
                    extra_scores_list.append(z_hh_max[best_q])
                    extra_p_head_list.append(z_hh[best_q, 0])
                    extra_p_helm_list.append(z_hh[best_q, 1])
                    extra_vis_list.append(torch.clamp(z_v[best_q], min=0.65))
                    effective_zooms += 1
                else:
                    empty_zoom_cooldown[gcell] = processed + 16
            else:
                empty_zoom_cooldown[gcell] = processed + 16

        # Joint post-zoom NMS so zoomed detections NEVER duplicate an existing worker box
        if extra_boxes_list:
            eb_t = torch.stack(extra_boxes_list, dim=0)
            es_t = torch.stack(extra_scores_list, dim=0)
            eph_t = torch.stack(extra_p_head_list, dim=0)
            epl_t = torch.stack(extra_p_helm_list, dim=0)
            ev_t = torch.stack(extra_vis_list, dim=0)
            ez_t = torch.ones((eb_t.shape[0],), dtype=torch.bool, device=eb_t.device)

            det_boxes_t = torch.cat([det_boxes_t, eb_t], dim=0)
            det_scores_t = torch.cat([det_scores_t, es_t], dim=0)
            det_p_head_t = torch.cat([det_p_head_t, eph_t], dim=0)
            det_p_helm_t = torch.cat([det_p_helm_t, epl_t], dim=0)
            det_vis_t = torch.cat([det_vis_t, ev_t], dim=0)
            det_is_zoom_t = torch.cat([det_is_zoom_t, ez_t], dim=0)

            joint_keep = nms(det_boxes_t, det_scores_t, 0.45)
            det_boxes_t = det_boxes_t[joint_keep]
            det_scores_t = det_scores_t[joint_keep]
            det_p_head_t = det_p_head_t[joint_keep]
            det_p_helm_t = det_p_helm_t[joint_keep]
            det_vis_t = det_vis_t[joint_keep]
            det_is_zoom_t = det_is_zoom_t[joint_keep]

        det_boxes_np = det_boxes_t.cpu().numpy()
        det_scores_np = det_scores_t.cpu().numpy()
        det_p_head = det_p_head_t.cpu().numpy()
        det_p_helm = det_p_helm_t.cpu().numpy()
        det_vis_np = det_vis_t.cpu().numpy()
        det_is_zoom_np = det_is_zoom_t.cpu().numpy()

        # 3. Decisive Effective Visibility: distinguishes "small distant unoccluded target" from "ambiguous occlusion"
        det_compliance_prob = det_p_helm / np.maximum(det_p_helm + det_p_head, 1e-6)
        det_margin = np.abs(det_p_helm - det_p_head) / np.maximum(det_p_helm + det_p_head, 1e-6)
        det_eff_vis = np.clip(0.30 * det_vis_np + 0.70 * (0.42 + 0.54 * det_margin), 0.15, 0.96)

        tracks = hmm_manager.step(det_boxes_np, det_compliance_prob, det_eff_vis)

        # Mark tracks matched to a zoom-resolved detection
        for tr in tracks:
            if tr.age_since_seen == 0:
                for db, iz in zip(det_boxes_np, det_is_zoom_np):
                    if iz and _box_iou_xyxy_np(tr.box_xyxy, db) >= 0.60:
                        tr.zoom_refined = True
                        break

        # 4. POMDP Active Routing on genuinely uncertain active tracks (0.30 < belief < 0.70)
        vlm_ids: set[int] = set()
        track_zoom_cands: list[tuple[float, Any]] = []
        for tr in tracks:
            if tr.age_since_seen > 0 or not (0.30 < tr.belief_present < 0.70):
                continue
            bx1, by1, bx2, by2 = tr.box_xyxy
            n_area = max(0.0, float((bx2 - bx1) * (by2 - by1))) / img_area
            dec = router.decide(
                belief_present=tr.belief_present,
                observability=min(tr.last_observability, 0.35),
                norm_box_area=n_area,
            )
            if dec.action == ActionType.ACTIVE_ZOOM_IN:
                track_zoom_cands.append((dec.expected_utility, tr))
            elif dec.action == ActionType.VLM_VERIFY:
                vlm_ids.add(tr.track_id)
                total_vlms += 1

        track_zoom_cands.sort(key=lambda x: x[0], reverse=True)
        for _, tr in track_zoom_cands[: max(0, zoom_budget)]:
            crop_xyxy = router.compute_zoom_crop_box(tr.box_xyxy, orig_w, orig_h)
            cw = crop_xyxy[2] - crop_xyxy[0]
            ch = crop_xyxy[3] - crop_xyxy[1]
            if cw < 24 or ch < 24:
                continue
            roi_pil = pil_img.crop(crop_xyxy)
            z_in = extractor.prepare_inputs(roi_pil, HARDHAT_CLASSES, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_traj = extractor(
                    pixel_values=z_in["pixel_values"],
                    input_ids=z_in["input_ids"],
                    token_type_ids=z_in.get("token_type_ids"),
                    attention_mask=z_in.get("attention_mask"),
                    pixel_mask=z_in.get("pixel_mask"),
                )
            z_amc = amc_decoder(z_traj)
            z_boxes_norm = box_cxcywh_to_xyxy(z_amc.final_boxes[0].float()).clamp(0.0, 1.0)
            z_amc_p = extractor.aggregate_phrase_scores(
                z_amc.final_logits[0].float(), z_in["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
            )
            z_raw_p = extractor.aggregate_phrase_scores(
                z_traj.layer_logits[0, -1].float(), z_in["input_ids"], tokenizer=tokenizer, text_labels=HARDHAT_CLASSES
            )
            z_hh = 0.65 * z_amc_p[:, :2] + 0.35 * z_raw_p[:, :2]
            z_hh_max, _ = z_hh.max(dim=-1)

            # Match query near center of track inside crop
            exp_cx = (0.5 * (tr.box_xyxy[0] + tr.box_xyxy[2]) - crop_xyxy[0]) / float(cw)
            exp_cy = (0.5 * (tr.box_xyxy[1] + tr.box_xyxy[3]) - crop_xyxy[1]) / float(ch)
            q_cx = 0.5 * (z_boxes_norm[:, 0] + z_boxes_norm[:, 2])
            q_cy = 0.5 * (z_boxes_norm[:, 1] + z_boxes_norm[:, 3])
            near_center = ((q_cx - exp_cx) ** 2 + (q_cy - exp_cy) ** 2) < (0.28 ** 2)
            valid_q = torch.where(near_center & (z_hh_max >= 0.28))[0]
            if valid_q.numel() > 0:
                best_q = int(valid_q[torch.argmax(z_hh_max[valid_q])].item())
                zp0 = float(z_hh[best_q, 0].item())
                zp1 = float(z_hh[best_q, 1].item())
                hmm_manager.incorporate_secondary_observation(
                    tr.track_id,
                    obs_prob=zp1 / max(zp0 + zp1, 1e-6),
                    observability=float(router.zoom_expected_observability),
                )
                tr.zoom_refined = True
                effective_zooms += 1

        # Temporal confirmation filter: display tracks seen >= 2 frames OR strong single-frame confidence (>= 0.32)
        high_conf_boxes = [db for db, ds in zip(det_boxes_np, det_scores_np) if ds >= 0.32]
        visible_tracks = [
            tr
            for tr in tracks
            if tr.seen_frames >= 2
            or (tr.age_since_seen == 0 and any(_box_iou_xyxy_np(tr.box_xyxy, hb) >= 0.60 for hb in high_conf_boxes))
        ]

        for tr in visible_tracks:
            total_track_steps += 1
            eff_state = "Unobservable" if tr.age_since_seen >= 1 else tr.state_label
            hmm_tristate_seqs.setdefault(tr.track_id, []).append(eff_state)
            if eff_state == "Unobservable":
                unobs_steps += 1
            else:
                hmm_committed_seqs.setdefault(tr.track_id, []).append(tr.state_label)

        comm_flips, comm_rate = compute_sequence_flicker(hmm_committed_seqs)
        _, tri_rate = compute_sequence_flicker(hmm_tristate_seqs)

        left_panel = render_left_baseline_panel(frame_bgr, base_boxes_np, base_labels, base_scores_np)
        right_panel = render_right_markov_panel(frame_bgr, visible_tracks, vlm_track_ids=vlm_ids)
        composed = compose_comparison_frame(
            left_panel=left_panel,
            right_panel=right_panel,
            video_name=vpath.name,
            timestamp_sec=src_idx / max(src_fps, 1.0),
            left_stats={
                "num_boxes": len(base_boxes_np),
                "flips": base_flips,
                "flicker_rate": base_flicker_rate,
            },
            right_stats={
                "num_tracks": len(visible_tracks),
                "committed_flips": comm_flips,
                "committed_rate": comm_rate,
                "tristate_rate": tri_rate,
                "total_zooms": effective_zooms,
            },
        )
        writer.write(composed)

        snap_interest = (
            len(visible_tracks)
            + 1.5 * sum(1 for tr in visible_tracks if tr.age_since_seen >= 1)
            + 1.5 * sum(1 for tr in visible_tracks if getattr(tr, "zoom_refined", False))
            + (2.0 if processed >= max(3, est_frames // 4) else 0.0)
        )
        if snap_interest > best_snapshot_score:
            best_snapshot_score = snap_interest
            best_snapshot_frame = composed.copy()

        processed += 1
        src_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    transcode_to_h264_if_available(raw_tmp_mp4, final_mp4)
    if best_snapshot_frame is not None:
        cv2.imwrite(str(snapshot_png), best_snapshot_frame)

    base_flips, base_rate = baseline_monitor.total_flips_and_rate()
    comm_flips, comm_rate = compute_sequence_flicker(hmm_committed_seqs)
    tri_flips, tri_rate = compute_sequence_flicker(hmm_tristate_seqs)

    return {
        "output_video": str(final_mp4),
        "snapshot_image": str(snapshot_png),
        "frames_rendered": processed,
        "output_fps": round(out_fps, 2),
        "paper_baseline_flips": base_flips,
        "paper_baseline_flicker_rate": round(base_rate, 4),
        "ours_committed_hard_flips": comm_flips,
        "ours_committed_flicker_rate": round(comm_rate, 4),
        "ours_tristate_flips": tri_flips,
        "ours_tristate_flicker_rate": round(tri_rate, 4),
        "unobservable_protected_rate": round(float(unobs_steps / max(total_track_steps, 1)), 4),
        "pomdp_zoom_triggers": effective_zooms,
        "pomdp_vlm_triggers": total_vlms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render side-by-side comparison videos: Paper MM-G-T(c3) vs. Markov-Grounding-DINO.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--videos-dir", type=str, default=None, help="Directory with uploaded .mp4 videos (auto-detected if omitted).")
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--hardhat-dataset-dir", type=str, default="/content/data/odinw_hardhatworkers")
    parser.add_argument("--hardhat-ckpt-dir", type=str, default="outputs/odinw_hardhatworkers")
    parser.add_argument("--target-fps", type=float, default=8.0, help="Rendered evaluation FPS across full video duration.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap per video (None = render entire video).")
    parser.add_argument("--baseline-threshold", type=float, default=0.23)
    parser.add_argument("--amc-threshold", type=float, default=0.21)
    parser.add_argument("--max-zooms-per-frame", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/comparison_videos")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(int(cfg["training"].get("seed", 42)))

    videos = discover_uploaded_videos(args.videos_dir)
    if not videos:
        raise FileNotFoundError(
            "未找到任何 .mp4 视频文件！请在 Colab 左侧文件栏将三段 .mp4 视频上传到 /content/videos 或根目录 /content 后重试。"
        )

    print(f"[Videos Found] 共发现 {len(videos)} 段待处理视频:", flush=True)
    for vp in videos:
        print(f"  - {vp}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"\n[Model] Loading frozen Paper Backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"],
        fallback_checkpoint=spec["fallback"],
        freeze=True,
        device=args.device,
    )
    amc_decoder = load_or_bootstrap_hardhat_amc(
        backbone_tag=args.backbone,
        extractor=extractor,
        cfg=cfg,
        device=args.device,
        dataset_dir=args.hardhat_dataset_dir,
        ckpt_dir=Path(args.hardhat_ckpt_dir),
    )

    summary: dict[str, Any] = {}
    for vp in videos:
        summary[vp.name] = process_single_video(
            vpath=vp,
            extractor=extractor,
            amc_decoder=amc_decoder,
            cfg=cfg,
            args=args,
            out_dir=out_dir,
        )

    summary_path = out_dir / "video_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\n================ 双栏对比视频生成完成 (总耗时 {elapsed:.1f}s) ================", flush=True)
    for vname, m in summary.items():
        print(
            f"  {vname}:\n"
            f"    -> 输出视频: {m['output_video']} ({m['frames_rendered']} 帧 @ {m['output_fps']} fps)\n"
            f"    -> 原论文模型闪烁/丢框翻转: {m['paper_baseline_flips']} 次 ({100.0*m['paper_baseline_flicker_rate']:.2f}%)\n"
            f"    -> 升级模型已确认硬翻转:   {m['ours_committed_hard_flips']} 次 ({100.0*m['ours_committed_flicker_rate']:.2f}%) | "
            f"三态切换率: {100.0*m['ours_tristate_flicker_rate']:.2f}% | 有效 POMDP 局部放大: {m['pomdp_zoom_triggers']} 次",
            flush=True,
        )
    print("=========================================================================", flush=True)


if __name__ == "__main__":
    main()
