"""Universal Open-Vocabulary Side-by-Side Video Comparison Renderer.

Compares on ANY real-world video with ANY arbitrary open-vocabulary prompt list ``--prompts``:
    - Left Panel:  Original Paper Model (Frozen MM-Grounding-DINO-T(c3), single-frame Layer-6 output)
    - Right Panel: Universal Markov-Grounding-DINO (COCO-80 trained UniversalAMCDecoder [Q_i + W_i]
                   + Continuous-Time Log-Odds Filter + Frozen 256-D Visual Cosine Re-ID + Bounded POMDP)

Zero domain-specific hacks:
    - Uses ONLY the general COCO-80 trained ~14K-parameter UniversalAMCDecoder weights (auto-trained on
      COCO everyday objects if not already cached — never trained on hard-hat datasets!).
    - Works for any user-specified vocabulary (e.g. ``--prompts "helmet,head,traffic cone,excavator"``
      or ``--prompts "person,backpack,car,bicycle"``).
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
from typing import Any, Sequence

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

from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY
from scripts.train_and_eval_universal_ovd import (
    cache_universal_trajectories,
    ensure_coco_val2017,
    set_seed,
    train_universal_amc_on_coco,
)
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.universal_amc import UniversalAMCDecoder
from src.markov_temporal.universal_tracker import (
    UniversalOpenVocabTracker,
    UniversalTrack,
    box_iou_xyxy_np,
    box_nwd_xyxy_np,
)
from src.pomdp_router.router import POMDPActiveRouter
from src.utils.datasets import CocoDetectionDataset, load_yaml_config
from src.utils.geometry import box_cxcywh_to_xyxy


# Crisp BGR palette for general open-vocabulary categories
COLOR_OCCLUDED = (20, 175, 250)   # Amber/Orange dashed (Occluded Coasting)
COLOR_CYAN = (235, 215, 20)       # POMDP Zoom Refined Corner Highlight
COLOR_BG_DARK = (24, 28, 36)
COLOR_PANEL_DIV = (65, 75, 92)
COLOR_TEXT_LIGHT = (242, 245, 248)
COLOR_TEXT_MUTED = (175, 184, 198)

GENERAL_PALETTE_BGR = [
    (70, 205, 45),    # Emerald Green
    (50, 60, 235),    # Crimson Red
    (230, 165, 30),   # Sky Blue
    (45, 155, 245),   # Tangerine
    (205, 95, 195),   # Orchid Purple
    (175, 205, 35),   # Teal
    (95, 120, 245),   # Coral
    (130, 215, 145),  # Mint
]


def get_category_color_bgr(label: str, cls_idx: int) -> tuple[int, int, int]:
    """Deterministic high-contrast BGR color for any open-vocabulary phrase."""
    clean = label.strip().lower()
    if clean in {"head", "bare head", "no helmet", "without helmet"}:
        return (50, 55, 235)
    if clean in {"helmet", "hard hat", "hardhat"}:
        return (70, 205, 45)
    if "cone" in clean:
        return (35, 135, 250)
    if "excavator" in clean or "truck" in clean or "forklift" in clean:
        return (225, 165, 35)
    return GENERAL_PALETTE_BGR[cls_idx % len(GENERAL_PALETTE_BGR)]


def format_display_label(label: str) -> str:
    clean = label.strip().lower()
    if clean == "head":
        return "BARE HEAD"
    return label.strip().upper()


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
    box_xyxy: np.ndarray
    last_label: str
    missed: int = 0
    labels: list[str] = field(default_factory=list)


class BaselineFlickerMonitor:
    """Measures single-frame label flicker & dropout rate on the unmodified Paper Baseline."""

    def __init__(self, assoc_threshold: float = 0.36, max_missed: int = 6) -> None:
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
                tb = self.tracks[tid].box_xyxy
                t_area = max(1.0, float((tb[2] - tb[0]) * (tb[3] - tb[1])))
                for c in range(len(boxes_xyxy)):
                    db = boxes_xyxy[c]
                    d_area = max(1.0, float((db[2] - db[0]) * (db[3] - db[1])))
                    if min(t_area, d_area) / max(t_area, d_area) < 0.22:
                        continue
                    sim[r, c] = box_nwd_xyxy_np(tb, db, sigma_px=14.0)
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
        for seq in self.archived_sequences + [tr.labels for tr in self.tracks.values()]:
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
    dash_len: int = 6,
) -> None:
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
    font_scale: float = 0.42,
    placed_pills: list[tuple[int, int, int, int]] | None = None,
    box_bottom_y: int | None = None,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = img.shape[:2]
    pill_w = tw + 8
    pill_h = th + 7

    px1 = max(2, min(x, w - pill_w - 2))
    px2 = min(w - 2, px1 + pill_w)

    cand_py2 = [max(pill_h + 2, y_top), max(pill_h + 2, y_top - pill_h - 3)]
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
    cv2.putText(img, text, (rx1 + 4, ry2 - 4), font, font_scale, text_color, thickness, lineType=cv2.LINE_AA)


def draw_compact_zoom_highlight(img: np.ndarray, box_xyxy_panel: tuple[int, int, int, int]) -> None:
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
    class_names: Sequence[str] | None = None,
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    orig_h, orig_w = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)
    placed_pills: list[tuple[int, int, int, int]] = []
    cls_list = [c.lower() for c in (class_names or [])]

    for box, lbl, sc in zip(boxes_xyxy, labels, scores):
        x1, y1 = int(box[0] * sx), int(box[1] * sy)
        x2, y2 = int(box[2] * sx), int(box[3] * sy)
        c_idx = cls_list.index(lbl.lower()) if lbl.lower() in cls_list else 0
        color = get_category_color_bgr(lbl, c_idx)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        tag = f"{format_display_label(lbl)} {sc:.2f}"
        draw_label_pill(panel, tag, x1, y1 - 2, color, placed_pills=placed_pills, box_bottom_y=y2)

    return panel


def render_right_universal_panel(
    frame_bgr: np.ndarray,
    tracks: list[UniversalTrack],
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    orig_h, orig_w = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)
    placed_pills: list[tuple[int, int, int, int]] = []

    ordered = sorted(tracks, key=lambda t: (t.is_occluded_coasting, t.track_id))
    for tr in ordered:
        x1 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[0]))) * sx)
        y1 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[1]))) * sy)
        x2 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[2]))) * sx)
        y2 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[3]))) * sy)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue

        if tr.zoom_refined_this_frame:
            draw_compact_zoom_highlight(panel, (x1, y1, x2, y2))

        disp_lbl = format_display_label(tr.category_label)
        conf_pct = int(round(100.0 * tr.confidence))
        zoom_tag = " [ZOOM]" if tr.zoom_refined_this_frame else ""

        if tr.is_occluded_coasting:
            draw_dashed_rect(panel, (x1, y1), (x2, y2), COLOR_OCCLUDED, thickness=2, dash_len=6)
            tag = f"#{tr.track_id} OCCLUDED ({disp_lbl} {conf_pct}%)"
            draw_label_pill(
                panel,
                tag,
                x1,
                y1 - 2,
                COLOR_OCCLUDED,
                text_color=(15, 15, 20),
                font_scale=0.40,
                placed_pills=placed_pills,
                box_bottom_y=y2,
            )
        else:
            color = get_category_color_bgr(tr.category_label, tr.best_class_idx)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            tag = f"#{tr.track_id} {disp_lbl} {conf_pct}%{zoom_tag}"
            draw_label_pill(panel, tag, x1, y1 - 2, color, font_scale=0.41, placed_pills=placed_pills, box_bottom_y=y2)

    return panel


# Keep backward-compatible alias for unit test imports
def render_right_markov_panel(
    frame_bgr: np.ndarray,
    tracks: list[Any],
    zoom_crops: list[tuple[int, int, int, int]] | None = None,
    vlm_track_ids: set[int] | None = None,
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    if tracks and isinstance(tracks[0], UniversalTrack):
        return render_right_universal_panel(frame_bgr, tracks, panel_w=panel_w, panel_h=panel_h)
    orig_h, orig_w = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx, sy = panel_w / float(orig_w), panel_h / float(orig_h)
    for tr in tracks:
        x1, y1 = int(tr.box_xyxy[0] * sx), int(tr.box_xyxy[1] * sy)
        x2, y2 = int(tr.box_xyxy[2] * sx), int(tr.box_xyxy[3] * sy)
        cv2.rectangle(panel, (x1, y1), (x2, y2), (70, 205, 45), 2)
    return panel


def compose_comparison_frame(
    left_panel: np.ndarray,
    right_panel: np.ndarray,
    video_name: str,
    timestamp_sec: float,
    left_stats: dict[str, Any],
    right_stats: dict[str, Any],
    prompts_used: Sequence[str] | None = None,
) -> np.ndarray:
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
        "Paper Baseline: Frozen MM-Grounding-DINO [Single-Frame Layer-6]",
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
        "Ours: Universal Open-Vocab Markov-DINO [COCO-Trained Q_i/W_i + Continuous Log-Odds + Visual Re-ID]",
        (panel_w + 18, 24),
        font,
        0.51,
        (120, 235, 150),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Tracks: {right_stats['num_tracks']}  |  Label Flips: {right_stats['committed_flips']} ({100.0*right_stats['committed_rate']:.1f}%)  |  Occluded Holds: {right_stats.get('occluded_holds', 0)}  |  Bounded Zooms: {right_stats['total_zooms']}",
        (panel_w + 18, 46),
        font,
        0.45,
        COLOR_TEXT_MUTED,
        1,
        lineType=cv2.LINE_AA,
    )

    by = top_h + panel_h + 32
    prompt_str = ", ".join(prompts_used) if prompts_used else "open-vocabulary"
    if len(prompt_str) > 54:
        prompt_str = prompt_str[:51] + "..."
    cv2.putText(
        canvas,
        f"Video: {video_name}  |  t={timestamp_sec:04.1f}s  |  Prompts: [{prompt_str}]",
        (18, by),
        font,
        0.45,
        COLOR_TEXT_LIGHT,
        1,
        lineType=cv2.LINE_AA,
    )

    # Dynamic open-vocabulary color legend on bottom right
    lx = panel_w + 18
    if prompts_used:
        for idx, p_lbl in enumerate(list(prompts_used)[:4]):
            col = get_category_color_bgr(p_lbl, idx)
            txt = format_display_label(p_lbl)
            cv2.rectangle(canvas, (lx, by - 13), (lx + 13, by + 1), col, -1)
            cv2.putText(canvas, txt, (lx + 18, by - 1), font, 0.42, COLOR_TEXT_LIGHT, 1, lineType=cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(txt, font, 0.42, 1)
            lx += tw + 30
    cv2.rectangle(canvas, (lx, by - 13), (lx + 13, by + 1), COLOR_OCCLUDED, -1)
    cv2.putText(canvas, "OCCLUDED HOLD", (lx + 18, by - 1), font, 0.42, COLOR_TEXT_LIGHT, 1, lineType=cv2.LINE_AA)

    return canvas


def transcode_to_h264_if_available(raw_mp4: Path, final_mp4: Path) -> None:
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


def load_or_bootstrap_coco_universal_amc(
    backbone_tag: str,
    extractor: LLMDetBackboneExtractor,
    device: str,
    data_root: Path,
    ckpt_dir: Path,
) -> UniversalAMCDecoder:
    """Load COCO-80 trained UniversalAMCDecoder, or bootstrap it on general COCO everyday objects (~90s)."""
    universal_amc = UniversalAMCDecoder(hidden_dim=48, sigma_grid=0.012).to(device)
    ckpt_path = ckpt_dir / f"universal_amc_{backbone_tag}.pt"

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device)
        universal_amc.load_state_dict(ckpt["universal_amc_state_dict"])
        universal_amc.eval()
        print(f"[Universal Model] Loaded general COCO-80 UniversalAMCDecoder weights: {ckpt_path}", flush=True)
        return universal_amc

    print(
        f"[Universal Model] {ckpt_path} not found -> auto-training category-agnostic UniversalAMCDecoder "
        f"on general COCO-80 everyday objects (zero target-domain fine-tuning!)...",
        flush=True,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    coco_ds = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=520, shuffle_seed=2026)
    tr_sub = Subset(coco_ds, list(range(0, 420)))
    mon_sub = Subset(coco_ds, list(range(420, len(coco_ds))))

    tr_cache = cache_universal_trajectories(extractor, tr_sub, coco_ds.class_names, 4, device, "Caching COCO-80 Train")
    mon_cache = cache_universal_trajectories(extractor, mon_sub, coco_ds.class_names, 4, device, "Caching COCO-80 Monitor")
    train_universal_amc_on_coco(universal_amc, tr_cache, mon_cache, epochs=15, lr=1.5e-3, device=device, save_path=ckpt_path)

    del tr_cache, mon_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    universal_amc.eval()
    return universal_amc


def compute_track_label_flips(tracks_history: dict[int, list[str]]) -> tuple[int, float]:
    flips = 0
    trans = 0
    for seq in tracks_history.values():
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
    prompts: list[str],
    extractor: LLMDetBackboneExtractor,
    universal_amc: UniversalAMCDecoder,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(src_fps / args.target_fps)))
    out_fps = max(2.0, src_fps / float(stride))
    dt_sec = 1.0 / out_fps
    est_frames = max(1, (total_src_frames + stride - 1) // stride)
    if args.max_frames:
        est_frames = min(est_frames, args.max_frames)

    tracker = UniversalOpenVocabTracker(
        class_names=prompts,
        tau_mem_sec=2.5,
        max_coast_sec=1.0,
        focal_prior_threshold=args.score_threshold,
        assoc_threshold=0.36,
        max_zooms_per_track=1,
    )
    router = POMDPActiveRouter(zoom_crop_scale=2.5, zoom_min_size_px=210)
    baseline_monitor = BaselineFlickerMonitor(assoc_threshold=0.36, max_missed=max(4, int(round(0.8 * out_fps))))

    raw_tmp_mp4 = out_dir / f"_raw_compare_{vpath.stem}.mp4"
    final_mp4 = out_dir / f"compare_{vpath.stem}.mp4"
    snapshot_png = out_dir / f"snapshot_{vpath.stem}.png"

    writer = cv2.VideoWriter(str(raw_tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1920, 648))

    use_fp16 = args.device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    track_histories: dict[int, list[str]] = {}
    total_zooms = 0
    total_occluded_holds = 0
    best_snap_score = -1.0
    best_snap_frame: np.ndarray | None = None

    src_idx = 0
    processed = 0
    pbar = tqdm(total=est_frames, desc=f"Rendering {vpath.name} ({out_fps:.1f} fps, {len(prompts)} prompts)")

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

        # Single shared frozen backbone forward pass for ANY open-vocabulary prompt list
        inputs = extractor.prepare_inputs(pil_img, prompts, device=args.device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
        u_out = universal_amc(traj)
        scale_t = torch.tensor([orig_w, orig_h, orig_w, orig_h], device=traj.layer_boxes.device, dtype=torch.float32)

        # ---------------- LEFT PANEL: Paper Baseline (Single-Frame Layer-6) ----------------
        raw_boxes_px = box_cxcywh_to_xyxy(traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0) * scale_t
        raw_probs = extractor.aggregate_phrase_scores(
            traj.layer_logits[0, -1].float(), inputs["input_ids"], tokenizer=tokenizer, text_labels=prompts
        )  # (900, C)
        raw_max, raw_cls = raw_probs.max(dim=-1)
        raw_keep = torch.where(raw_max >= args.baseline_threshold)[0]
        if raw_keep.numel() > 1:
            raw_keep = raw_keep[nms(raw_boxes_px[raw_keep], raw_max[raw_keep], 0.50)]

        base_boxes_np = raw_boxes_px[raw_keep].cpu().numpy()
        base_scores_np = raw_max[raw_keep].cpu().numpy()
        base_labels = [prompts[int(c)] for c in raw_cls[raw_keep].cpu().tolist()]
        base_flips, base_rate = baseline_monitor.step(base_boxes_np, base_labels)

        # ---------------- RIGHT PANEL: Universal Markov-Grounding-DINO ----------------
        u_boxes_px = box_cxcywh_to_xyxy(u_out.final_boxes[0].float()).clamp(0.0, 1.0) * scale_t
        u_probs = extractor.aggregate_phrase_scores(
            u_out.final_logits[0].float(), inputs["input_ids"], tokenizer=tokenizer, text_labels=prompts
        )  # (900, C)
        q_gate_vals = u_out.objectness_Q[0].float()
        w_vote_vals = u_out.evidence_weight_W[0].float()

        # Card 1 (Q_i): Scale-unbiased objectness gating — rejects background clutter without penalizing distant 12px targets!
        u_cal_probs = universal_amc.calibrate_image_scores(u_probs, q_gate_vals)
        u_max, _ = u_cal_probs.max(dim=-1)
        u_keep = torch.where((u_max >= args.score_threshold) & (q_gate_vals >= 0.25))[0]
        if u_keep.numel() > 1:
            u_keep = u_keep[nms(u_boxes_px[u_keep], u_max[u_keep], 0.50)]

        det_boxes_np = u_boxes_px[u_keep].cpu().numpy()
        det_probs_np = u_cal_probs[u_keep].cpu().numpy()
        det_q_np = q_gate_vals[u_keep].cpu().numpy()
        det_w_np = w_vote_vals[u_keep].cpu().numpy()
        det_embs_np = (
            traj.layer_hidden_states[0, -1, u_keep].float().cpu().numpy()
            if traj.layer_hidden_states is not None
            else None
        )

        # Card 2 (W_i): Continuous-time Delta-t Log-Odds update + Frozen 256-D Visual Cosine Re-ID
        tracks = tracker.step(
            boxes_xyxy=det_boxes_np,
            class_probs=det_probs_np,
            objectness_Q=det_q_np,
            evidence_W=det_w_np,
            query_embeddings=det_embs_np,
            dt_sec=dt_sec,
        )

        # Universal Lifetime-Bounded POMDP Active Zoom-in (<= 1 zoom per uncertain small track lifetime)
        zoom_targets = tracker.select_pomdp_zoom_candidates(
            image_area=img_area,
            small_area_ratio=0.014,
            uncertainty_conf_ceiling=0.78,
            max_zooms_this_frame=args.max_zooms_per_frame,
        )
        for z_tr in zoom_targets:
            crop_xyxy = router.compute_zoom_crop_box(z_tr.box_xyxy, orig_w, orig_h)
            cw = crop_xyxy[2] - crop_xyxy[0]
            ch = crop_xyxy[3] - crop_xyxy[1]
            if cw < 24 or ch < 24:
                continue
            roi_pil = pil_img.crop(crop_xyxy)
            z_in = extractor.prepare_inputs(roi_pil, prompts, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_traj = extractor(
                    pixel_values=z_in["pixel_values"],
                    input_ids=z_in["input_ids"],
                    token_type_ids=z_in.get("token_type_ids"),
                    attention_mask=z_in.get("attention_mask"),
                    pixel_mask=z_in.get("pixel_mask"),
                )
            z_u = universal_amc(z_traj)
            z_boxes_norm = box_cxcywh_to_xyxy(z_u.final_boxes[0].float()).clamp(0.0, 1.0)
            z_probs = universal_amc.calibrate_image_scores(
                extractor.aggregate_phrase_scores(
                    z_u.final_logits[0].float(), z_in["input_ids"], tokenizer=tokenizer, text_labels=prompts
                ),
                z_u.objectness_Q[0].float(),
            )
            z_max, _ = z_probs.max(dim=-1)

            exp_cx = (0.5 * (z_tr.box_xyxy[0] + z_tr.box_xyxy[2]) - crop_xyxy[0]) / float(cw)
            exp_cy = (0.5 * (z_tr.box_xyxy[1] + z_tr.box_xyxy[3]) - crop_xyxy[1]) / float(ch)
            q_cx = 0.5 * (z_boxes_norm[:, 0] + z_boxes_norm[:, 2])
            q_cy = 0.5 * (z_boxes_norm[:, 1] + z_boxes_norm[:, 3])
            near_center = ((q_cx - exp_cx) ** 2 + (q_cy - exp_cy) ** 2) < (0.28 ** 2)
            valid_q = torch.where(near_center & (z_max >= args.score_threshold))[0]
            if valid_q.numel() > 0:
                best_q = int(valid_q[torch.argmax(z_max[valid_q])].item())
                tracker.incorporate_zoom_observation(
                    z_tr.track_id,
                    zoom_class_probs=z_probs[best_q].cpu().numpy(),
                    zoom_W=float(max(z_u.evidence_weight_W[0, best_q].item(), 0.80)),
                )
                total_zooms += 1
            else:
                # Mark zoom attempted even if low-contrast so we never re-zoom the same track repeatedly
                z_tr.zoom_attempts += 1

        # Display confirmed tracks (seen >= 2 frames) OR decisive first-frame detections (confidence >= 0.72)
        visible_tracks = [
            tr for tr in tracks if tr.seen_frames >= 2 or (tr.missed_frames == 0 and tr.confidence >= 0.72)
        ]

        for tr in visible_tracks:
            if tr.is_occluded_coasting:
                total_occluded_holds += 1
            else:
                track_histories.setdefault(tr.track_id, []).append(tr.category_label)

        ours_flips, ours_rate = compute_track_label_flips(track_histories)

        left_panel = render_left_baseline_panel(
            frame_bgr, base_boxes_np, base_labels, base_scores_np, class_names=prompts
        )
        right_panel = render_right_universal_panel(frame_bgr, visible_tracks)
        composed = compose_comparison_frame(
            left_panel=left_panel,
            right_panel=right_panel,
            video_name=vpath.name,
            timestamp_sec=src_idx / max(src_fps, 1.0),
            left_stats={"num_boxes": len(base_boxes_np), "flips": base_flips, "flicker_rate": base_rate},
            right_stats={
                "num_tracks": len(visible_tracks),
                "committed_flips": ours_flips,
                "committed_rate": ours_rate,
                "occluded_holds": total_occluded_holds,
                "total_zooms": total_zooms,
            },
            prompts_used=prompts,
        )
        writer.write(composed)

        snap_interest = (
            len(visible_tracks)
            + 1.5 * sum(1 for tr in visible_tracks if tr.is_occluded_coasting)
            + 1.5 * sum(1 for tr in visible_tracks if tr.zoom_refined_this_frame)
            + (2.0 if processed >= max(3, est_frames // 4) else 0.0)
        )
        if snap_interest > best_snap_score:
            best_snap_score = snap_interest
            best_snap_frame = composed.copy()

        processed += 1
        src_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    transcode_to_h264_if_available(raw_tmp_mp4, final_mp4)
    if best_snap_frame is not None:
        cv2.imwrite(str(snapshot_png), best_snap_frame)

    base_flips, base_rate = baseline_monitor.total_flips_and_rate()
    ours_flips, ours_rate = compute_track_label_flips(track_histories)

    return {
        "output_video": str(final_mp4),
        "snapshot_image": str(snapshot_png),
        "prompts": prompts,
        "frames_rendered": processed,
        "output_fps": round(out_fps, 2),
        "paper_baseline_flips": base_flips,
        "paper_baseline_flicker_rate": round(base_rate, 4),
        "ours_label_flips": ours_flips,
        "ours_label_flicker_rate": round(ours_rate, 4),
        "occluded_hold_steps": total_occluded_holds,
        "bounded_pomdp_zooms": total_zooms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Universal Open-Vocabulary Side-by-Side Video Comparison.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--videos-dir", type=str, default=None)
    parser.add_argument(
        "--prompts",
        type=str,
        default="helmet,head,traffic cone,excavator",
        help="Comma-separated arbitrary open-vocabulary prompts to detect and track.",
    )
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--data-root", type=str, default="/content/data")
    parser.add_argument("--universal-ckpt-dir", type=str, default="outputs/universal_ovd")
    parser.add_argument("--target-fps", type=float, default=8.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--baseline-threshold", type=float, default=0.24)
    parser.add_argument("--score-threshold", type=float, default=0.21)
    parser.add_argument("--max-zooms-per-frame", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/comparison_videos")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    _ = load_yaml_config(args.config)
    set_seed(2026)

    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not prompts:
        raise ValueError("Please specify at least one open-vocabulary prompt in --prompts.")

    videos = discover_uploaded_videos(args.videos_dir)
    if not videos:
        raise FileNotFoundError(
            "未找到 .mp4 视频文件！请在 Colab 左侧文件栏或上传按钮中上传 .mp4 视频。"
        )

    print(f"[Universal Video Eval] Open-Vocabulary Prompts ({len(prompts)}): {prompts}", flush=True)
    for vp in videos:
        print(f"  - {vp}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"\n[Model] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"],
        fallback_checkpoint=spec["fallback"],
        freeze=True,
        device=args.device,
    )
    universal_amc = load_or_bootstrap_coco_universal_amc(
        backbone_tag=args.backbone,
        extractor=extractor,
        device=args.device,
        data_root=Path(args.data_root),
        ckpt_dir=Path(args.universal_ckpt_dir),
    )

    summary: dict[str, Any] = {}
    for vp in videos:
        summary[vp.name] = process_single_video(
            vpath=vp,
            prompts=prompts,
            extractor=extractor,
            universal_amc=universal_amc,
            args=args,
            out_dir=out_dir,
        )

    summary_path = out_dir / "universal_video_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\n================ 通用开放词汇双栏对比视频生成完成 (总耗时 {elapsed:.1f}s) ================", flush=True)
    for vname, m in summary.items():
        print(
            f"  {vname} (Prompts: {m['prompts']}):\n"
            f"    -> 输出视频: {m['output_video']} ({m['frames_rendered']} 帧 @ {m['output_fps']} fps)\n"
            f"    -> 原论文模型闪烁/丢框翻转: {m['paper_baseline_flips']} 次 ({100.0*m['paper_baseline_flicker_rate']:.2f}%)\n"
            f"    -> 通用升级模型标签翻转:   {m['ours_label_flips']} 次 ({100.0*m['ours_label_flicker_rate']:.2f}%) | "
            f"遮挡平滑保持: {m['occluded_hold_steps']} 帧步 | 有界 POMDP 放大: {m['bounded_pomdp_zooms']} 次",
            flush=True,
        )
    print("===================================================================================", flush=True)


if __name__ == "__main__":
    main()
