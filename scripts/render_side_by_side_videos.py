"""Route 1 Zero-Training Universal Open-Vocabulary Side-by-Side Video Comparison Renderer.

Compares on ANY real-world video with ANY arbitrary open-vocabulary prompt list ``--prompts``:
    - Left Panel:  Original Paper Model (Frozen MM-Grounding-DINO-T(c3), single-frame Layer-6)
    - Right Panel: Route 1 Zero-Training Markov-Grounding-DINO (6-Layer Markov Epistemic Divergence
                   Macro-ROI + Horizontal Flip -> Coverage-Normalized Bayesian WBF [Q_WBF + W_i]
                   -> Continuous-Time Log-Odds + Frozen 256-D Visual Cosine Re-ID Tracker)

Zero training required (0 trained parameters, 100% generalist open-vocabulary).
"""

from __future__ import annotations

import argparse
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
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY
from src.active_perception.markov_tta_wbf import MarkovActiveWBFDetector
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_temporal.universal_tracker import (
    UniversalOpenVocabTracker,
    UniversalTrack,
    box_iou_xyxy_np,
    box_nwd_xyxy_np,
)
from src.utils.geometry import box_cxcywh_to_xyxy


# Crisp BGR palette for general open-vocabulary categories
COLOR_OCCLUDED = (20, 175, 250)   # Amber/Orange dashed (Occluded Coasting)
COLOR_CYAN = (235, 215, 20)       # Subtle Macro-ROI indicator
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
        return "NO HELMET"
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

    ordered = sorted(tracks, key=lambda t: (t.is_confirmed_occluded, t.is_brief_bridge, t.track_id))
    for tr in ordered:
        x1 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[0]))) * sx)
        y1 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[1]))) * sy)
        x2 = int(max(0.0, min(float(orig_w - 1), float(tr.box_xyxy[2]))) * sx)
        y2 = int(max(0.0, min(float(orig_h - 1), float(tr.box_xyxy[3]))) * sy)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue

        disp_lbl = format_display_label(tr.category_label)
        conf_pct = int(round(100.0 * tr.confidence))

        if tr.is_confirmed_occluded:
            draw_dashed_rect(panel, (x1, y1), (x2, y2), COLOR_OCCLUDED, thickness=2, dash_len=6)
            tag = f"#{tr.track_id} HOLD ({disp_lbl} {conf_pct}%)"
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
        elif tr.is_brief_bridge:
            color = get_category_color_bgr(tr.category_label, tr.best_class_idx)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)
            tag = f"#{tr.track_id} {disp_lbl} {conf_pct}%"
            draw_label_pill(panel, tag, x1, y1 - 2, color, font_scale=0.41, placed_pills=placed_pills, box_bottom_y=y2)
        else:
            color = get_category_color_bgr(tr.category_label, tr.best_class_idx)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            tag = f"#{tr.track_id} {disp_lbl} {conf_pct}%"
            draw_label_pill(panel, tag, x1, y1 - 2, color, font_scale=0.41, placed_pills=placed_pills, box_bottom_y=y2)

    return panel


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
        "Paper Baseline: Frozen MM-Grounding-DINO-T(c3) [Single-Frame Layer-6]",
        (18, 24),
        font,
        0.55,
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
        "Ours (Route 1 Zero-Shot): Markov Active WBF [Q_WBF + W_i] + Continuous Log-Odds Tracker",
        (panel_w + 18, 24),
        font,
        0.52,
        (120, 235, 150),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Tracks: {right_stats['num_tracks']}  |  Label Flips: {right_stats['committed_flips']} ({100.0*right_stats['committed_rate']:.1f}%)  |  Occluded Holds: {right_stats.get('occluded_holds', 0)}  |  Avg Views: {right_stats.get('avg_views', 2.0):.1f}",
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
        f"Video: {video_name}  |  t={timestamp_sec:04.1f}s  |  0 Trained Params  |  Prompts: [{prompt_str}]",
        (18, by),
        font,
        0.45,
        COLOR_TEXT_LIGHT,
        1,
        lineType=cv2.LINE_AA,
    )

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


def merge_wbf_cross_class_objects(
    boxes_px: np.ndarray,     # (M, 4)
    scores: np.ndarray,       # (M,)
    class_ids: np.ndarray,    # (M,)
    w_arr: np.ndarray,        # (M,)
    num_classes: int,
    min_score: float,
    merge_iou: float = 0.52,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group overlapping multi-class WBF detections on the same physical object into unified (C,) probability vectors."""
    keep = np.where(scores >= min_score)[0]
    if len(keep) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, num_classes), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    order = keep[np.argsort(-scores[keep])]
    entities: list[dict[str, Any]] = []

    for idx in order:
        bx = boxes_px[idx]
        sc = float(scores[idx])
        cid = int(class_ids[idx])
        wv = float(w_arr[idx])

        matched_e = None
        for ent in entities:
            if box_iou_xyxy_np(bx, ent["box"]) >= merge_iou:
                matched_e = ent
                break

        if matched_e is not None:
            matched_e["probs"][cid] = max(matched_e["probs"][cid], sc)
            matched_e["w"] = max(matched_e["w"], wv)
        else:
            probs = np.full((num_classes,), 0.02, dtype=np.float32)
            probs[cid] = sc
            entities.append({"box": bx.copy(), "probs": probs, "q": sc, "w": wv})

    out_boxes = np.stack([e["box"] for e in entities], axis=0).astype(np.float32)
    out_probs = np.stack([e["probs"] for e in entities], axis=0).astype(np.float32)
    out_q = np.array([e["q"] for e in entities], dtype=np.float32)
    out_w = np.array([e["w"] for e in entities], dtype=np.float32)
    return out_boxes, out_probs, out_q, out_w


def match_embeddings_for_fused_boxes(
    fused_boxes_px: np.ndarray,       # (N, 4)
    global_boxes_px: np.ndarray,      # (Q, 4)
    global_embs: np.ndarray | None,   # (Q, D)
) -> np.ndarray | None:
    """Retrieve nearest frozen Layer-6 256-D query embedding for each fused WBF box (for Visual Re-ID)."""
    if global_embs is None or len(fused_boxes_px) == 0 or len(global_boxes_px) == 0:
        return None
    out = np.zeros((len(fused_boxes_px), global_embs.shape[-1]), dtype=np.float32)
    for i, fb in enumerate(fused_boxes_px):
        best_j = 0
        best_sim = -1.0
        for j in range(len(global_boxes_px)):
            sim = box_nwd_xyxy_np(fb, global_boxes_px[j], sigma_px=16.0)
            if sim > best_sim:
                best_sim = sim
                best_j = j
        out[i] = global_embs[best_j]
    return out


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
    active_detector: MarkovActiveWBFDetector,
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
        focal_prior_threshold=args.wbf_threshold,
        assoc_threshold=0.35,
    )
    baseline_monitor = BaselineFlickerMonitor(assoc_threshold=0.35, max_missed=max(4, int(round(0.8 * out_fps))))

    raw_tmp_mp4 = out_dir / f"_raw_compare_{vpath.stem}.mp4"
    final_mp4 = out_dir / f"compare_{vpath.stem}.mp4"
    snapshot_png = out_dir / f"snapshot_{vpath.stem}.png"

    writer = cv2.VideoWriter(str(raw_tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1920, 648))

    use_fp16 = args.device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    track_histories: dict[int, list[str]] = {}
    total_views = 0
    total_occluded_holds = 0
    total_low_conf_recoveries = 0
    total_relook_rois = 0
    next_priority_rois: list[tuple[float, float, float, float]] = []
    best_snap_score = -1.0
    best_snap_frame: np.ndarray | None = None

    src_idx = 0
    processed = 0
    pbar = tqdm(total=est_frames, desc=f"Rendering {vpath.name} ({out_fps:.1f} fps, Route 1 Zero-Shot)")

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
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        # 1. Shared Global Pass (used for Left Panel Baseline AND reused inside Route 1 Active WBF!)
        g_in = extractor.prepare_inputs(pil_img, prompts, device=args.device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )
        scale_t = torch.tensor([orig_w, orig_h, orig_w, orig_h], device=g_traj.layer_boxes.device, dtype=torch.float32)

        # ---------------- LEFT PANEL: Original Paper Model (Frozen MM-G-T(c3) Single-Frame) ----------------
        raw_boxes_px = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0) * scale_t
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=prompts
        )
        raw_max, raw_cls = raw_probs.max(dim=-1)
        raw_keep = torch.where(raw_max >= args.baseline_threshold)[0]
        if raw_keep.numel() > 1:
            raw_keep = raw_keep[nms(raw_boxes_px[raw_keep], raw_max[raw_keep], 0.50)]

        base_boxes_np = raw_boxes_px[raw_keep].cpu().numpy()
        base_scores_np = raw_max[raw_keep].cpu().numpy()
        base_labels = [prompts[int(c)] for c in raw_cls[raw_keep].cpu().tolist()]
        base_flips, base_rate = baseline_monitor.step(base_boxes_np, base_labels)

        # ---------------- RIGHT PANEL: Route 1 Zero-Shot Markov Active WBF + Closed-Loop Tracker ----------------
        total_relook_rois += len(next_priority_rois)
        wbf_res = active_detector.detect(
            image=pil_img,
            text_labels=prompts,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            max_per_image=80,
            priority_rois=next_priority_rois if next_priority_rois else None,
        )
        total_views += wbf_res.num_views_run

        wbf_boxes_px = wbf_res.boxes_xyxy_norm * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
        low_thr = min(float(args.low_wbf_threshold), float(args.wbf_threshold))
        all_boxes, all_probs, all_q, all_w = merge_wbf_cross_class_objects(
            boxes_px=wbf_boxes_px,
            scores=wbf_res.scores,
            class_ids=wbf_res.class_ids,
            w_arr=wbf_res.evidence_weights_W,
            num_classes=len(prompts),
            min_score=low_thr,
            merge_iou=0.52,
        )

        # Split into High-Confidence pool (track + spawn) and Low-Confidence pool (Re-ID recovery only)
        high_mask = all_q >= float(args.wbf_threshold)
        low_mask = ~high_mask

        det_boxes = all_boxes[high_mask]
        det_probs = all_probs[high_mask]
        det_q = all_q[high_mask]
        det_w = all_w[high_mask]

        low_boxes = all_boxes[low_mask]
        low_probs = all_probs[low_mask]
        low_q = all_q[low_mask]
        low_w = all_w[low_mask]

        # Retrieve nearest frozen Layer-6 visual embeddings for global queries (lower threshold for Re-ID recovery)
        top_g = torch.where(raw_max >= 0.07)[0]
        g_boxes_sub = raw_boxes_px[top_g].cpu().numpy() if top_g.numel() > 0 else np.zeros((0, 4), dtype=np.float32)
        g_embs_sub = (
            g_traj.layer_hidden_states[0, -1, top_g].float().cpu().numpy()
            if (g_traj.layer_hidden_states is not None and top_g.numel() > 0)
            else None
        )
        det_embs = match_embeddings_for_fused_boxes(det_boxes, g_boxes_sub, g_embs_sub)
        low_embs = match_embeddings_for_fused_boxes(low_boxes, g_boxes_sub, g_embs_sub)

        tracks = tracker.step(
            boxes_xyxy=det_boxes,
            class_probs=det_probs,
            objectness_Q=det_q,
            evidence_W=det_w,
            query_embeddings=det_embs,
            dt_sec=dt_sec,
            low_boxes_xyxy=low_boxes,
            low_class_probs=low_probs,
            low_objectness_Q=low_q,
            low_evidence_W=low_w,
            low_query_embeddings=low_embs,
            frame_size_hw=(orig_h, orig_w),
        )
        next_priority_rois = tracker.get_priority_relook_rois(
            frame_size_hw=(orig_h, orig_w),
            max_rois=args.max_macro_rois,
            dt_sec=dt_sec,
        )

        # Show established tracks (seen >= 2 frames) OR confident first-frame consensus detections
        visible_tracks = [
            tr for tr in tracks if tr.seen_frames >= 2 or (tr.missed_frames == 0 and tr.last_Q >= 0.28)
        ]

        for tr in visible_tracks:
            if tr.is_low_conf_recovered:
                total_low_conf_recoveries += 1
            if tr.is_confirmed_occluded:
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
                "avg_views": total_views / float(processed + 1),
            },
            prompts_used=prompts,
        )
        writer.write(composed)

        snap_interest = (
            len(visible_tracks)
            + 2.0 * sum(1 for tr in visible_tracks if tr.is_confirmed_occluded)
            + (2.0 if processed >= max(3, est_frames // 3) else 0.0)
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
        "avg_views_per_frame": round(total_views / max(processed, 1), 2),
        "paper_baseline_flips": base_flips,
        "paper_baseline_flicker_rate": round(base_rate, 4),
        "ours_label_flips": ours_flips,
        "ours_label_flicker_rate": round(ours_rate, 4),
        "occluded_hold_steps": total_occluded_holds,
        "low_conf_recoveries": total_low_conf_recoveries,
        "relook_rois_injected": total_relook_rois,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route 1 Zero-Training Universal Open-Vocab Video Comparison.")
    parser.add_argument("--videos-dir", type=str, default=None)
    parser.add_argument(
        "--prompts",
        type=str,
        default="helmet,head",
        help="Comma-separated arbitrary open-vocabulary prompts.",
    )
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--target-fps", type=float, default=8.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--baseline-threshold", type=float, default=0.24)
    parser.add_argument("--wbf-threshold", type=float, default=0.20)
    parser.add_argument("--low-wbf-threshold", type=float, default=0.09)
    parser.add_argument("--max-macro-rois", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/comparison_videos")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()

    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not prompts:
        raise ValueError("Please specify at least one open-vocabulary prompt in --prompts.")

    videos = discover_uploaded_videos(args.videos_dir)
    if not videos:
        raise FileNotFoundError(
            "未找到 .mp4 视频文件！请在 Colab 左侧文件栏或上传按钮中上传 .mp4 视频。"
        )

    print(f"[Route 1 Zero-Shot Video] 0 Trained Params | Open-Vocab Prompts: {prompts}", flush=True)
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
    active_detector = MarkovActiveWBFDetector(
        extractor=extractor,
        device=args.device,
        enable_hflip=True,
        max_macro_rois=args.max_macro_rois,
        roi_frac=0.54,
        min_cluster_energy=0.65,
    )

    summary: dict[str, Any] = {}
    for vp in videos:
        summary[vp.name] = process_single_video(
            vpath=vp,
            prompts=prompts,
            extractor=extractor,
            active_detector=active_detector,
            args=args,
            out_dir=out_dir,
        )

    summary_path = out_dir / "route1_video_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\n================ 路线 1 零训练双栏对比视频生成完成 (总耗时 {elapsed:.1f}s) ================", flush=True)
    for vname, m in summary.items():
        print(
            f"  {vname} (Prompts: {m['prompts']}):\n"
            f"    -> 输出视频: {m['output_video']} ({m['frames_rendered']} 帧 @ {m['output_fps']} fps, 平均 {m['avg_views_per_frame']} 视角)\n"
            f"    -> 原论文模型闪烁/丢框翻转: {m['paper_baseline_flips']} 次 ({100.0*m['paper_baseline_flicker_rate']:.2f}%)\n"
            f"    -> 路线 1 升级模型标签翻转: {m['ours_label_flips']} 次 ({100.0*m['ours_label_flicker_rate']:.2f}%) | "
            f"低分Re-ID捞回: {m['low_conf_recoveries']} 次 | 闭环ROI复查: {m['relook_rois_injected']} 个 | "
            f"确认遮挡保持: {m['occluded_hold_steps']} 帧步",
            flush=True,
        )
    print("===================================================================================", flush=True)


if __name__ == "__main__":
    main()
