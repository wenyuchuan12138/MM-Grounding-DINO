"""Step 3: 2D Coupled Latent-State HMM (Depth Neural-HMM x Video CTMC) Side-by-Side Comparison.

Compares on ANY real-world video with ANY arbitrary open-vocabulary prompt list:
    - Left Panel:  Paper Baseline (Frozen MM-G-T(c3) single-frame Layer-6, verbatim labels)
    - Right Panel: Step 3 2D-HMM (42K Neural-HMM + CTMC exp(Q*dt) + s1-POMDP, verbatim labels,
                   zero yellow HOLD boxes, unified s1 feedback grid U_2D-HMM)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Subset
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY
from scripts.render_side_by_side_videos import (
    COLOR_BG_DARK,
    COLOR_CYAN,
    COLOR_PANEL_DIV,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MUTED,
    BaselineFlickerMonitor,
    compute_track_label_flips,
    discover_uploaded_videos,
    draw_dashed_rect,
    draw_label_pill,
    get_category_color_bgr,
    match_embeddings_for_fused_boxes,
    merge_wbf_cross_class_objects,
    transcode_to_h264_if_available,
)
from scripts.train_and_eval_neural_hmm import cache_neural_hmm_coco, train_neural_hmm
from scripts.train_and_eval_universal_ovd import ensure_coco_val2017, set_seed
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.hmm_decoder import (
    CTMCHMMConfig,
    CTMCHMMEntity,
    CTMCHMMVideoTracker,
    NeuralHMMPOMDPDetector,
    NeuralLatentHMMDecoder,
)
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy


def _pure_label(label: str) -> str:
    return label.strip().upper()


def render_baseline_pure_panel(
    frame_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: list[str],
    scores: np.ndarray,
    class_names: Sequence[str],
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    oh, ow = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx, sy = panel_w / float(ow), panel_h / float(oh)
    placed: list[tuple[int, int, int, int]] = []
    cls_low = [c.lower() for c in class_names]
    for box, lbl, sc in zip(boxes_xyxy, labels, scores):
        x1, y1 = int(box[0] * sx), int(box[1] * sy)
        x2, y2 = int(box[2] * sx), int(box[3] * sy)
        cid = cls_low.index(lbl.lower()) if lbl.lower() in cls_low else 0
        color = get_category_color_bgr(lbl, cid)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        draw_label_pill(panel, f"{_pure_label(lbl)} {float(sc):.2f}", x1, y1 - 2, color, font_scale=0.41, placed_pills=placed, box_bottom_y=y2)
    return panel


def render_ctmc_hmm_panel(
    frame_bgr: np.ndarray,
    entities: Sequence[CTMCHMMEntity],
    macro_rois: Sequence[tuple[float, float, float, float]] | None = None,
    panel_w: int = 960,
    panel_h: int = 540,
) -> np.ndarray:
    """Clean 2D-HMM panel: solid box when P(s2)>=P(s1), thin box when occluded; verbatim labels."""
    oh, ow = frame_bgr.shape[:2]
    panel = cv2.resize(frame_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx, sy = panel_w / float(ow), panel_h / float(oh)

    if macro_rois:
        for rx1, ry1, rx2, ry2 in macro_rois:
            p1 = (int(rx1 * panel_w), int(ry1 * panel_h))
            p2 = (int(rx2 * panel_w), int(ry2 * panel_h))
            draw_dashed_rect(panel, p1, p2, COLOR_CYAN, thickness=1, dash_len=6)

    placed: list[tuple[int, int, int, int]] = []
    ordered = sorted(entities, key=lambda e: (e.visible_prob, e.track_id), reverse=True)
    for ent in ordered:
        x1 = int(max(0.0, min(float(ow - 1), float(ent.box_xyxy[0]))) * sx)
        y1 = int(max(0.0, min(float(oh - 1), float(ent.box_xyxy[1]))) * sy)
        x2 = int(max(0.0, min(float(ow - 1), float(ent.box_xyxy[2]))) * sx)
        y2 = int(max(0.0, min(float(oh - 1), float(ent.box_xyxy[3]))) * sy)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue

        color = get_category_color_bgr(ent.category_label, ent.best_class_idx)
        thickness = 2 if ent.visible_prob >= ent.occluded_prob else 1
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        tag = f"#{ent.track_id} {_pure_label(ent.category_label)} {ent.display_score:.2f}"
        draw_label_pill(panel, tag, x1, y1 - 2, color, font_scale=0.41, placed_pills=placed, box_bottom_y=y2)
    return panel


def compose_hmm_frame(
    left_panel: np.ndarray,
    right_panel: np.ndarray,
    video_name: str,
    timestamp_sec: float,
    left_stats: dict[str, Any],
    right_stats: dict[str, Any],
    prompts: Sequence[str],
) -> np.ndarray:
    ph, pw = left_panel.shape[:2]
    hdr_h, ftr_h = 62, 46
    canvas = np.full((hdr_h + ph + ftr_h, pw * 2, 3), COLOR_BG_DARK, dtype=np.uint8)
    canvas[hdr_h : hdr_h + ph, 0:pw] = left_panel
    canvas[hdr_h : hdr_h + ph, pw : 2 * pw] = right_panel
    cv2.line(canvas, (pw, 0), (pw, hdr_h + ph), COLOR_PANEL_DIV, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Paper Baseline: Frozen MM-G-T(c3) [Single-Frame Layer-6]", (14, 24), font, 0.56, (205, 214, 228), 1, lineType=cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Boxes: {left_stats['boxes']}  |  Label Flickers/Dropouts: {left_stats['flips']} ({100.0*left_stats['rate']:.1f}%)",
        (14, 48), font, 0.44, COLOR_TEXT_MUTED, 1, lineType=cv2.LINE_AA,
    )
    cv2.putText(canvas, "Ours Step 3: 2D Coupled Latent-State HMM [42K Neural-HMM x CTMC exp(Q*dt) + s1-POMDP]", (pw + 14, 24), font, 0.52, (130, 240, 175), 1, lineType=cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Entities: {right_stats['entities']}  |  Flips: {right_stats['flips']} ({100.0*right_stats['rate']:.1f}%)  |  Views: {right_stats['avg_views']:.1f}  |  Yellow HOLD: 0",
        (pw + 14, 48), font, 0.44, COLOR_TEXT_MUTED, 1, lineType=cv2.LINE_AA,
    )

    fy = hdr_h + ph + 29
    cv2.putText(canvas, f"Video: {video_name}  |  t={timestamp_sec:04.1f}s  |  Prompts: [{', '.join(prompts)}]", (14, fy), font, 0.46, COLOR_TEXT_LIGHT, 1, lineType=cv2.LINE_AA)
    ftr_r = "Score: Calibrated EMA(Q) * HMM P(s2)  |  Solid: P(s2)>=P(s1), Thin: Occluded"
    (tw, _), _ = cv2.getTextSize(ftr_r, font, 0.42, 1)
    cv2.putText(canvas, ftr_r, (pw * 2 - tw - 14, fy), font, 0.42, COLOR_TEXT_MUTED, 1, lineType=cv2.LINE_AA)
    return canvas


def load_or_train_neural_hmm(
    extractor: LLMDetBackboneExtractor,
    ckpt_path: Path,
    data_root: Path,
    coco_train_samples: int,
    epochs: int,
    device: str,
) -> NeuralLatentHMMDecoder:
    neural_hmm = NeuralLatentHMMDecoder(d_model=256, hidden_dim=64).to(device)
    if ckpt_path.is_file():
        print(f"[Step 3] Loading trained Neural-HMM checkpoint: {ckpt_path}", flush=True)
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            neural_hmm.load_state_dict(ckpt["state_dict"], strict=True)
            neural_hmm.eval()
            return neural_hmm
        except RuntimeError as exc:
            print(f"[Step 3] Incompatible older checkpoint ({exc}); retraining Route 2.5 checkpoint...", flush=True)

    print(f"[Step 3] Checkpoint not found at {ckpt_path}; training ~42K Neural-HMM on COCO-80 ({coco_train_samples} imgs, {epochs} epochs)...", flush=True)
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=coco_train_samples + 20, shuffle_seed=2026)
    n_val_start = max(coco_train_samples - 80, int(0.85 * coco_train_samples))
    tr_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, list(range(0, n_val_start))), full_coco.class_names, 300, 2, device)
    va_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, list(range(n_val_start, coco_train_samples))), full_coco.class_names, 300, 2, device)
    train_neural_hmm(neural_hmm, tr_cache, va_cache, epochs=epochs, lr=1e-3, batch_size=8, device=device, save_path=ckpt_path)
    del tr_cache, va_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    neural_hmm.eval()
    return neural_hmm


@torch.no_grad()
def process_video_step3(
    vpath: Path,
    prompts: list[str],
    extractor: LLMDetBackboneExtractor,
    pomdp_detector: NeuralHMMPOMDPDetector,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(src_fps / args.target_fps)))
    out_fps = max(2.0, src_fps / float(stride))
    dt_sec = 1.0 / out_fps
    est_frames = max(1, (total_src + stride - 1) // stride)
    if args.max_frames:
        est_frames = min(est_frames, args.max_frames)

    base_mon = BaselineFlickerMonitor(assoc_threshold=0.35, max_missed=max(4, int(round(0.8 * out_fps))))
    ctmc_cfg = CTMCHMMConfig(
        birth_min_Q=args.birth_threshold,
        birth_min_W=args.birth_min_w,
        obs_min_Q=args.obs_threshold,
    )
    ctmc_tracker = CTMCHMMVideoTracker(class_names=prompts, config=ctmc_cfg)

    raw_mp4 = out_dir / f"_raw_hmm_{vpath.stem}.mp4"
    final_mp4 = out_dir / f"compare_hmm_{vpath.stem}.mp4"
    snap_png = out_dir / f"snapshot_hmm_{vpath.stem}.png"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1920, 648))

    use_fp16 = args.device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    temporal_s1_grid: np.ndarray | None = None
    hmm_hist: dict[int, list[str]] = {}
    total_views = 0
    best_snap_score = -1.0
    best_snap: np.ndarray | None = None

    src_idx = processed = 0
    pbar = tqdm(total=est_frames, desc=f"[Step 3 2D-HMM] {vpath.name} ({out_fps:.1f} fps)")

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
        raw_boxes_px = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0) * scale_t
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=prompts
        )
        raw_max, raw_cls = raw_probs.max(dim=-1)
        keep = torch.where(raw_max >= args.baseline_threshold)[0]
        if keep.numel() > 1:
            keep = keep[nms(raw_boxes_px[keep], raw_max[keep], 0.50)]
        b_boxes = raw_boxes_px[keep].cpu().numpy()
        b_scores = raw_max[keep].cpu().numpy()
        b_labels = [prompts[int(c)] for c in raw_cls[keep].cpu().tolist()]
        base_flips, base_rate = base_mon.step(b_boxes, b_labels)

        res = pomdp_detector.detect(
            image=pil_img,
            text_labels=prompts,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            max_per_image=80,
            temporal_s1_grid=temporal_s1_grid,
            temporal_lambda=args.temporal_lambda,
        )
        total_views += res.num_views_run

        w_boxes_px = res.boxes_xyxy_norm * np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
        det_b, det_p, det_q, det_w = merge_wbf_cross_class_objects(
            w_boxes_px, res.scores, res.class_ids, res.evidence_weights_W, len(prompts), min_score=args.obs_threshold, merge_iou=0.52
        )
        top_g = torch.where(raw_max >= 0.07)[0]
        g_b_sub = raw_boxes_px[top_g].cpu().numpy() if top_g.numel() > 0 else np.zeros((0, 4), dtype=np.float32)
        g_e_sub = (
            g_traj.layer_hidden_states[0, -1, top_g].float().cpu().numpy()
            if (g_traj.layer_hidden_states is not None and top_g.numel() > 0)
            else None
        )
        det_e = match_embeddings_for_fused_boxes(det_b, g_b_sub, g_e_sub)

        ctmc_tracker.step(det_b, det_p, det_q, det_w, det_e, dt_sec=dt_sec)
        temporal_s1_grid = ctmc_tracker.get_occluded_s1_grid((orig_h, orig_w), dt_sec=dt_sec)
        vis_entities = ctmc_tracker.visible_entities()
        for ent in vis_entities:
            hmm_hist.setdefault(ent.track_id, []).append(ent.category_label)
        hmm_flips, hmm_rate = compute_track_label_flips(hmm_hist)

        left_p = render_baseline_pure_panel(frame_bgr, b_boxes, b_labels, b_scores, prompts)
        right_p = render_ctmc_hmm_panel(frame_bgr, vis_entities, macro_rois=res.macro_rois if args.show_rois else None)
        composed = compose_hmm_frame(
            left_p,
            right_p,
            video_name=vpath.name,
            timestamp_sec=src_idx / max(src_fps, 1.0),
            left_stats={"boxes": len(b_boxes), "flips": base_flips, "rate": base_rate},
            right_stats={
                "entities": len(vis_entities),
                "flips": hmm_flips,
                "rate": hmm_rate,
                "avg_views": total_views / float(processed + 1),
            },
            prompts=prompts,
        )
        writer.write(composed)

        sc = len(vis_entities) + (2.0 if processed >= max(2, est_frames // 3) else 0.0)
        if sc > best_snap_score:
            best_snap_score = sc
            best_snap = composed.copy()

        processed += 1
        src_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()
    transcode_to_h264_if_available(raw_mp4, final_mp4)
    if best_snap is not None:
        cv2.imwrite(str(snap_png), best_snap)

    base_flips, base_rate = base_mon.total_flips_and_rate()
    hmm_flips, hmm_rate = compute_track_label_flips(hmm_hist)
    return {
        "video": vpath.name,
        "output_video": str(final_mp4),
        "snapshot": str(snap_png),
        "frames": processed,
        "avg_views": round(total_views / max(processed, 1), 2),
        "paper_flips": base_flips,
        "paper_flicker_rate": round(base_rate, 4),
        "hmm_2d_flips": hmm_flips,
        "hmm_2d_flicker_rate": round(hmm_rate, 4),
        "yellow_hold_boxes": 0,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 3: 2D Coupled Neural-HMM x CTMC Video Comparison.")
    p.add_argument("--videos-dir", type=str, default=None)
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--ckpt", type=str, default="outputs/latent_hmm_step2/best_neural_hmm.pt")
    p.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    p.add_argument("--prompts", type=str, default="helmet,head")
    p.add_argument("--target-fps", type=float, default=8.0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--baseline-threshold", type=float, default=0.24)
    p.add_argument("--birth-threshold", type=float, default=0.23)
    p.add_argument("--birth-min-w", type=float, default=0.40)
    p.add_argument("--obs-threshold", type=float, default=0.14)
    p.add_argument("--show-rois", action="store_true", default=False)
    p.add_argument("--max-macro-rois", type=int, default=2)
    p.add_argument("--temporal-lambda", type=float, default=1.4)
    p.add_argument("--belief-beta", type=float, default=-1.0, help="<0 uses learned cal_beta from Neural-HMM.")
    p.add_argument("--coco-train-samples", type=int, default=600)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=str, default="outputs/latent_hmm_step3_videos")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    videos = discover_uploaded_videos(args.videos_dir)
    if not videos:
        raise FileNotFoundError("未找到输入 .mp4 视频，请先在 Colab 左侧文件栏拖入 .mp4 视频。")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Step 3 2D-HMM] Loading frozen backbone ({spec['label']}) | Prompts: {prompts}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"], fallback_checkpoint=spec["fallback"], freeze=True, device=args.device
    )
    neural_hmm = load_or_train_neural_hmm(
        extractor, Path(args.ckpt), Path(args.data_root), args.coco_train_samples, args.epochs, args.device
    )
    eff_beta = None if args.belief_beta < 0.0 else float(args.belief_beta)
    pomdp_detector = NeuralHMMPOMDPDetector(
        extractor=extractor,
        neural_hmm=neural_hmm,
        device=args.device,
        enable_hflip=True,
        max_macro_rois=args.max_macro_rois,
        roi_frac=0.54,
        min_cluster_energy=0.45,
        belief_beta=eff_beta,
        adaptive_scale=True,
    )

    results = [process_video_step3(vp, prompts, extractor, pomdp_detector, args, out_dir) for vp in videos]
    summary_path = out_dir / "step3_video_summary.json"
    summary_path.write_text(json.dumps({"prompts": prompts, "results": results}, indent=2), encoding="utf-8")

    print(f"\n================ STEP 3: 2D COUPLED NEURAL-HMM x CTMC 视频对比完成 ({time.perf_counter()-t0:.1f}s) ================", flush=True)
    for r in results:
        print(
            f"  {r['video']}: Paper Flips={r['paper_flips']} ({100*r['paper_flicker_rate']:.2f}%) "
            f"-> 2D-HMM Flips={r['hmm_2d_flips']} ({100*r['hmm_2d_flicker_rate']:.2f}%) "
            f"| Avg Views={r['avg_views']} | Yellow HOLD=0",
            flush=True,
        )
    print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
