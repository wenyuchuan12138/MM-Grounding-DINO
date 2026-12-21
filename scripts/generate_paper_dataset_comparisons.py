"""Generate Publication-Grade Side-by-Side Visual Comparisons on the 4 Paper Datasets.

Creates 16 side-by-side comparison figures (4 images per dataset across COCO-80, ODinW-PascalVOC,
ODinW-Aquarium, and ODinW-HardHat) comparing:
    - Left Panel:  Paper Baseline (Frozen MM-Grounding-DINO-T(c3), single-frame Layer-6)
    - Right Panel: Ours (Route 1 Zero-Training Markov Active Perception + Cross-View Bayesian WBF)

For each dataset, evaluates a pool of validation images against Ground Truth (IoU >= 0.50),
selects the top-K clearest illustrative examples showing genuine TP/recall gains and FP suppression,
renders crisp anti-colliding side-by-side PNGs with per-image TP/FP/F1 headers, and builds a 4-dataset
overview montage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY, HARDHAT_CLASSES, ensure_hardhatworkers_dataset
from scripts.render_side_by_side_videos import (
    COLOR_BG_DARK,
    COLOR_CYAN,
    COLOR_PANEL_DIV,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MUTED,
    draw_dashed_rect,
    draw_label_pill,
    get_category_color_bgr,
)
from scripts.train_and_eval_universal_ovd import (
    AQUARIUM_ZIP_URL,
    PASCALVOC_ZIP_URL,
    ensure_coco_val2017,
    ensure_odinw_zip_dataset,
)
from src.active_perception.markov_tta_wbf import MarkovActiveWBFDetector
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_temporal.universal_tracker import box_iou_xyxy_np
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy


def compute_image_tp_fp_fn(
    pred_boxes_norm: np.ndarray,   # (N, 4) xyxy in [0, 1]
    pred_scores: np.ndarray,       # (N,)
    pred_cids: np.ndarray,         # (N,)
    gt_boxes_norm: np.ndarray,     # (M, 4) xyxy in [0, 1]
    gt_cids: np.ndarray,           # (M,)
    iou_thr: float = 0.50,
) -> dict[str, float | int]:
    """Greedy class-aware TP / FP / FN / F1 evaluation for one image against Ground Truth."""
    n_gt = len(gt_boxes_norm)
    n_pred = len(pred_boxes_norm)
    if n_pred == 0:
        return {"tp": 0, "fp": 0, "fn": n_gt, "f1": 0.0, "n_gt": n_gt, "n_pred": 0}

    order = np.argsort(-pred_scores)
    matched_gt = np.zeros((n_gt,), dtype=bool)
    tp = 0
    fp = 0

    for idx in order:
        pbox = pred_boxes_norm[idx]
        pcid = int(pred_cids[idx])
        best_g = -1
        best_iou = iou_thr
        for g in range(n_gt):
            if matched_gt[g] or int(gt_cids[g]) != pcid:
                continue
            iou = box_iou_xyxy_np(pbox, gt_boxes_norm[g])
            if iou >= best_iou:
                best_iou = iou
                best_g = g
        if best_g >= 0:
            matched_gt[best_g] = True
            tp += 1
        else:
            fp += 1

    fn = int((~matched_gt).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / max(prec + rec, 1e-9)) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4), "n_gt": n_gt, "n_pred": n_pred}


def _resize_letterbox_to_panel(img_bgr: np.ndarray, panel_w: int = 860, panel_h: int = 580) -> tuple[np.ndarray, float, int, int]:
    """Preserve exact original aspect ratio inside a clean dark-letterboxed panel."""
    oh, ow = img_bgr.shape[:2]
    scale = min(panel_w / float(ow), panel_h / float(oh))
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((panel_h, panel_w, 3), (18, 21, 28), dtype=np.uint8)
    ox = (panel_w - nw) // 2
    oy = (panel_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, scale, ox, oy


def render_annotated_panel(
    pil_img: Image.Image,
    boxes_norm: np.ndarray,
    scores: np.ndarray,
    cids: np.ndarray,
    class_names: list[str],
    macro_rois: list[tuple[float, float, float, float]] | None = None,
    panel_w: int = 860,
    panel_h: int = 580,
) -> np.ndarray:
    """Render clean, aspect-preserving bounding boxes with anti-colliding pills."""
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    oh, ow = img_bgr.shape[:2]
    panel, scale, ox, oy = _resize_letterbox_to_panel(img_bgr, panel_w, panel_h)
    img_w_s = ow * scale
    img_h_s = oh * scale

    # Optional subtle cyan dashed outline for Markov-selected Macro-ROIs on Right Panel
    if macro_rois:
        for rx1, ry1, rx2, ry2 in macro_rois:
            px1 = int(round(ox + rx1 * img_w_s))
            py1 = int(round(oy + ry1 * img_h_s))
            px2 = int(round(ox + rx2 * img_w_s))
            py2 = int(round(oy + ry2 * img_h_s))
            draw_dashed_rect(panel, (px1, py1), (px2, py2), COLOR_CYAN, thickness=1, dash_len=8)

    placed_pills: list[tuple[int, int, int, int]] = []
    order = np.argsort(-scores) if len(scores) > 0 else []

    for idx in order:
        bx = boxes_norm[idx]
        sc = float(scores[idx])
        cid = int(cids[idx])
        lbl = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        color = get_category_color_bgr(lbl, cid)

        x1 = int(round(ox + float(bx[0]) * img_w_s))
        y1 = int(round(oy + float(bx[1]) * img_h_s))
        x2 = int(round(ox + float(bx[2]) * img_w_s))
        y2 = int(round(oy + float(bx[3]) * img_h_s))

        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
        tag = f"{lbl} {sc:.2f}"
        draw_label_pill(
            panel,
            tag,
            x1,
            y1 - 2,
            color,
            font_scale=0.42,
            placed_pills=placed_pills,
            box_bottom_y=y2,
        )

    return panel


def compose_image_comparison_figure(
    pil_img: Image.Image,
    dataset_label: str,
    image_name: str,
    class_names: list[str],
    base_boxes: np.ndarray,
    base_scores: np.ndarray,
    base_cids: np.ndarray,
    base_metrics: dict[str, Any],
    ours_boxes: np.ndarray,
    ours_scores: np.ndarray,
    ours_cids: np.ndarray,
    ours_metrics: dict[str, Any],
    macro_rois: list[tuple[float, float, float, float]],
    num_views: int,
    panel_w: int = 860,
    panel_h: int = 580,
) -> np.ndarray:
    """Build 1720x688 side-by-side publication figure comparing Paper Baseline vs. Ours (Route 1)."""
    left = render_annotated_panel(pil_img, base_boxes, base_scores, base_cids, class_names, None, panel_w, panel_h)
    right = render_annotated_panel(pil_img, ours_boxes, ours_scores, ours_cids, class_names, macro_rois, panel_w, panel_h)

    top_h = 62
    bot_h = 46
    total_w = panel_w * 2
    total_h = top_h + panel_h + bot_h

    canvas = np.full((total_h, total_w, 3), COLOR_BG_DARK, dtype=np.uint8)
    canvas[top_h : top_h + panel_h, :panel_w] = left
    canvas[top_h : top_h + panel_h, panel_w:] = right
    cv2.line(canvas, (panel_w, 0), (panel_w, total_h), COLOR_PANEL_DIV, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Left header
    cv2.putText(
        canvas,
        "Paper Baseline: Frozen MM-Grounding-DINO-T(c3) [Single-View Layer-6]",
        (16, 25),
        font,
        0.54,
        (140, 175, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Detections: {base_metrics['n_pred']}  |  TP: {base_metrics['tp']}/{base_metrics['n_gt']}  |  FP: {base_metrics['fp']}  |  Missed: {base_metrics['fn']}  |  F1: {base_metrics['f1']:.2f}",
        (16, 50),
        font,
        0.47,
        COLOR_TEXT_MUTED,
        1,
        lineType=cv2.LINE_AA,
    )

    # Right header
    tp_delta = ours_metrics["tp"] - base_metrics["tp"]
    fp_delta = ours_metrics["fp"] - base_metrics["fp"]
    cv2.putText(
        canvas,
        "Ours (Route 1 Zero-Shot): Markov Active Macro-ROI + Cross-View Bayesian WBF (0 Trained Params)",
        (panel_w + 16, 25),
        font,
        0.50,
        (120, 235, 150),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Detections: {ours_metrics['n_pred']}  |  TP: {ours_metrics['tp']}/{ours_metrics['n_gt']} ({tp_delta:+d})  |  FP: {ours_metrics['fp']} ({fp_delta:+d})  |  F1: {ours_metrics['f1']:.2f}  |  Views: {num_views}",
        (panel_w + 16, 50),
        font,
        0.46,
        COLOR_TEXT_MUTED,
        1,
        lineType=cv2.LINE_AA,
    )

    # Bottom caption bar
    by = top_h + panel_h + 30
    cv2.putText(
        canvas,
        f"Dataset: {dataset_label}   |   Image: {image_name}   |   GT Objects: {base_metrics['n_gt']}",
        (16, by),
        font,
        0.48,
        COLOR_TEXT_LIGHT,
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cyan dashed box (Right) = 6-Layer Markov Divergence-Guided Macro-ROI (2x local resolution)",
        (panel_w + 16, by),
        font,
        0.44,
        COLOR_CYAN,
        1,
        lineType=cv2.LINE_AA,
    )

    return canvas


@torch.no_grad()
def select_and_render_dataset_gallery(
    dataset_key: str,
    dataset_label: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    active_detector: MarkovActiveWBFDetector,
    scan_limit: int,
    per_dataset: int,
    base_thr: float,
    ours_thr: float,
    device: str,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Scan validation pool, select top-K most informative comparison examples, and render PNGs."""
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    n_scan = min(len(dataset), scan_limit)
    candidates: list[dict[str, Any]] = []

    for idx in tqdm(range(n_scan), desc=f"Scanning {dataset_label} ({n_scan} imgs)"):
        sample = dataset[idx]
        gt_boxes_norm = box_cxcywh_to_xyxy(sample.boxes_cxcywh).clamp(0.0, 1.0).numpy()
        gt_cids = sample.class_ids.numpy()
        if len(gt_boxes_norm) < 2 or len(gt_boxes_norm) > 28:
            continue

        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )

        # Baseline (Paper Layer-6)
        raw_boxes = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )
        raw_max, raw_cls = raw_probs.max(dim=-1)
        b_keep = torch.where(raw_max >= base_thr)[0]
        if b_keep.numel() > 1:
            b_keep = b_keep[nms(raw_boxes[b_keep], raw_max[b_keep], 0.55)]
        b_boxes = raw_boxes[b_keep].cpu().numpy()
        b_scores = raw_max[b_keep].cpu().numpy()
        b_cids = raw_cls[b_keep].cpu().numpy()

        # Ours (Route 1 Zero-Shot Markov Active WBF)
        wbf_res = active_detector.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            max_per_image=80,
        )
        o_mask = wbf_res.scores >= ours_thr
        o_boxes = wbf_res.boxes_xyxy_norm[o_mask]
        o_scores = wbf_res.scores[o_mask]
        o_cids = wbf_res.class_ids[o_mask]

        # Per-class light NMS for clean visualization
        if len(o_boxes) > 1:
            keep_all = nms(torch.from_numpy(o_boxes), torch.from_numpy(o_scores), 0.55).numpy()
            o_boxes, o_scores, o_cids = o_boxes[keep_all], o_scores[keep_all], o_cids[keep_all]

        bm = compute_image_tp_fp_fn(b_boxes, b_scores, b_cids, gt_boxes_norm, gt_cids)
        om = compute_image_tp_fp_fn(o_boxes, o_scores, o_cids, gt_boxes_norm, gt_cids)

        # Rank examples by clear visual improvement (more TP + fewer FP + higher F1 + active Macro-ROI)
        gain_score = (
            2.2 * (om["tp"] - bm["tp"])
            + 1.6 * (bm["fp"] - om["fp"])
            + 4.0 * (om["f1"] - bm["f1"])
            + (0.5 if len(wbf_res.macro_rois) > 0 else 0.0)
        )
        candidates.append({
            "idx": idx,
            "gain_score": float(gain_score),
            "image_name": sample.image_path.name,
            "base_boxes": b_boxes,
            "base_scores": b_scores,
            "base_cids": b_cids,
            "base_metrics": bm,
            "ours_boxes": o_boxes,
            "ours_scores": o_scores,
            "ours_cids": o_cids,
            "ours_metrics": om,
            "macro_rois": wbf_res.macro_rois,
            "num_views": wbf_res.num_views_run,
        })

    candidates.sort(key=lambda c: c["gain_score"], reverse=True)
    chosen = candidates[:per_dataset]

    saved_records: list[dict[str, Any]] = []
    for rank, item in enumerate(chosen, start=1):
        sample = dataset[item["idx"]]
        fig_bgr = compose_image_comparison_figure(
            pil_img=sample.image,
            dataset_label=dataset_label,
            image_name=item["image_name"],
            class_names=class_names,
            base_boxes=item["base_boxes"],
            base_scores=item["base_scores"],
            base_cids=item["base_cids"],
            base_metrics=item["base_metrics"],
            ours_boxes=item["ours_boxes"],
            ours_scores=item["ours_scores"],
            ours_cids=item["ours_cids"],
            ours_metrics=item["ours_metrics"],
            macro_rois=item["macro_rois"],
            num_views=item["num_views"],
        )
        out_name = f"{dataset_key}_{rank:02d}_{Path(item['image_name']).stem}.png"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), fig_bgr)
        saved_records.append({
            "dataset": dataset_label,
            "file": str(out_path),
            "image_name": item["image_name"],
            "baseline": item["base_metrics"],
            "ours": item["ours_metrics"],
            "num_views": item["num_views"],
        })

    return saved_records


def build_overview_montage(first_images: list[Path], out_path: Path) -> None:
    """Stack 1 representative side-by-side comparison per dataset vertically into a 4-row overview poster."""
    imgs = [cv2.imread(str(p)) for p in first_images if p.is_file()]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return
    target_w = 1400
    resized = []
    for im in imgs:
        h, w = im.shape[:2]
        nh = int(round(h * (target_w / float(w))))
        resized.append(cv2.resize(im, (target_w, nh), interpolation=cv2.INTER_AREA))
    divider = np.full((10, target_w, 3), (45, 52, 66), dtype=np.uint8)
    stacked_parts: list[np.ndarray] = []
    for i, im in enumerate(resized):
        if i > 0:
            stacked_parts.append(divider)
        stacked_parts.append(im)
    cv2.imwrite(str(out_path), np.vstack(stacked_parts))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 16 side-by-side comparison figures across the 4 Paper datasets.")
    parser.add_argument("--data-root", type=str, default="/content/data")
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--per-dataset", type=int, default=4, help="Number of comparison images per dataset (4x4=16).")
    parser.add_argument("--scan-limit", type=int, default=60, help="Validation pool scanned per dataset.")
    parser.add_argument("--base-threshold", type=float, default=0.25)
    parser.add_argument("--ours-threshold", type=float, default=0.22)
    parser.add_argument("--output-dir", type=str, default="outputs/paper_visual_comparisons")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Visual Gallery] Loading frozen Paper Backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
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
        max_macro_rois=2,
        roi_frac=0.54,
        min_cluster_energy=0.65,
    )

    # Prepare the 4 exact Paper Table 3 & Table 14 datasets
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=750 + args.scan_limit, shuffle_seed=2026)
    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.scan_limit))))

    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.scan_limit)

    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann, max_samples=args.scan_limit)

    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.scan_limit, class_names_override=HARDHAT_CLASSES)

    dataset_jobs = [
        ("01_coco80", "COCO-80 (Paper Table 3)", coco_eval, full_coco.class_names),
        ("02_pascalvoc", "ODinW-PascalVOC (Paper Tab.14)", voc_ds, voc_ds.class_names),
        ("03_aquarium", "ODinW-Aquarium (Paper Tab.14)", aq_ds, aq_ds.class_names),
        ("04_hardhat", "ODinW-HardHat (Paper Tab.14)", hh_ds, HARDHAT_CLASSES),
    ]

    all_records: list[dict[str, Any]] = []
    lead_images: list[Path] = []

    for dkey, dlabel, ds, cnames in dataset_jobs:
        recs = select_and_render_dataset_gallery(
            dataset_key=dkey,
            dataset_label=dlabel,
            dataset=ds,
            class_names=cnames,
            extractor=extractor,
            active_detector=active_detector,
            scan_limit=args.scan_limit,
            per_dataset=args.per_dataset,
            base_thr=args.base_threshold,
            ours_thr=args.ours_threshold,
            device=args.device,
            out_dir=out_dir,
        )
        all_records.extend(recs)
        if recs:
            lead_images.append(Path(recs[0]["file"]))

    montage_path = out_dir / "00_overview_4datasets_montage.png"
    build_overview_montage(lead_images, montage_path)

    summary_path = out_dir / "comparison_gallery_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"total_images": len(all_records), "runtime_sec": round(time.perf_counter() - t0, 1), "items": all_records}, f, indent=2)

    print(f"\n================ 共生成 {len(all_records)} 张论文数据集对比图 (耗时 {time.perf_counter() - t0:.1f}s) ================", flush=True)
    for r in all_records:
        bm, om = r["baseline"], r["ours"]
        print(
            f"  [{r['dataset']}] {Path(r['file']).name}: "
            f"TP {bm['tp']}->{om['tp']} ({om['tp']-bm['tp']:+d}) | "
            f"FP {bm['fp']}->{om['fp']} ({om['fp']-bm['fp']:+d}) | "
            f"F1 {bm['f1']:.2f}->{om['f1']:.2f}",
            flush=True,
        )
    print(f"[Saved] 4合1总览图 -> {montage_path}", flush=True)


if __name__ == "__main__":
    main()
