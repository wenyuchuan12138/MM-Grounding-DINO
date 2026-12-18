"""Standard COCO-style 4-Row Ablation Evaluation (mAP@50, mAP@50:95, Small AP_S@50, Large AP_ML@50).

Evaluates 4 progressive configurations on construction-ppe val (200 images):
    1. Baseline: Frozen LLMDet-Tiny (layer-6 boxes + raw confidence O_i)
    2. + Route 3 (V_i Re-score): Frozen boxes + Markov observability re-scoring (O_i^0.65 * V_i^0.35)
    3. + Route 3 Full (AMC-Decoder): Halting-fused & transient-refined boxes + Markov score
    4. + Route 3 + Route 2 (POMDP Active Zoom-in): Selective local ROI zoom-in (<= 2 crops/image)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm

from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_temporal.visibility_hmm import calibrate_focal_score
from src.pomdp_router.router import ActionType, POMDPActiveRouter
from src.utils.datasets import YoloDetectionDataset, load_yaml_config
from src.utils.geometry import box_cxcywh_to_xyxy


@dataclass
class DetEntry:
    image_idx: int
    score: float
    box_xyxy: np.ndarray  # (4,) normalized [0, 1]


@dataclass
class GTEntry:
    box_xyxy: np.ndarray  # (4,) normalized [0, 1]
    area: float


def _box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def compute_coco_ap_for_class(
    dets: list[DetEntry],
    gts_by_img: dict[int, list[GTEntry]],
    iou_thr: float = 0.50,
    area_range: tuple[float, float] = (0.0, 10.0),
) -> float | None:
    """Exact 101-point interpolated COCO Average Precision with pycocotools-style area ignore handling."""
    n_valid_gt = 0
    gt_boxes_map: dict[int, np.ndarray] = {}
    gt_ignore_map: dict[int, np.ndarray] = {}
    gt_matched_map: dict[int, np.ndarray] = {}

    for img_idx, gt_list in gts_by_img.items():
        if not gt_list:
            continue
        boxes = np.stack([g.box_xyxy for g in gt_list], axis=0)
        ignore = np.array([not (area_range[0] <= g.area < area_range[1]) for g in gt_list], dtype=bool)
        n_valid_gt += int((~ignore).sum())
        gt_boxes_map[img_idx] = boxes
        gt_ignore_map[img_idx] = ignore
        gt_matched_map[img_idx] = np.zeros(len(gt_list), dtype=bool)

    if n_valid_gt == 0:
        return None
    if not dets:
        return 0.0

    dets_sorted = sorted(dets, key=lambda d: d.score, reverse=True)
    tp_list: list[float] = []
    fp_list: list[float] = []

    for d in dets_sorted:
        boxes = gt_boxes_map.get(d.image_idx)
        if boxes is None:
            # Also ignore small/large out-of-range detections on negative images
            d_area = max(0.0, float(d.box_xyxy[2] - d.box_xyxy[0])) * max(0.0, float(d.box_xyxy[3] - d.box_xyxy[1]))
            if not (area_range[0] <= d_area < area_range[1]):
                continue
            tp_list.append(0.0)
            fp_list.append(1.0)
            continue

        ignore = gt_ignore_map[d.image_idx]
        matched = gt_matched_map[d.image_idx]
        ious = _box_iou_one_to_many(d.box_xyxy, boxes)

        # Match non-ignored GTs first, then ignored GTs (exact pycocotools rule)
        best_gt = -1
        best_iou = iou_thr
        for g_idx in range(len(boxes)):
            if matched[g_idx] or ignore[g_idx]:
                continue
            if ious[g_idx] >= best_iou:
                best_iou = float(ious[g_idx])
                best_gt = g_idx

        if best_gt >= 0:
            matched[best_gt] = True
            tp_list.append(1.0)
            fp_list.append(0.0)
            continue

        # Check if it matches an ignored GT
        matched_ignored = False
        for g_idx in range(len(boxes)):
            if not ignore[g_idx] or matched[g_idx]:
                continue
            if ious[g_idx] >= iou_thr:
                matched[g_idx] = True
                matched_ignored = True
                break
        if matched_ignored:
            continue

        # If unmatched and detection itself falls outside evaluated area_range, ignore it
        d_area = max(0.0, float(d.box_xyxy[2] - d.box_xyxy[0])) * max(0.0, float(d.box_xyxy[3] - d.box_xyxy[1]))
        if not (area_range[0] <= d_area < area_range[1]):
            continue

        tp_list.append(0.0)
        fp_list.append(1.0)

    if not tp_list:
        return 0.0

    tp_cum = np.cumsum(np.array(tp_list, dtype=np.float64))
    fp_cum = np.cumsum(np.array(fp_list, dtype=np.float64))
    recalls = tp_cum / float(n_valid_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Monotonically decreasing precision envelope
    for i in range(len(precisions) - 2, -1, -1):
        if precisions[i] < precisions[i + 1]:
            precisions[i] = precisions[i + 1]

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, recall_thresholds, side="left")
    interp_prec = np.array([precisions[idx] if idx < len(precisions) else 0.0 for idx in inds], dtype=np.float64)
    return float(interp_prec.mean())


def evaluate_dataset_predictions(
    dets_by_cls: dict[int, list[DetEntry]],
    gts_by_cls: dict[int, dict[int, list[GTEntry]]],
    num_classes: int,
) -> dict[str, float]:
    """Compute mAP@50, mAP@50:95, AP_S@50 (area < 0.01), and AP_ML@50 (area >= 0.01)."""
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]

    ap50_list: list[float] = []
    ap50_95_list: list[float] = []
    aps_list: list[float] = []
    apml_list: list[float] = []

    for c in range(num_classes):
        c_dets = dets_by_cls.get(c, [])
        c_gts = gts_by_cls.get(c, {})

        ap50 = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.0, 10.0))
        if ap50 is not None:
            ap50_list.append(ap50)
            ap_thrs = [
                compute_coco_ap_for_class(c_dets, c_gts, iou_thr=t, area_range=(0.0, 10.0)) or 0.0
                for t in iou_thresholds
            ]
            ap50_95_list.append(float(np.mean(ap_thrs)))

        ap_s = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.0, 0.01))
        if ap_s is not None:
            aps_list.append(ap_s)

        ap_ml = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.01, 10.0))
        if ap_ml is not None:
            apml_list.append(ap_ml)

    return {
        "mAP50": round(100.0 * float(np.mean(ap50_list)) if ap50_list else 0.0, 2),
        "mAP50_95": round(100.0 * float(np.mean(ap50_95_list)) if ap50_95_list else 0.0, 2),
        "AP_Small_50": round(100.0 * float(np.mean(aps_list)) if aps_list else 0.0, 2),
        "AP_MedLarge_50": round(100.0 * float(np.mean(apml_list)) if apml_list else 0.0, 2),
    }


def _collect_per_class_dets(
    boxes_xyxy_norm: torch.Tensor,  # (Q, 4)
    class_scores: torch.Tensor,     # (Q, C)
    image_idx: int,
    dest: dict[int, list[DetEntry]],
    min_score: float = 0.05,
    nms_iou: float = 0.60,
    max_per_image: int = 100,
    extra_boxes_per_cls: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> None:
    num_classes = class_scores.shape[1]
    img_candidates: list[tuple[int, float, np.ndarray]] = []

    for c in range(num_classes):
        sc = class_scores[:, c]
        keep = torch.where(sc >= min_score)[0]
        b_c = boxes_xyxy_norm[keep]
        s_c = sc[keep]

        if extra_boxes_per_cls is not None and c in extra_boxes_per_cls:
            eb, es = extra_boxes_per_cls[c]
            if eb.numel() > 0:
                b_c = torch.cat([b_c, eb], dim=0)
                s_c = torch.cat([s_c, es], dim=0)

        if b_c.shape[0] == 0:
            continue
        if b_c.shape[0] > 1:
            nms_keep = nms(b_c, s_c, nms_iou)
            b_c = b_c[nms_keep]
            s_c = s_c[nms_keep]

        b_np = b_c.cpu().numpy()
        s_np = s_c.cpu().numpy()
        for k in range(len(s_np)):
            img_candidates.append((c, float(s_np[k]), b_np[k]))

    img_candidates.sort(key=lambda x: x[1], reverse=True)
    for c, score_val, box_np in img_candidates[:max_per_image]:
        dest.setdefault(c, []).append(DetEntry(image_idx=image_idx, score=score_val, box_xyxy=box_np))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 4-row COCO mAP ablation on construction-ppe val.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--amc-checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--markov-gamma", type=float, default=0.35, help="Exponent weight on V_i in O^(1-g) * V^g.")
    parser.add_argument("--max-zooms-per-image", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/ablation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    dataset_root = args.dataset_root or cfg["data"]["construction_ppe_root"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = YoloDetectionDataset(dataset_root, split=args.split, max_samples=args.max_samples)
    num_classes = len(dataset.class_names)

    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=cfg["model"]["checkpoint"],
        fallback_checkpoint=cfg["model"].get("fallback_checkpoint"),
        freeze=True,
        device=args.device,
    )
    amc_cfg = cfg["amc_decoder"]
    amc_decoder = AMCDecoder(
        d_model=int(cfg["model"]["d_model"]),
        hidden_dim=int(amc_cfg["hidden_dim"]),
        absorption_threshold=float(amc_cfg["absorption_threshold"]),
        enable_transient_refiner=bool(amc_cfg["enable_transient_refiner"]),
        refiner_hidden_dim=int(amc_cfg["refiner_hidden_dim"]),
    ).to(args.device)

    ckpt = torch.load(args.amc_checkpoint, map_location=args.device)
    amc_decoder.load_state_dict(ckpt["amc_decoder_state_dict"])
    amc_decoder.eval()
    print(f"[Ablation] Loaded trained AMC-Decoder checkpoint (epoch={ckpt.get('epoch')})", flush=True)

    p_cfg = cfg["pomdp_router"]
    router = POMDPActiveRouter(
        cost_accept=float(p_cfg["cost_accept"]),
        cost_zoom_in=float(p_cfg["cost_zoom_in"]),
        cost_vlm_verify=float(p_cfg["cost_vlm_verify"]),
        eig_weight=float(p_cfg["eig_weight"]),
        zoom_expected_observability=float(p_cfg["zoom_expected_observability"]),
        vlm_expected_observability=float(p_cfg["vlm_expected_observability"]),
        small_area_threshold=float(p_cfg["small_area_threshold"]),
        zoom_crop_scale=2.6,
        zoom_min_size_px=220,
    )

    gts_by_cls: dict[int, dict[int, list[GTEntry]]] = {}
    dets_row1: dict[int, list[DetEntry]] = {}
    dets_row2: dict[int, list[DetEntry]] = {}
    dets_row3: dict[int, list[DetEntry]] = {}
    dets_row4: dict[int, list[DetEntry]] = {}

    use_fp16 = args.device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    gamma = float(args.markov_gamma)
    total_zoom_crops = 0

    for img_idx, sample in enumerate(tqdm(dataset, desc="Evaluating 4-row mAP ablation")):
        w, h = sample.image_size
        gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
        gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
        for k, cid in enumerate(sample.class_ids.tolist()):
            gts_by_cls.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k]))
            )

        inputs = extractor.prepare_inputs(sample.image, sample.class_names, device=args.device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
        amc_out = amc_decoder(traj)

        # Row 1: Raw layer-6 boxes + raw layer-6 phrase scores
        raw_boxes_xyxy = box_cxcywh_to_xyxy(traj.layer_boxes[0, -1]).clamp(0.0, 1.0)
        raw_phrase_scores = extractor.aggregate_phrase_scores(
            traj.layer_logits[0, -1], traj.input_ids, tokenizer=tokenizer, text_labels=sample.class_names
        )
        _collect_per_class_dets(raw_boxes_xyxy, raw_phrase_scores, img_idx, dets_row1)

        # Row 2: Raw layer-6 boxes + Markov observability re-scoring O^(1-g) * V^g
        v_col = amc_out.observability[0].unsqueeze(-1).clamp(1e-4, 1.0)
        rescore_row2 = (raw_phrase_scores.clamp(1e-6, 1.0) ** (1.0 - gamma)) * (v_col ** gamma)
        _collect_per_class_dets(raw_boxes_xyxy, rescore_row2, img_idx, dets_row2)

        # Row 3: AMC-Decoder halting-fused & transient-refined boxes + refined Markov score
        amc_boxes_xyxy = box_cxcywh_to_xyxy(amc_out.final_boxes[0]).clamp(0.0, 1.0)
        amc_phrase_scores = extractor.aggregate_phrase_scores(
            amc_out.final_logits[0], traj.input_ids, tokenizer=tokenizer, text_labels=sample.class_names
        )
        rescore_row3 = (amc_phrase_scores.clamp(1e-6, 1.0) ** (1.0 - gamma)) * (v_col ** gamma)
        _collect_per_class_dets(amc_boxes_xyxy, rescore_row3, img_idx, dets_row3)

        # Row 4: POMDP Active Zoom-in on uncertain small detections (<= max_zooms_per_image crops)
        peak_raw, _ = amc_phrase_scores.max(dim=-1)
        cand_mask = torch.where((peak_raw >= 0.16) & (peak_raw <= 0.48))[0]
        zoom_cands: list[tuple[float, np.ndarray]] = []
        if cand_mask.numel() > 0:
            c_boxes = amc_boxes_xyxy[cand_mask]
            c_scores = peak_raw[cand_mask]
            if c_boxes.shape[0] > 1:
                c_keep = nms(c_boxes, c_scores, 0.45)
                cand_mask = cand_mask[c_keep]
            for q_i in cand_mask.tolist():
                bx = amc_boxes_xyxy[q_i].cpu().numpy()
                area_q = max(0.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                bel_q = calibrate_focal_score(float(peak_raw[q_i].item()), center_threshold=0.30, temperature=0.35)
                vis_q = float(amc_out.observability[0, q_i].item())
                dec = router.decide(belief_present=bel_q, observability=vis_q, norm_box_area=area_q)
                if dec.action == ActionType.ACTIVE_ZOOM_IN:
                    zoom_cands.append((dec.expected_utility, bx * np.array([w, h, w, h], dtype=np.float32)))

        zoom_cands.sort(key=lambda x: x[0], reverse=True)
        extra_per_cls: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

        for _, px_box in zoom_cands[: args.max_zooms_per_image]:
            cx1, cy1, cx2, cy2 = router.compute_zoom_crop_box(px_box, w, h)
            cw = float(cx2 - cx1)
            ch = float(cy2 - cy1)
            if cw < 16 or ch < 16:
                continue
            total_zoom_crops += 1
            roi_img = sample.image.crop((cx1, cy1, cx2, cy2))
            z_inputs = extractor.prepare_inputs(roi_img, sample.class_names, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_traj = extractor(
                    pixel_values=z_inputs["pixel_values"],
                    input_ids=z_inputs["input_ids"],
                    token_type_ids=z_inputs.get("token_type_ids"),
                    attention_mask=z_inputs.get("attention_mask"),
                    pixel_mask=z_inputs.get("pixel_mask"),
                )
            z_amc = amc_decoder(z_traj)
            z_boxes_crop = box_cxcywh_to_xyxy(z_amc.final_boxes[0]).clamp(0.0, 1.0)
            z_phrase = extractor.aggregate_phrase_scores(
                z_amc.final_logits[0], z_traj.input_ids, tokenizer=tokenizer, text_labels=sample.class_names
            )
            z_v = z_amc.observability[0].unsqueeze(-1).clamp(1e-4, 1.0)
            z_joint = (z_phrase.clamp(1e-6, 1.0) ** (1.0 - gamma)) * (z_v ** gamma)

            # Filter out boxes truncated by internal crop borders & focus on small objects
            not_left_cut = (cx1 == 0) | (z_boxes_crop[:, 0] > 0.02)
            not_top_cut = (cy1 == 0) | (z_boxes_crop[:, 1] > 0.02)
            not_right_cut = (cx2 == w) | (z_boxes_crop[:, 2] < 0.98)
            not_bot_cut = (cy2 == h) | (z_boxes_crop[:, 3] < 0.98)
            valid_crop_box = not_left_cut & not_top_cut & not_right_cut & not_bot_cut

            # Map normalized crop boxes back to normalized full-image coordinates
            mapped_x1 = (cx1 + z_boxes_crop[:, 0] * cw) / float(w)
            mapped_y1 = (cy1 + z_boxes_crop[:, 1] * ch) / float(h)
            mapped_x2 = (cx1 + z_boxes_crop[:, 2] * cw) / float(w)
            mapped_y2 = (cy1 + z_boxes_crop[:, 3] * ch) / float(h)
            mapped_boxes = torch.stack([mapped_x1, mapped_y1, mapped_x2, mapped_y2], dim=-1).clamp(0.0, 1.0)
            mapped_area = (mapped_boxes[:, 2] - mapped_boxes[:, 0]) * (mapped_boxes[:, 3] - mapped_boxes[:, 1])
            small_valid = valid_crop_box & (mapped_area < 0.02)

            for c in range(num_classes):
                z_sc = z_joint[:, c]
                z_keep = torch.where(small_valid & (z_sc >= 0.24))[0]
                if z_keep.numel() > 0:
                    extra_per_cls.setdefault(c, []).append((mapped_boxes[z_keep], z_sc[z_keep]))

        merged_extra = {
            c: (torch.cat([p[0] for p in pairs], dim=0), torch.cat([p[1] for p in pairs], dim=0))
            for c, pairs in extra_per_cls.items()
        }
        _collect_per_class_dets(
            amc_boxes_xyxy, rescore_row3, img_idx, dets_row4, extra_boxes_per_cls=merged_extra
        )

    summary = {
        "1_baseline_frozen_llmdet_tiny": evaluate_dataset_predictions(dets_row1, gts_by_cls, num_classes),
        "2_route3_markov_V_rescoring": evaluate_dataset_predictions(dets_row2, gts_by_cls, num_classes),
        "3_route3_full_amc_decoder": evaluate_dataset_predictions(dets_row3, gts_by_cls, num_classes),
        "4_route3_plus_pomdp_active_zoom": {
            **evaluate_dataset_predictions(dets_row4, gts_by_cls, num_classes),
            "avg_zoom_crops_per_image": round(total_zoom_crops / max(len(dataset), 1), 2),
        },
    }

    out_path = out_dir / "map_ablation_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ 4-ROW COCO mAP ABLATION TABLE ================", flush=True)
    print(f"{'Method':<40} | {'mAP@50':>7} | {'mAP@50:95':>9} | {'AP_S@50':>8} | {'AP_ML@50':>8}", flush=True)
    print("-" * 84, flush=True)
    for name, m in summary.items():
        print(
            f"{name:<40} | {m['mAP50']:>7.2f} | {m['mAP50_95']:>9.2f} | "
            f"{m['AP_Small_50']:>8.2f} | {m['AP_MedLarge_50']:>8.2f}",
            flush=True,
        )
    print("===============================================================", flush=True)


if __name__ == "__main__":
    main()
