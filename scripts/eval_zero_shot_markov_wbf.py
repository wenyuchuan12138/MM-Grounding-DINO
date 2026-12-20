"""Route 1 Benchmark: Zero-Training Markov Active Perception + Cross-View WBF vs. Paper Table 3 & Table 14.

Evaluates 0-trained-parameter, 100% pure Zero-Shot Generalist Open-Vocabulary detection across
the exact same 4 benchmarks and object categories reported in Zhao et al., MM-Grounding-DINO
(arXiv:2401.02361v2):
    1. COCO-80 (Paper Table 3, 80 everyday classes)
    2. ODinW35 PascalVOC (Paper Table 14, 20 everyday classes)
    3. ODinW35 Aquarium (Paper Table 14, 7 underwater marine classes)
    4. ODinW35 HardHatWorkers (Paper Table 14, 3 workplace safety classes)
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from scripts.eval_ablation_map import DetEntry, GTEntry
from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY, HARDHAT_CLASSES, ensure_hardhatworkers_dataset
from scripts.train_and_eval_universal_ovd import (
    AQUARIUM_ZIP_URL,
    PAPER_MMG_C3_REFERENCE,
    PASCALVOC_ZIP_URL,
    _collect_dets,
    _compute_ap_suite,
    ensure_coco_val2017,
    ensure_odinw_zip_dataset,
)
from src.active_perception.markov_tta_wbf import MarkovActiveWBFDetector
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy


@torch.no_grad()
def evaluate_benchmark_zero_shot(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    active_detector: MarkovActiveWBFDetector,
    device: str,
) -> dict[str, Any]:
    """Compare Frozen Paper Baseline (1 view) vs. Zero-Shot Markov Active WBF (adaptive multi-view)."""
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_base: dict[int, list[DetEntry]] = {}
    dets_wbf: dict[int, list[DetEntry]] = {}
    total_views = 0
    total_rois = 0

    for img_idx in tqdm(range(len(dataset)), desc=f"[Zero-Shot Route 1] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
        gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
        for k, cid in enumerate(sample.class_ids.tolist()):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k]))
            )

        # 1. Shared Global Pass (reused by both Baseline and Markov Active WBF!)
        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )

        # Baseline (Frozen Layer-6 Global)
        raw_boxes = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )
        _collect_dets(raw_boxes, raw_probs, img_idx, dets_base)

        # Route 1: Zero-Training Markov Epistemic Divergence -> Macro-ROI + Flip -> Bayesian WBF
        wbf_res = active_detector.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            max_per_image=100,
        )
        total_views += wbf_res.num_views_run
        total_rois += len(wbf_res.macro_rois)

        for k in range(len(wbf_res.scores)):
            cid = int(wbf_res.class_ids[k])
            dets_wbf.setdefault(cid, []).append(
                DetEntry(image_idx=img_idx, score=float(wbf_res.scores[k]), box_xyxy=wbf_res.boxes_xyxy_norm[k])
            )

    n_imgs = max(len(dataset), 1)
    return {
        "frozen_baseline": _compute_ap_suite(dets_base, gts, len(class_names)),
        "markov_active_wbf_ours": _compute_ap_suite(dets_wbf, gts, len(class_names)),
        "avg_views_per_image": round(total_views / float(n_imgs), 2),
        "avg_macro_rois_per_image": round(total_rois / float(n_imgs), 2),
    }


def save_route1_comparison_chart(summary: dict[str, Any], out_png: Path) -> None:
    domains = list(summary["benchmarks"].keys())
    base_ap = [summary["benchmarks"][d]["frozen_baseline"]["mAP50_95"] for d in domains]
    ours_ap = [summary["benchmarks"][d]["markov_active_wbf_ours"]["mAP50_95"] for d in domains]
    base_s = [summary["benchmarks"][d]["frozen_baseline"]["AP_Small_50"] for d in domains]
    ours_s = [summary["benchmarks"][d]["markov_active_wbf_ours"]["AP_Small_50"] for d in domains]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))
    x = np.arange(len(domains))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, base_ap, width=w, color="#4c78a8", label="Frozen Paper Baseline (MM-G-T c3)")
    b2 = axes[0].bar(x + w / 2, ours_ap, width=w, color="#e45756", label="Zero-Shot Markov Active WBF (Ours, 0 Trained Params)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(domains, rotation=12, ha="right", fontsize=9)
    axes[0].set_ylabel("COCO box AP (mAP@50:95, %)")
    axes[0].set_title("Pure Zero-Shot Generalization vs. Paper Table 3 & Table 14")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    b3 = axes[1].bar(x - w / 2, base_s, width=w, color="#72b7b2", label="Frozen Paper Baseline")
    b4 = axes[1].bar(x + w / 2, ours_s, width=w, color="#f58518", label="Zero-Shot Markov Active WBF (Ours)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(domains, rotation=12, ha="right", fontsize=9)
    axes[1].set_ylabel("Small Object AP_Small@50 (%)")
    axes[1].set_title("Small / Distant Object Detection Gain (Zero-Shot)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Route 1: Zero-Training Markov Trajectory-Guided Active Perception + Cross-View Bayesian WBF")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-Training Route 1 Markov Active WBF vs. Paper Table 3 & Table 14.")
    parser.add_argument("--data-root", type=str, default="/content/data")
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--coco-samples", type=int, default=400)
    parser.add_argument("--voc-samples", type=int, default=400)
    parser.add_argument("--hardhat-samples", type=int, default=400)
    parser.add_argument("--max-macro-rois", type=int, default=2)
    parser.add_argument("--roi-frac", type=float, default=0.54)
    parser.add_argument("--output-dir", type=str, default="outputs/zero_shot_markov_wbf")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Route 1 Zero-Shot] Loading frozen backbone ({spec['label']}): {spec['checkpoint']} (0 trained params!)", flush=True)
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
        roi_frac=args.roi_frac,
        min_cluster_energy=0.65,
    )

    benchmarks: dict[str, Any] = {}

    # 1. Paper Table 3: COCO-80 (same disjoint slice starting at index 750)
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=750 + args.coco_samples, shuffle_seed=2026)
    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.coco_samples))))
    benchmarks["COCO-80 (Paper Table 3)"] = evaluate_benchmark_zero_shot(
        "COCO-80", coco_eval, full_coco.class_names, extractor, active_detector, args.device
    )

    # 2. Paper Table 14: ODinW35 PascalVOC (20 everyday classes)
    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.voc_samples)
    benchmarks["ODinW-PascalVOC (Paper Tab.14)"] = evaluate_benchmark_zero_shot(
        "ODinW35 PascalVOC", voc_ds, voc_ds.class_names, extractor, active_detector, args.device
    )

    # 3. Paper Table 14: ODinW35 Aquarium (7 marine biology classes)
    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann)
    benchmarks["ODinW-Aquarium (Paper Tab.14)"] = evaluate_benchmark_zero_shot(
        "ODinW35 Aquarium", aq_ds, aq_ds.class_names, extractor, active_detector, args.device
    )

    # 4. Paper Table 14: ODinW35 HardHatWorkers (3 workplace safety classes)
    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_samples, class_names_override=HARDHAT_CLASSES)
    benchmarks["ODinW-HardHat (Paper Tab.14)"] = evaluate_benchmark_zero_shot(
        "ODinW35 HardHatWorkers", hh_ds, HARDHAT_CLASSES, extractor, active_detector, args.device
    )

    summary = {
        "method": "Route 1: Zero-Training Markov Trajectory-Guided Active Perception + Cross-View Bayesian WBF",
        "backbone": spec["checkpoint"],
        "trainable_params": 0,
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "benchmarks": benchmarks,
    }

    out_json = out_dir / "zero_shot_summary.json"
    out_png = out_dir / "zero_shot_markov_wbf_vs_paper.png"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_route1_comparison_chart(summary, out_png)

    print("\n================ ROUTE 1 PURE ZERO-SHOT vs. PAPER TABLE 3 & TABLE 14 ================", flush=True)
    print("Trained Parameters: 0 (100% Pure Zero-Shot Generalist Open-Vocabulary Model)", flush=True)
    print("-" * 116, flush=True)
    print(
        f"{'Paper Benchmark':<31} | {'Paper Ref':>9} | {'Reprod Base':>11} | {'Ours mAP50:95':>16} | "
        f"{'Ours mAP@50':>15} | {'AP_S@50 (B->O)':>16} | {'Views':>5}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for dname, res in benchmarks.items():
        b_m = res["frozen_baseline"]
        u_m = res["markov_active_wbf_ours"]
        p_ref = PAPER_MMG_C3_REFERENCE.get(dname, 0.0)
        d95 = u_m["mAP50_95"] - b_m["mAP50_95"]
        d50 = u_m["mAP50"] - b_m["mAP50"]
        print(
            f"{dname:<31} | {p_ref:>9.2f} | {b_m['mAP50_95']:>11.2f} | "
            f"{u_m['mAP50_95']:>8.2f} ({d95:+.2f}) | {u_m['mAP50']:>7.2f} ({d50:+.2f}) | "
            f"{b_m['AP_Small_50']:>6.2f}->{u_m['AP_Small_50']:>6.2f} | {res['avg_views_per_image']:>5.2f}",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
