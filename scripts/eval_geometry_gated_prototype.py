"""Scheme 2 Evaluation: Training-Free Geometry-Gated Visual Prototype Adaptation (0 Params, 1x Speed).

Evaluates 5 progressive, 0-parameter, strict 1x-speed modes on the EXACT same single backbone
forward pass across all 4 Open-Vocabulary Object Detection benchmarks (COCO-80, ODinW-PascalVOC,
ODinW-Aquarium, ODinW-HardHat):

  1. ``Paper Layer-6``         (0 params, 1x): Frozen MM-Grounding-DINO-T(c3) baseline
  2. ``Vanilla TDA (CVPR'24)`` (0 params, 1x): Semantic-only prototype cache without geometric gate
  3. ``Geometric Gate Only``   (0 params, 1x): Term 1 physical gate ``logit + log G_{q,c}`` only
  4. ``Ours (Single-Image)``   (0 params, 1x): ``log G_{q,c}`` + intra-image geometry-gated prototype
  5. ``Ours (GG-TDA Stream)``  (0 params, 1x): ``log G_{q,c}`` + intra-image & Top-K stream prototype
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
    set_seed,
)
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.prototype_adapt import GGTDAConfig, GeometryGatedPrototypeAdapter
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy


MODES: tuple[str, ...] = (
    "paper",
    "vanilla_tda",
    "geo_gate_only",
    "gg_proto_single",
    "gg_proto_stream",
)


@torch.no_grad()
def eval_benchmark_gg_tda(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    cfg: GGTDAConfig,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    num_c = len(class_names)

    adapters = {m: GeometryGatedPrototypeAdapter(num_classes=num_c, config=cfg) for m in MODES}
    dets_by_mode: dict[str, dict[int, list[DetEntry]]] = {m: {} for m in MODES}
    gts: dict[int, dict[int, list[GTEntry]]] = {}

    diag_totals = {
        "vanilla_anchors_accepted": 0,
        "gg_anchors_accepted": 0,
        "gg_anchors_blocked_by_geo": 0,
        "gg_queries_rescued": 0,
        "gg_duplicates_suppressed": 0,
        "total_latency_ms_backbone": 0.0,
        "total_latency_ms_ggtda": 0.0,
    }

    for img_idx in tqdm(range(len(dataset)), desc=f"[0-Param 1x GG-TDA] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_cxcywh = sample.boxes_cxcywh.float()
        gt_xyxy_np = box_cxcywh_to_xyxy(gt_cxcywh).numpy()
        gt_areas = (gt_cxcywh[:, 2] * gt_cxcywh[:, 3]).numpy()
        for k, cid in enumerate(sample.class_ids.tolist()):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy_np[k], area=float(gt_areas[k]))
            )

        t_b0 = time.perf_counter()
        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )
        if g_traj.layer_hidden_states is None:
            raise RuntimeError("Backbone extractor did not return layer_hidden_states.")

        boxes_l6_xyxy = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )
        diag_totals["total_latency_ms_backbone"] += (time.perf_counter() - t_b0) * 1000.0

        layer_boxes = g_traj.layer_boxes[0].float()
        layer_hidden = g_traj.layer_hidden_states[0].float()

        for m in MODES:
            t_a0 = time.perf_counter()
            cal_probs, step_d = adapters[m].adapt_single_image(
                layer_boxes=layer_boxes,
                layer_hidden_states=layer_hidden,
                phrase_probs_l6=raw_probs,
                mode=m,  # type: ignore[arg-type]
            )
            if m == "gg_proto_stream":
                diag_totals["total_latency_ms_ggtda"] += (time.perf_counter() - t_a0) * 1000.0
                diag_totals["gg_anchors_accepted"] += step_d.anchors_accepted
                diag_totals["gg_anchors_blocked_by_geo"] += step_d.anchors_blocked_by_geometry
                diag_totals["gg_queries_rescued"] += step_d.queries_rescued_by_prototype
                diag_totals["gg_duplicates_suppressed"] += step_d.duplicates_suppressed
            elif m == "vanilla_tda":
                diag_totals["vanilla_anchors_accepted"] += step_d.anchors_accepted

            _collect_dets(boxes_l6_xyxy, cal_probs, img_idx, dets_by_mode[m])

    n_imgs = max(len(dataset), 1)
    metrics = {m: _compute_ap_suite(dets_by_mode[m], gts, num_c) for m in MODES}
    domain_diag = {
        "images": len(dataset),
        "vanilla_anchors_per_img": round(diag_totals["vanilla_anchors_accepted"] / n_imgs, 2),
        "ggtda_clean_anchors_per_img": round(diag_totals["gg_anchors_accepted"] / n_imgs, 2),
        "false_anchors_blocked_by_geometry": int(diag_totals["gg_anchors_blocked_by_geo"]),
        "queries_rescued_by_prototype": int(diag_totals["gg_queries_rescued"]),
        "duplicates_suppressed_per_img": round(diag_totals["gg_duplicates_suppressed"] / n_imgs, 2),
        "final_populated_prototype_classes": sum(1 for c in range(num_c) if len(adapters["gg_proto_stream"].pos_cache[c]) > 0),
        "total_classes": num_c,
        "backbone_ms_per_img": round(diag_totals["total_latency_ms_backbone"] / n_imgs, 2),
        "ggtda_overhead_ms_per_img": round(diag_totals["total_latency_ms_ggtda"] / n_imgs, 3),
    }
    return metrics, domain_diag


def save_gg_tda_figure(summary: dict[str, Any], out_png: Path) -> None:
    benchmarks = summary["benchmarks"]
    domains = list(benchmarks.keys())
    short = [d.split(" ")[0] for d in domains]
    x = np.arange(len(short))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))

    w = 0.16
    vals_p6 = [benchmarks[d]["paper"]["mAP50_95"] for d in domains]
    vals_vt = [benchmarks[d]["vanilla_tda"]["mAP50_95"] for d in domains]
    vals_gg = [benchmarks[d]["geo_gate_only"]["mAP50_95"] for d in domains]
    vals_si = [benchmarks[d]["gg_proto_single"]["mAP50_95"] for d in domains]
    vals_st = [benchmarks[d]["gg_proto_stream"]["mAP50_95"] for d in domains]

    bars1 = [
        axes[0].bar(x - 2.0 * w, vals_p6, width=w, color="#94a3b8", label="Paper L6 (1x, 0 params)"),
        axes[0].bar(x - 1.0 * w, vals_vt, width=w, color="#ef4444", label="Vanilla TDA (CVPR'24, No Geo Gate)"),
        axes[0].bar(x, vals_gg, width=w, color="#f59e0b", label="Physical Geo-Gate Only"),
        axes[0].bar(x + 1.0 * w, vals_si, width=w, color="#38bdf8", label="Ours (Single-Image GG-Proto)"),
        axes[0].bar(x + 2.0 * w, vals_st, width=w, color="#10b981", label="Ours (Online GG-TDA, 0 params)"),
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=10, ha="right")
    axes[0].set_ylabel("mAP@50:95 (%)")
    axes[0].set_title("Strict 1x Speed, 0-Parameter Open-Vocabulary mAP@50:95")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8)
    for bgroup in bars1:
        for bar in bgroup:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=6.2)

    # Panel 2: Gain Delta over Paper Layer-6 (mAP@50:95 & Small-Object AP_S@50)
    w2 = 0.24
    d_vt = [benchmarks[d]["vanilla_tda"]["mAP50_95"] - benchmarks[d]["paper"]["mAP50_95"] for d in domains]
    d_gg = [benchmarks[d]["geo_gate_only"]["mAP50_95"] - benchmarks[d]["paper"]["mAP50_95"] for d in domains]
    d_st = [benchmarks[d]["gg_proto_stream"]["mAP50_95"] - benchmarks[d]["paper"]["mAP50_95"] for d in domains]

    axes[1].axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    bars2 = [
        axes[1].bar(x - w2, d_vt, width=w2, color="#ef4444", label="Vanilla TDA vs. Paper"),
        axes[1].bar(x, d_gg, width=w2, color="#f59e0b", label="Geo-Gate Only vs. Paper"),
        axes[1].bar(x + w2, d_st, width=w2, color="#10b981", label="Ours (GG-TDA) vs. Paper"),
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=10, ha="right")
    axes[1].set_ylabel("mAP@50:95 Gain over Paper Layer-6 (+AP)")
    axes[1].set_title("Component Contribution Breakdown (0 Trainable Params, <1ms Overhead)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.2)
    for bgroup in bars2:
        for bar in bgroup:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.02 if h >= 0 else -0.02
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.5)

    fig.suptitle(
        "Minimalist Scheme 2: Training-Free Geometry-Gated Visual Prototype Adaptation (0 Params, Strict 1x Speed)",
        fontsize=12.0,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98, wspace=0.22)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scheme 2: 0-Parameter Geometry-Gated Prototype Adaptation 4-Benchmark Eval.")
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    p.add_argument("--coco-eval-samples", type=int, default=400)
    p.add_argument("--voc-samples", type=int, default=400)
    p.add_argument("--hardhat-samples", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=str, default="outputs/geometry_gated_tda")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Scheme 2: 0-Param GG-TDA] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"], fallback_checkpoint=spec["fallback"], freeze=True, device=args.device
    )

    cfg = GGTDAConfig()
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=1200, shuffle_seed=2026)
    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.coco_eval_samples))))

    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.voc_samples)

    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann)

    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_samples, class_names_override=HARDHAT_CLASSES)

    suites: list[tuple[str, str, Dataset, list[str]]] = [
        ("COCO-80", "COCO-80 (Paper Table 3)", coco_eval, full_coco.class_names),
        ("ODinW35 PascalVOC", "ODinW-PascalVOC (Paper Tab.14)", voc_ds, voc_ds.class_names),
        ("ODinW35 Aquarium", "ODinW-Aquarium (Paper Tab.14)", aq_ds, aq_ds.class_names),
        ("ODinW35 HardHatWorkers", "ODinW-HardHat (Paper Tab.14)", hh_ds, HARDHAT_CLASSES),
    ]

    benchmarks: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    for short_tag, key_name, ds_obj, cnames in suites:
        m, d = eval_benchmark_gg_tda(short_tag, ds_obj, cnames, extractor, cfg, args.device)
        benchmarks[key_name] = m
        diagnostics[key_name] = d

    summary = {
        "method": "Minimalist Scheme 2: Training-Free Geometry-Gated Visual Prototype Adaptation (GG-TDA)",
        "trainable_params": 0,
        "inference_views_per_image": 1.0,
        "backbone": spec["checkpoint"],
        "config": cfg.__dict__,
        "benchmarks": benchmarks,
        "diagnostics": diagnostics,
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }

    out_json = out_dir / "gg_tda_summary.json"
    out_png = out_dir / "gg_tda_ablation.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_gg_tda_figure(summary, out_png)

    print("\n================ SCHEME 2: 0-PARAM, STRICT 1x SPEED GEOMETRY-GATED PROTOTYPE ADAPTATION ================", flush=True)
    print(
        f"{'Benchmark':<31} | {'Paper L6':>8} | {'Vanilla TDA':>13} | {'Geo-Gate Only':>14} | {'Ours (1-Img)':>14} | {'Ours (GG-TDA)':>15}",
        flush=True,
    )
    print("-" * 114, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper"]["mAP50_95"]
        vt = res["vanilla_tda"]["mAP50_95"]
        gg = res["geo_gate_only"]["mAP50_95"]
        si = res["gg_proto_single"]["mAP50_95"]
        st = res["gg_proto_stream"]["mAP50_95"]
        print(
            f"{dname:<31} | {p6:>8.2f} | {vt:>6.2f}({vt-p6:+.2f}) | "
            f"{gg:>7.2f}({gg-p6:+.2f}) | {si:>7.2f}({si-p6:+.2f}) | {st:>8.2f} ({st-p6:+.2f})",
            flush=True,
        )
    print("-" * 114, flush=True)
    print("\n================ DIAGNOSTICS: CACHE PURITY, RESCUED QUERIES & OVERHEAD (<1ms) ==========================", flush=True)
    for dname, d in diagnostics.items():
        print(
            f"{dname:<31} | Clean Anchors/img: {d['ggtda_clean_anchors_per_img']:4.2f} "
            f"(Blocked FPs: {d['false_anchors_blocked_by_geometry']:3d}) | "
            f"Rescued Queries: {d['queries_rescued_by_prototype']:4d} | "
            f"Overhead: {d['ggtda_overhead_ms_per_img']:.2f} ms/img",
            flush=True,
        )
    print("=" * 114, flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
