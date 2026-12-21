"""Step 1 Ablation: Latent-State 3-State HMM Decoder vs. Paper Layer-6 & Naive Layer Average.

Runs ONE single forward pass per image (1x speed, 0 TTA, 0 WBF, 0 trained params) across
the 4 Paper Table 3 & Table 14 benchmarks:
    1. COCO-80 (Paper Table 3)
    2. ODinW35 PascalVOC (Paper Table 14)
    3. ODinW35 Aquarium (Paper Table 14)
    4. ODinW35 HardHatWorkers (Paper Table 14)

Compares strictly:
    - Paper MM-G-T(c3) Layer-6 (no cross-layer memory)
    - Naive Layer 4-6 Uniform Average (no Markov states/transitions)
    - Latent-State 3-State HMM Forward Filter (belief-gated cross-layer fusion)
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
from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.hmm_decoder.latent_hmm import LatentHMMConfig, LatentHMMDecoder
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy


@torch.no_grad()
def evaluate_benchmark_hmm_ablation(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    hmm_decoder: LatentHMMDecoder,
    device: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run single-pass 3-way ablation on one benchmark and record HMM state posteriors."""
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_paper: dict[int, list[DetEntry]] = {}
    dets_avg: dict[int, list[DetEntry]] = {}
    dets_hmm: dict[int, list[DetEntry]] = {}

    # Accumulators for mean alpha^(l)(s) curves: top object queries vs background queries
    obj_post_sum = np.zeros((6, 3), dtype=np.float64)
    obj_count = 0
    bg_post_sum = np.zeros((6, 3), dtype=np.float64)
    bg_count = 0

    for img_idx in tqdm(range(len(dataset)), desc=f"[HMM Step 1] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
        gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
        for k, cid in enumerate(sample.class_ids.tolist()):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k]))
            )

        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )

        layer_boxes = traj.layer_boxes[0].float()  # (L, Q, 4)
        L = layer_boxes.shape[0]
        layer_probs_list = [
            extractor.aggregate_phrase_scores(
                traj.layer_logits[0, l_idx].float(),
                g_in["input_ids"],
                tokenizer=tokenizer,
                text_labels=class_names,
            )
            for l_idx in range(L)
        ]
        layer_probs = torch.stack(layer_probs_list, dim=0)  # (L, Q, C)

        # 1. Paper Layer-6
        b_p6, p_p6 = hmm_decoder.decode_paper_layer6(layer_boxes, layer_probs)
        _collect_dets(box_cxcywh_to_xyxy(b_p6).clamp(0.0, 1.0), p_p6, img_idx, dets_paper)

        # 2. Naive Layer 4-6 Uniform Average (no Markov)
        b_avg, p_avg = hmm_decoder.decode_naive_layer_avg(layer_boxes, layer_probs, layers=(3, 4, 5))
        _collect_dets(box_cxcywh_to_xyxy(b_avg).clamp(0.0, 1.0), p_avg, img_idx, dets_avg)

        # 3. 3-State Latent HMM Forward Filter (belief-gated cross-layer fusion)
        hmm_out = hmm_decoder.forward_filter(layer_boxes, layer_probs)
        _collect_dets(
            box_cxcywh_to_xyxy(hmm_out.boxes_cxcywh).clamp(0.0, 1.0),
            hmm_out.phrase_probs,
            img_idx,
            dets_hmm,
        )

        if L == 6:
            post_np = hmm_out.state_posteriors.cpu().numpy()  # (6, Q, 3)
            last_peak = p_p6.max(dim=-1).values.cpu().numpy()
            obj_mask = last_peak >= 0.30
            bg_mask = last_peak < 0.08
            if obj_mask.any():
                obj_post_sum += post_np[:, obj_mask, :].sum(axis=1)
                obj_count += int(obj_mask.sum())
            if bg_mask.any():
                bg_post_sum += post_np[:, bg_mask, :].sum(axis=1)
                bg_count += int(bg_mask.sum())

    metrics = {
        "paper_layer6": _compute_ap_suite(dets_paper, gts, len(class_names)),
        "naive_layer4_6_avg": _compute_ap_suite(dets_avg, gts, len(class_names)),
        "latent_hmm_3state": _compute_ap_suite(dets_hmm, gts, len(class_names)),
    }
    belief_stats = {
        "obj_post_sum": obj_post_sum,
        "obj_count": np.array([obj_count], dtype=np.int64),
        "bg_post_sum": bg_post_sum,
        "bg_count": np.array([bg_count], dtype=np.int64),
    }
    return metrics, belief_stats


def save_ablation_figure(
    summary: dict[str, Any],
    obj_mean_post: np.ndarray,
    bg_mean_post: np.ndarray,
    out_png: Path,
) -> None:
    domains = list(summary["benchmarks"].keys())
    short_names = [d.split(" ")[0] for d in domains]
    p6_ap = [summary["benchmarks"][d]["paper_layer6"]["mAP50_95"] for d in domains]
    avg_ap = [summary["benchmarks"][d]["naive_layer4_6_avg"]["mAP50_95"] for d in domains]
    hmm_ap = [summary["benchmarks"][d]["latent_hmm_3state"]["mAP50_95"] for d in domains]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))
    x = np.arange(len(short_names))
    w = 0.26

    b1 = axes[0].bar(x - w, p6_ap, width=w, color="#7c8798", label="Paper Layer-6 (No Memory)")
    b2 = axes[0].bar(x, avg_ap, width=w, color="#4c78a8", label="Naive Layer 4-6 Avg (No HMM)")
    b3 = axes[0].bar(x + w, hmm_ap, width=w, color="#10b981", label="3-State Latent HMM (Ours, 1x Speed)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=10, ha="right")
    axes[0].set_ylabel("COCO box AP (mAP@50:95, %)")
    axes[0].set_title("Single-Pass Ablation vs. Paper Table 3 & Table 14")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    layers = np.arange(1, 7)
    axes[1].plot(layers, obj_mean_post[:, 2], "o-", color="#10b981", linewidth=2.2, label="Object Queries: alpha(s2 Converged)")
    axes[1].plot(layers, obj_mean_post[:, 1], "s--", color="#f59e0b", linewidth=1.8, label="Object Queries: alpha(s1 Transient)")
    axes[1].plot(layers, obj_mean_post[:, 0], "^:", color="#64748b", linewidth=1.6, label="Object Queries: alpha(s0 Background)")
    axes[1].plot(layers, bg_mean_post[:, 2], "o:", color="#ef4444", linewidth=1.8, label="Background Queries: alpha(s2 Converged)")
    axes[1].plot(layers, bg_mean_post[:, 0], "v-", color="#334155", linewidth=2.0, label="Background Queries: alpha(s0 Background)")
    axes[1].set_xticks(layers)
    axes[1].set_xlabel("Frozen Decoder Layer (Markov Step l = 1..6)")
    axes[1].set_ylabel("Mean HMM Posterior Belief alpha^(l)(s)")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("3-State Latent HMM Belief Evolution Across Depth")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Latent-State HMM-Grounding-DINO (Step 1: Pure 3-State HMM, 0 TTA, 0 WBF, 0 Trained Params)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1 Pure 3-State Latent HMM Ablation on 4 Paper Benchmarks.")
    parser.add_argument("--data-root", type=str, default="/content/data")
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--coco-samples", type=int, default=400)
    parser.add_argument("--voc-samples", type=int, default=400)
    parser.add_argument("--hardhat-samples", type=int, default=400)
    parser.add_argument("--belief-beta", type=float, default=0.25)
    parser.add_argument("--output-dir", type=str, default="outputs/latent_hmm_step1")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Latent HMM Step 1] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"],
        fallback_checkpoint=spec["fallback"],
        freeze=True,
        device=args.device,
    )
    hmm_cfg = LatentHMMConfig(belief_score_beta=args.belief_beta)
    hmm_decoder = LatentHMMDecoder(config=hmm_cfg).to(args.device)

    benchmarks: dict[str, Any] = {}
    tot_obj_sum = np.zeros((6, 3), dtype=np.float64)
    tot_obj_cnt = 0
    tot_bg_sum = np.zeros((6, 3), dtype=np.float64)
    tot_bg_cnt = 0

    # 1. COCO-80 (same disjoint slice starting at index 750)
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=750 + args.coco_samples, shuffle_seed=2026)
    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.coco_samples))))
    m, b = evaluate_benchmark_hmm_ablation("COCO-80", coco_eval, full_coco.class_names, extractor, hmm_decoder, args.device)
    benchmarks["COCO-80 (Paper Table 3)"] = m
    tot_obj_sum += b["obj_post_sum"]; tot_obj_cnt += int(b["obj_count"][0])
    tot_bg_sum += b["bg_post_sum"]; tot_bg_cnt += int(b["bg_count"][0])

    # 2. ODinW35 PascalVOC
    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.voc_samples)
    m, b = evaluate_benchmark_hmm_ablation("ODinW35 PascalVOC", voc_ds, voc_ds.class_names, extractor, hmm_decoder, args.device)
    benchmarks["ODinW-PascalVOC (Paper Tab.14)"] = m
    tot_obj_sum += b["obj_post_sum"]; tot_obj_cnt += int(b["obj_count"][0])
    tot_bg_sum += b["bg_post_sum"]; tot_bg_cnt += int(b["bg_count"][0])

    # 3. ODinW35 Aquarium
    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann)
    m, b = evaluate_benchmark_hmm_ablation("ODinW35 Aquarium", aq_ds, aq_ds.class_names, extractor, hmm_decoder, args.device)
    benchmarks["ODinW-Aquarium (Paper Tab.14)"] = m
    tot_obj_sum += b["obj_post_sum"]; tot_obj_cnt += int(b["obj_count"][0])
    tot_bg_sum += b["bg_post_sum"]; tot_bg_cnt += int(b["bg_count"][0])

    # 4. ODinW35 HardHatWorkers
    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_samples, class_names_override=HARDHAT_CLASSES)
    m, b = evaluate_benchmark_hmm_ablation("ODinW35 HardHatWorkers", hh_ds, HARDHAT_CLASSES, extractor, hmm_decoder, args.device)
    benchmarks["ODinW-HardHat (Paper Tab.14)"] = m
    tot_obj_sum += b["obj_post_sum"]; tot_obj_cnt += int(b["obj_count"][0])
    tot_bg_sum += b["bg_post_sum"]; tot_bg_cnt += int(b["bg_count"][0])

    obj_mean = tot_obj_sum / max(tot_obj_cnt, 1)
    bg_mean = tot_bg_sum / max(tot_bg_cnt, 1)

    summary = {
        "method": "Step 1: Pure 3-State Latent HMM Cross-Layer Decoder (1x forward, 0 TTA, 0 WBF, 0 trained params)",
        "backbone": spec["checkpoint"],
        "belief_score_beta": args.belief_beta,
        "trainable_params": 0,
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "benchmarks": benchmarks,
        "mean_state_posteriors": {
            "object_queries_count": tot_obj_cnt,
            "object_queries_layers_1_to_6_s0_s1_s2": np.round(obj_mean, 4).tolist(),
            "background_queries_count": tot_bg_cnt,
            "background_queries_layers_1_to_6_s0_s1_s2": np.round(bg_mean, 4).tolist(),
        },
    }

    out_json = out_dir / "ablation_summary.json"
    out_png = out_dir / "latent_hmm_step1_ablation.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_ablation_figure(summary, obj_mean, bg_mean, out_png)

    print("\n================ LATENT-STATE 3-STATE HMM ABLATION (1x SPEED, 0 TTA, 0 WBF) ================", flush=True)
    print(
        f"{'Benchmark':<31} | {'Paper L6':>9} | {'Naive Avg':>9} | {'HMM 3-State':>18} | "
        f"{'AP@50 (L6->HMM)':>16} | {'AP_S@50 (L6->HMM)':>18}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper_layer6"]
        av = res["naive_layer4_6_avg"]
        hm = res["latent_hmm_3state"]
        d95 = hm["mAP50_95"] - p6["mAP50_95"]
        print(
            f"{dname:<31} | {p6['mAP50_95']:>9.2f} | {av['mAP50_95']:>9.2f} | "
            f"{hm['mAP50_95']:>9.2f} ({d95:+.2f}) | "
            f"{p6['mAP50']:>6.2f}->{hm['mAP50']:>6.2f}   | "
            f"{p6['AP_Small_50']:>6.2f}->{hm['AP_Small_50']:>6.2f}",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(f"Final-Layer s2 Belief -> Object queries: {obj_mean[-1, 2]:.3f} | Background queries: {bg_mean[-1, 2]:.3f}", flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
