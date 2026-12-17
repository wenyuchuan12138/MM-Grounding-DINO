"""Step 0: Zero-training Markov Hypothesis Pre-Validation on Frozen LLMDet-Tiny.

Records per-layer (l = 1..6) box jitter Delta-GIoU, semantic KL shift, and entropy on
construction-ppe validation images, stratifying queries into:
    1. Clear Large Targets (matched TP, area >= 0.02)
    2. Distant Small Targets (matched TP, area < 0.01)
    3. Ambiguous / False Positives (unmatched high-score queries)

Outputs JSON summary and publication-ready curves proving the Absorbing Markov Chain
hypothesis before fine-tuning any parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import compute_layer_dynamics
from src.utils.datasets import YoloDetectionDataset, load_yaml_config
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 0: Pre-validate 6-layer Markov dynamics on frozen LLMDet-Tiny.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None, help="Override dataset root path.")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--score-threshold", type=float, default=0.20)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--output-dir", type=str, default="outputs/prevalidation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    dataset_root = args.dataset_root or cfg["data"]["construction_ppe_root"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = YoloDetectionDataset(dataset_root, split=args.split, max_samples=args.max_samples)
    print(f"[Step 0] Loaded {len(dataset)} images from {dataset_root} ({args.split})")

    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=cfg["model"]["checkpoint"],
        fallback_checkpoint=cfg["model"].get("fallback_checkpoint"),
        freeze=True,
        device=args.device,
    )
    print(f"[Step 0] Loaded frozen backbone on {args.device}")

    groups = {
        "clear_large_tp": {"delta_box": [], "kl_shift": [], "entropy": []},
        "distant_small_tp": {"delta_box": [], "kl_shift": [], "entropy": []},
        "false_positive": {"delta_box": [], "kl_shift": [], "entropy": []},
    }

    with torch.no_grad():
        for sample in tqdm(dataset, desc="Extracting 6-layer trajectories"):
            inputs = extractor.prepare_inputs(sample.image, sample.class_names, device=args.device)
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
            dynamics = compute_layer_dynamics(traj)[0]  # (L, Q, 6)
            final_boxes = traj.layer_boxes[0, -1]       # (Q, 4)
            final_probs = traj.layer_logits[0, -1].sigmoid()
            if traj.text_token_mask is not None:
                final_probs = final_probs * traj.text_token_mask[0][None, :].to(final_probs.dtype)
            scores = final_probs.max(dim=-1).values     # (Q,)

            keep = torch.where(scores >= args.score_threshold)[0]
            if keep.numel() == 0:
                continue

            pred_xyxy = box_cxcywh_to_xyxy(final_boxes[keep])
            gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh.to(args.device))

            if gt_xyxy.numel() > 0:
                ious = pairwise_iou_xyxy(pred_xyxy, gt_xyxy)  # (K, M)
                max_iou, _ = ious.max(dim=-1)
            else:
                max_iou = torch.zeros((keep.numel(),), device=args.device)

            areas = final_boxes[keep, 2] * final_boxes[keep, 3]
            dyn_keep = dynamics[:, keep, :].cpu().numpy()  # (L, K, 6)

            for k_idx in range(keep.numel()):
                iou_val = float(max_iou[k_idx].item())
                area_val = float(areas[k_idx].item())
                if iou_val >= args.iou_threshold:
                    if area_val >= 0.02:
                        gname = "clear_large_tp"
                    elif area_val < 0.01:
                        gname = "distant_small_tp"
                    else:
                        continue
                else:
                    gname = "false_positive"

                groups[gname]["delta_box"].append(dyn_keep[:, k_idx, 0])
                groups[gname]["kl_shift"].append(dyn_keep[:, k_idx, 1])
                groups[gname]["entropy"].append(dyn_keep[:, k_idx, 2])

    summary: dict[str, dict[str, list[float] | int]] = {}
    for gname, metrics in groups.items():
        count = len(metrics["delta_box"])
        if count == 0:
            summary[gname] = {"count": 0, "delta_box_mean": [], "kl_shift_mean": [], "entropy_mean": []}
        else:
            summary[gname] = {
                "count": count,
                "delta_box_mean": np.mean(np.stack(metrics["delta_box"], axis=0), axis=0).tolist(),
                "kl_shift_mean": np.mean(np.stack(metrics["kl_shift"], axis=0), axis=0).tolist(),
                "entropy_mean": np.mean(np.stack(metrics["entropy"], axis=0), axis=0).tolist(),
            }

    summary_path = out_dir / "markov_dynamics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Step 0] Saved dynamics summary to {summary_path}")

    # Plot 3-panel dynamics comparison across decoder layers 1..6
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metric_specs = [
        ("delta_box_mean", "Box Geometric Jitter (1 - GIoU)"),
        ("kl_shift_mean", "Semantic Shift D_KL(p^(l) || p^(l-1))"),
        ("entropy_mean", "Classification Entropy H(p^(l))"),
    ]
    colors = {
        "clear_large_tp": "#1f77b4",
        "distant_small_tp": "#ff7f0e",
        "false_positive": "#d62728",
    }
    labels_pretty = {
        "clear_large_tp": "Clear Large TP",
        "distant_small_tp": "Distant Small TP",
        "false_positive": "False Positive / Ambiguous",
    }

    for ax, (mkey, title) in zip(axes, metric_specs):
        for gname in ["clear_large_tp", "distant_small_tp", "false_positive"]:
            vals = summary[gname][mkey]
            if vals:
                layers = list(range(1, len(vals) + 1))
                ax.plot(
                    layers,
                    vals,
                    marker="o",
                    linewidth=2.2,
                    color=colors[gname],
                    label=f"{labels_pretty[gname]} (n={summary[gname]['count']})",
                )
        ax.set_title(title)
        ax.set_xlabel("Decoder Layer l")
        ax.set_xticks(range(1, 7))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle("Step 0 Pre-Validation: Intra-Decoder Markov Convergence Dynamics (Frozen LLMDet-Tiny)")
    fig.tight_layout()
    plot_path = out_dir / "markov_dynamics_curves.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"[Step 0] Saved dynamics plot to {plot_path}")


if __name__ == "__main__":
    main()
