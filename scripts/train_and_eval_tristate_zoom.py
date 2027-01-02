"""Where to Trust and Where to Look: Unified Tri-State Calibration & 0-HFlip Selective Zoom Benchmark.

Trains a single 22,557-parameter Depth-Shared Tri-State Trajectory Head (0 Markov matrices) ONCE
on the strictly disjoint COCO-80 pool (never touching held-out COCO eval [750..1150) or any ODinW
benchmark), and evaluates the complete Accuracy-Compute Pareto Frontier (ZERO blind HFlip TTA!)
across all 4 Open-Vocabulary Object Detection benchmarks:

  1. ``Paper Layer-6``              (     0 params, 1.00x views): Frozen 172M MM-Grounding-DINO-T(c3)
  2. ``Ours (1.00x Trust-Only)``    (22,557 params, 1.00x views): Single-pass P(s2) calibration + L5/6 lock
  3. ``Ours (Lite-Zoom, K<=1)``     (22,557 params, ~1.4x views): 0 HFlip; 1x fast-exit or 1 s1-ROI crop
  4. ``Ours (Full-Zoom, K<=2)``     (22,557 params, ~2.0x views): 0 HFlip; up to 2 s1-ROI crops on crowds
"""

from __future__ import annotations

import argparse
import gc
import json
import random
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
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from scripts.eval_ablation_map import DetEntry, GTEntry
from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY, HARDHAT_CLASSES, ensure_hardhatworkers_dataset
from scripts.train_and_eval_geo_iou import collate_clean_semantic_cache, count_trainable_params
from scripts.train_and_eval_neural_hmm import NeuralHMMCacheItem, cache_neural_hmm_coco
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
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.tristate_calibrator import (
    DepthSharedTriStateHead,
    SelectiveZoomDetector,
    TriStateTrajectoryLoss,
)
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy

CHECKPOINT_VERSION = "tristate_zoom_v1"


def train_or_load_tristate_head(
    model: DepthSharedTriStateHead,
    train_cache: list[NeuralHMMCacheItem],
    val_cache: list[NeuralHMMCacheItem],
    epochs: int,
    lr: float,
    batch_size: int,
    device: str,
    ckpt_path: Path,
    retrain: bool = False,
) -> list[dict[str, float]]:
    if ckpt_path.exists() and not retrain:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(payload, dict) and payload.get("version") == CHECKPOINT_VERSION:
            model.load_state_dict(payload["state_dict"])
            b0, b1 = model.get_cal_betas()
            print(
                f"[TriState-Zoom] Loaded cached head from {ckpt_path} "
                f"(best_val={payload.get('best_val_loss', -1.0):.4f}, beta_s0={float(b0.item()):.4f}, beta_s1={float(b1.item()):.4f})",
                flush=True,
            )
            return payload.get("history", [])

    criterion = TriStateTrajectoryLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        idxs = list(range(len(train_cache)))
        random.shuffle(idxs)
        tr_tot = tr_ce = tr_rk = 0.0
        steps = 0
        for s in range(0, len(idxs), batch_size):
            batch = [train_cache[i] for i in idxs[s : s + batch_size]]
            traj, gt_b, gt_t, ev_t = collate_clean_semantic_cache(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            out = model(traj)
            losses = criterion(model, out, traj, gt_b, gt_t, ev_t)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_tot += float(losses["total_loss"].item())
            tr_ce += float(losses["loss_tristate_ce"].item())
            tr_rk += float(losses["loss_ranking"].item())
            steps += 1
        scheduler.step()

        model.eval()
        va_tot = va_ce = va_rk = 0.0
        vsteps = 0
        with torch.no_grad():
            for s in range(0, len(val_cache), batch_size):
                batch = val_cache[s : s + batch_size]
                traj, gt_b, gt_t, ev_t = collate_clean_semantic_cache(batch, device=device)
                out = model(traj)
                losses = criterion(model, out, traj, gt_b, gt_t, ev_t)
                va_tot += float(losses["total_loss"].item())
                va_ce += float(losses["loss_tristate_ce"].item())
                va_rk += float(losses["loss_ranking"].item())
                vsteps += 1

        b0, b1 = model.get_cal_betas()
        row = {
            "epoch": ep,
            "train_total": round(tr_tot / max(steps, 1), 4),
            "train_ce": round(tr_ce / max(steps, 1), 4),
            "train_rank": round(tr_rk / max(steps, 1), 4),
            "val_total": round(va_tot / max(vsteps, 1), 4),
            "val_ce": round(va_ce / max(vsteps, 1), 4),
            "val_rank": round(va_rk / max(vsteps, 1), 4),
            "beta_s0": round(float(b0.item()), 4),
            "beta_s1": round(float(b1.item()), 4),
        }
        history.append(row)
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"[TriState Ep {ep:02d}/{epochs}] tr={row['train_total']:.4f} (ce={row['train_ce']:.4f}, rk={row['train_rank']:.4f}) "
                f"| val={row['val_total']:.4f} (ce={row['val_ce']:.4f}, rk={row['val_rank']:.4f}) "
                f"| b0={row['beta_s0']:.4f}, b1={row['beta_s1']:.4f}",
                flush=True,
            )
        if row["val_total"] < best_val:
            best_val = row["val_total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "state_dict": best_state,
            "best_val_loss": best_val,
            "history": history,
        },
        ckpt_path,
    )
    return history


def _accumulate_tristate_diagnostics(
    post_l6_np: np.ndarray,  # (Q, 3)
    boxes_xyxy: torch.Tensor,
    raw_probs: torch.Tensor,
    gt_xyxy: torch.Tensor,
    gt_cids: list[int],
    sums: dict[str, np.ndarray],
    cnts: dict[str, int],
) -> None:
    Q = int(post_l6_np.shape[0])
    peak_p = raw_probs.max(dim=-1).values.detach().cpu().numpy()
    if gt_xyxy.numel() == 0 or len(gt_cids) == 0:
        sums["background"] += post_l6_np.sum(axis=0)
        cnts["background"] += Q
        return

    iou_mat = pairwise_iou_xyxy(boxes_xyxy.cpu(), gt_xyxy.cpu()).numpy()
    max_iou = iou_mat.max(axis=-1)
    num_c = int(raw_probs.shape[-1])
    valid_cids = [min(max(int(c), 0), max(num_c - 1, 0)) for c in gt_cids]
    cls_mat = raw_probs[:, valid_cids].detach().cpu().numpy() if num_c > 0 else np.zeros_like(iou_mat)

    row_ind, col_ind = linear_sum_assignment(-iou_mat - 0.5 * cls_mat)
    is_win = np.zeros((Q,), dtype=bool)
    for r, c in zip(row_ind, col_ind):
        if float(iou_mat[r, c]) >= 0.45:
            is_win[r] = True
            sums["winner"] += post_l6_np[r]
            cnts["winner"] += 1

    dup_m = (~is_win) & (max_iou >= 0.30) & (peak_p >= 0.05)
    bg_m = (~is_win) & (max_iou < 0.10)
    if dup_m.any():
        sums["competing"] += post_l6_np[dup_m].sum(axis=0)
        cnts["competing"] += int(dup_m.sum())
    if bg_m.any():
        sums["background"] += post_l6_np[bg_m].sum(axis=0)
        cnts["background"] += int(bg_m.sum())


@torch.no_grad()
def eval_benchmark_pareto(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    tristate_head: DepthSharedTriStateHead,
    lite_zoom: SelectiveZoomDetector,
    full_zoom: SelectiveZoomDetector,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    tristate_head.eval()

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_p6: dict[int, list[DetEntry]] = {}
    dets_1x: dict[int, list[DetEntry]] = {}
    dets_lite: dict[int, list[DetEntry]] = {}
    dets_full: dict[int, list[DetEntry]] = {}

    views_lite = views_full = 0
    exit1x_lite = exit1x_full = 0
    sums = {k: np.zeros(3, dtype=np.float64) for k in ("winner", "competing", "background")}
    cnts = {k: 0 for k in ("winner", "competing", "background")}

    for img_idx in tqdm(range(len(dataset)), desc=f"[TriState Pareto 0-HFlip] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_cx = sample.boxes_cxcywh.float()
        gt_xy_t = box_cxcywh_to_xyxy(gt_cx)
        gt_xy_np = gt_xy_t.numpy()
        gt_ar = (gt_cx[:, 2] * gt_cx[:, 3]).numpy()
        cids_list = sample.class_ids.tolist()
        for k, cid in enumerate(cids_list):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xy_np[k], area=float(gt_ar[k]))
            )

        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )

        raw_boxes_xy = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )

        # 1. Paper Layer-6 (0 params, 1.00x)
        _collect_dets(raw_boxes_xy, raw_probs, img_idx, dets_p6)

        # 2. Ours (1.00x Trust-Only: P(s2) Calibration + L5/6 Fixed-Point Box Lock, 0 crops, 0 HFlip)
        g_ts = tristate_head(g_traj)
        stab_xy = box_cxcywh_to_xyxy(g_ts.stabilized_boxes[0].float()).clamp(0.0, 1.0)
        probs_1x = tristate_head.calibrate_with_posteriors(raw_probs, g_ts.state_posteriors[0, -1])
        _collect_dets(stab_xy, probs_1x, img_idx, dets_1x)

        _accumulate_tristate_diagnostics(
            g_ts.state_posteriors[0, -1].detach().cpu().numpy(),
            raw_boxes_xy,
            raw_probs,
            gt_xy_t,
            cids_list,
            sums,
            cnts,
        )

        # Shared per-image crop cache so Full-Zoom (K<=2) & Lite-Zoom (K<=1) never re-run the #1 crop!
        crop_cache: dict[tuple[int, int, int, int], tuple[DecoderTrajectory, torch.Tensor]] = {}

        # 3. Ours (Full-Zoom, K<=2, 0 HFlip)
        res_full = full_zoom.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            global_tristate=g_ts,
            global_raw_probs=raw_probs,
            max_per_image=100,
            precomputed_crop_cache=crop_cache,
        )
        views_full += res_full.num_views_run
        if res_full.num_views_run == 1:
            exit1x_full += 1
        for k in range(len(res_full.scores)):
            dets_full.setdefault(int(res_full.class_ids[k]), []).append(
                DetEntry(image_idx=img_idx, score=float(res_full.scores[k]), box_xyxy=res_full.boxes_xyxy_norm[k])
            )

        # 4. Ours (Lite-Zoom, K<=1, 0 HFlip — reuses crop_cache with 0 redundant backbone passes!)
        res_lite = lite_zoom.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            global_tristate=g_ts,
            global_raw_probs=raw_probs,
            max_per_image=100,
            precomputed_crop_cache=crop_cache,
        )
        views_lite += res_lite.num_views_run
        if res_lite.num_views_run == 1:
            exit1x_lite += 1
        for k in range(len(res_lite.scores)):
            dets_lite.setdefault(int(res_lite.class_ids[k]), []).append(
                DetEntry(image_idx=img_idx, score=float(res_lite.scores[k]), box_xyxy=res_lite.boxes_xyxy_norm[k])
            )

    n_imgs = max(len(dataset), 1)
    num_c = len(class_names)
    metrics = {
        "paper_layer6": _compute_ap_suite(dets_p6, gts, num_c),
        "tristate_1x": _compute_ap_suite(dets_1x, gts, num_c),
        "tristate_lite_zoom": _compute_ap_suite(dets_lite, gts, num_c),
        "tristate_full_zoom": _compute_ap_suite(dets_full, gts, num_c),
    }

    w_post = (sums["winner"] / max(cnts["winner"], 1)).tolist()
    c_post = (sums["competing"] / max(cnts["competing"], 1)).tolist()
    b_post = (sums["background"] / max(cnts["background"], 1)).tolist()
    diag = {
        "images": len(dataset),
        "avg_views_1x": 1.0,
        "avg_views_lite_zoom": round(views_lite / n_imgs, 2),
        "avg_views_full_zoom": round(views_full / n_imgs, 2),
        "pct_1x_fast_exit_lite": round(100.0 * exit1x_lite / n_imgs, 1),
        "pct_1x_fast_exit_full": round(100.0 * exit1x_full / n_imgs, 1),
        "mean_posterior_winner_s0_s1_s2": [round(x, 4) for x in w_post],
        "mean_posterior_competing_s0_s1_s2": [round(x, 4) for x in c_post],
        "mean_posterior_background_s0_s1_s2": [round(x, 4) for x in b_post],
        "winner_to_dup_s2_ratio": round(w_post[2] / max(c_post[2], 1e-4), 2),
        "winner_to_bg_s2_snr": round(w_post[2] / max(b_post[2], 1e-4), 2),
        "counts": cnts,
    }
    return metrics, diag


def save_tristate_pareto_figure(summary: dict[str, Any], out_png: Path) -> None:
    benchmarks = summary["benchmarks"]
    diagnostics = summary["diagnostics"]
    domains = list(benchmarks.keys())
    short = [d.split(" ")[0] for d in domains]
    x = np.arange(len(short))

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.5))

    # Panel 1: 4-Benchmark mAP@50:95 across Operating Points
    w = 0.20
    v_p6 = [benchmarks[d]["paper_layer6"]["mAP50_95"] for d in domains]
    v_1x = [benchmarks[d]["tristate_1x"]["mAP50_95"] for d in domains]
    v_lt = [benchmarks[d]["tristate_lite_zoom"]["mAP50_95"] for d in domains]
    v_fl = [benchmarks[d]["tristate_full_zoom"]["mAP50_95"] for d in domains]

    bars = [
        axes[0].bar(x - 1.5 * w, v_p6, width=w, color="#94a3b8", label="Paper L6 (0 params, 1.00x)"),
        axes[0].bar(x - 0.5 * w, v_1x, width=w, color="#0ea5e9", label="Ours: 1.00x Trust-Only (0 Crops)"),
        axes[0].bar(x + 0.5 * w, v_lt, width=w, color="#10b981", label="Ours: Lite-Zoom (K<=1, 0 HFlip)"),
        axes[0].bar(x + 1.5 * w, v_fl, width=w, color="#047857", label="Ours: Full-Zoom (K<=2, 0 HFlip)"),
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=10, ha="right")
    axes[0].set_ylabel("mAP@50:95 (%)")
    axes[0].set_title("Open-Vocabulary mAP@50:95 (0 Markov, 0 Blind HFlip)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8)
    for grp in bars:
        for bar in grp:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)

    # Panel 2: Accuracy-Compute Pareto Frontier (Gain +AP vs. Average Views / Image)
    palette = ["#2563eb", "#7c3aed", "#059669", "#dc2626"]
    for idx, d in enumerate(domains):
        p6 = benchmarks[d]["paper_layer6"]["mAP50_95"]
        xs_v = [
            1.0,
            1.0,
            diagnostics[d]["avg_views_lite_zoom"],
            diagnostics[d]["avg_views_full_zoom"],
        ]
        ys_g = [
            0.0,
            benchmarks[d]["tristate_1x"]["mAP50_95"] - p6,
            benchmarks[d]["tristate_lite_zoom"]["mAP50_95"] - p6,
            benchmarks[d]["tristate_full_zoom"]["mAP50_95"] - p6,
        ]
        axes[1].plot(xs_v, ys_g, marker="o", linewidth=2.0, color=palette[idx % len(palette)], label=short[idx])
        axes[1].annotate(f"{ys_g[1]:+.2f}", (xs_v[1] + 0.02, ys_g[1]), fontsize=7.5, color=palette[idx % len(palette)])
        axes[1].annotate(f"{ys_g[3]:+.2f}", (xs_v[3] + 0.02, ys_g[3]), fontsize=7.8, fontweight="bold", color=palette[idx % len(palette)])

    axes[1].axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    axes[1].set_xlim(0.92, max(2.6, max(diagnostics[d]["avg_views_full_zoom"] for d in domains) + 0.25))
    axes[1].set_xlabel("Average Backbone Forward Views / Image (1.00 = Native 1x Speed)")
    axes[1].set_ylabel("mAP@50:95 Gain over Paper Layer-6 (+AP)")
    axes[1].set_title("Accuracy-Compute Pareto Frontier (0 Blind HFlip TTA)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.2)

    # Panel 3: Held-Out Tri-State Separation across Physical Query Categories
    cats = ["1-to-1 Winner\n(GT IoU >= 0.45)", "Competing / Partial\n(Lost 1-to-1, IoU >= 0.30)", "Pure Background\n(GT IoU < 0.10)"]
    mean_w = np.mean([diagnostics[d]["mean_posterior_winner_s0_s1_s2"] for d in domains], axis=0)
    mean_c = np.mean([diagnostics[d]["mean_posterior_competing_s0_s1_s2"] for d in domains], axis=0)
    mean_b = np.mean([diagnostics[d]["mean_posterior_background_s0_s1_s2"] for d in domains], axis=0)
    mat = np.stack([mean_w, mean_c, mean_b], axis=0)  # (3, 3)

    xc = np.arange(3)
    w3 = 0.24
    b3 = [
        axes[2].bar(xc - w3, mat[:, 0], width=w3, color="#94a3b8", label="P(s0: Background)"),
        axes[2].bar(xc, mat[:, 1], width=w3, color="#f59e0b", label="P(s1: Ambiguous -> Zoom)"),
        axes[2].bar(xc + w3, mat[:, 2], width=w3, color="#10b981", label="P(s2: Winner -> Trust)"),
    ]
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(cats, fontsize=8.0)
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_ylabel("Held-Out Mean Tri-State Belief")
    axes[2].set_title("Single-Head Tri-State Disentanglement Across 4 Benchmarks")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.0)
    for grp in b3:
        for bar in grp:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    n_p = summary["trainable_params"]
    fig.suptitle(
        f"Where to Trust and Where to Look: Unified Tri-State Calibration & Selective Zoom ({n_p:,} Params, 0 Markov, 0 HFlip)",
        fontsize=12.0,
    )
    fig.subplots_adjust(top=0.86, bottom=0.15, left=0.05, right=0.98, wspace=0.22)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Where to Trust & Where to Look: Tri-State Calibration + 0-HFlip Selective Zoom.")
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    p.add_argument("--coco-train-samples", type=int, default=2000)
    p.add_argument("--coco-eval-samples", type=int, default=400)
    p.add_argument("--voc-samples", type=int, default=400)
    p.add_argument("--hardhat-samples", type=int, default=400)
    p.add_argument("--top-k-queries", type=int, default=180)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lite-energy", type=float, default=0.65)
    p.add_argument("--full-energy", type=float, default=0.42)
    p.add_argument("--pretrained-ckpt", type=str, default="checkpoints/best_tristate_head.pt")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--output-dir", type=str, default="outputs/tristate_zoom")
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
    print(f"[TriState-Zoom] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"], fallback_checkpoint=spec["fallback"], freeze=True, device=args.device
    )

    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    eval_start = 750
    eval_end = 750 + args.coco_eval_samples
    needed = max(eval_end + args.coco_train_samples, 1150 + args.coco_train_samples)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=min(5000, needed), shuffle_seed=2026)

    # Strictly disjoint COCO training pool: [0..750) U [eval_end..end), NEVER touching held-out [750..1150)!
    disjoint_pool = list(range(0, min(eval_start, len(full_coco)))) + list(range(min(eval_end, len(full_coco)), len(full_coco)))
    disjoint_pool = disjoint_pool[: args.coco_train_samples]
    n_val = max(120, int(0.10 * len(disjoint_pool)))
    tr_indices = disjoint_pool[:-n_val]
    va_indices = disjoint_pool[-n_val:]

    set_seed(args.seed)
    head = DepthSharedTriStateHead(d_model=256).to(args.device)
    n_params = count_trainable_params(head)
    print(
        f"[TriState-Zoom] Disjoint COCO-80 pool: train={len(tr_indices)}, val={len(va_indices)}, heldout_eval={eval_start}..{eval_end}\n"
        f"  - DepthSharedTriStateHead: {n_params:,} params ({100.0 * n_params / 172e6:.4f}% of 172M backbone, 0 Markov matrices, 0 HFlip)",
        flush=True,
    )

    ckpt_path = out_dir / "best_tristate_head.pt"
    repo_ckpt = PROJECT_ROOT / args.pretrained_ckpt if args.pretrained_ckpt else None
    if (not args.retrain) and (not ckpt_path.exists()) and repo_ckpt is not None and repo_ckpt.exists():
        import shutil

        shutil.copy2(repo_ckpt, ckpt_path)
        print(f"[TriState-Zoom] Using verified COCO-2000 checkpoint {repo_ckpt} -> {ckpt_path}", flush=True)

    need_cache = args.retrain or (not ckpt_path.exists())
    if not need_cache:
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not (isinstance(pl, dict) and pl.get("version") == CHECKPOINT_VERSION):
            need_cache = True

    if need_cache:
        train_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, tr_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
        val_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, va_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
    else:
        train_cache, val_cache = [], []

    set_seed(args.seed)
    history = train_or_load_tristate_head(
        head, train_cache, val_cache,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        device=args.device, ckpt_path=ckpt_path, retrain=args.retrain,
    )
    del train_cache, val_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lite_zoom = SelectiveZoomDetector(
        extractor=extractor, tristate_head=head, device=args.device, max_rois=1, min_cluster_energy=args.lite_energy
    )
    full_zoom = SelectiveZoomDetector(
        extractor=extractor, tristate_head=head, device=args.device, max_rois=2, min_cluster_energy=args.full_energy
    )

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
        m, d = eval_benchmark_pareto(short_tag, ds_obj, cnames, extractor, head, lite_zoom, full_zoom, args.device)
        benchmarks[key_name] = m
        diagnostics[key_name] = d

    means = {
        k_m: round(float(np.mean([benchmarks[d][k_m]["mAP50_95"] for d in benchmarks])), 2)
        for k_m in ("paper_layer6", "tristate_1x", "tristate_lite_zoom", "tristate_full_zoom")
    }
    mean_views_lite = round(float(np.mean([diagnostics[d]["avg_views_lite_zoom"] for d in diagnostics])), 2)
    mean_views_full = round(float(np.mean([diagnostics[d]["avg_views_full_zoom"] for d in diagnostics])), 2)
    b0, b1 = head.get_cal_betas()

    summary = {
        "method": "Where to Trust and Where to Look: Depth-Shared Tri-State Calibration & 0-HFlip Selective Zoom",
        "backbone": spec["checkpoint"],
        "trainable_params": n_params,
        "zero_markov": True,
        "zero_blind_hflip": True,
        "learned_betas": {
            "beta_s0_background": round(float(b0.item()), 4),
            "beta_s1_competing": round(float(b1.item()), 4),
        },
        "coco_train_pool_size": len(disjoint_pool),
        "four_benchmark_mean_mAP50_95": means,
        "four_benchmark_mean_views": {
            "paper_layer6": 1.0,
            "tristate_1x": 1.0,
            "tristate_lite_zoom": mean_views_lite,
            "tristate_full_zoom": mean_views_full,
        },
        "benchmarks": benchmarks,
        "diagnostics": diagnostics,
        "train_history": history,
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }

    out_json = out_dir / "tristate_zoom_summary.json"
    out_png = out_dir / "tristate_zoom_pareto.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_tristate_pareto_figure(summary, out_png)

    print("\n================ WHERE TO TRUST & WHERE TO LOOK: PARETO FRONTIER (0 MARKOV, 0 HFLIP) ================", flush=True)
    print(
        f"Tri-State Head: {n_params:,} params | Learned beta_s0={float(b0.item()):.4f}, beta_s1={float(b1.item()):.4f}",
        flush=True,
    )
    print(
        f"{'Benchmark':<30} | {'Paper L6 (1.0x)':>15} | {'Ours 1.00x':>15} | {'Ours Lite-Zoom':>20} | {'Ours Full-Zoom':>20} | {'AP_S@50 (L6->Full)':>18}",
        flush=True,
    )
    print("-" * 130, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper_layer6"]["mAP50_95"]
        t1 = res["tristate_1x"]["mAP50_95"]
        tl = res["tristate_lite_zoom"]["mAP50_95"]
        tf = res["tristate_full_zoom"]["mAP50_95"]
        vl = diagnostics[dname]["avg_views_lite_zoom"]
        vf = diagnostics[dname]["avg_views_full_zoom"]
        s0 = res["paper_layer6"]["AP_Small_50"]
        sf = res["tristate_full_zoom"]["AP_Small_50"]
        print(
            f"{dname:<30} | {p6:>15.2f} | {t1:>7.2f} ({t1-p6:+.2f}) | "
            f"{tl:>6.2f} ({tl-p6:+.2f}) @{vl:.2f}x | {tf:>6.2f} ({tf-p6:+.2f}) @{vf:.2f}x | {s0:>6.2f} -> {sf:>6.2f}",
            flush=True,
        )
    print("-" * 130, flush=True)
    p6m = means["paper_layer6"]
    print(
        f"{'4-Benchmark Mean mAP@50:95':<30} | {p6m:>15.2f} | "
        f"{means['tristate_1x']:>7.2f} ({means['tristate_1x']-p6m:+.2f}) | "
        f"{means['tristate_lite_zoom']:>6.2f} ({means['tristate_lite_zoom']-p6m:+.2f}) @{mean_views_lite:.2f}x | "
        f"{means['tristate_full_zoom']:>6.2f} ({means['tristate_full_zoom']-p6m:+.2f}) @{mean_views_full:.2f}x | {'0 Blind HFlip':>18}",
        flush=True,
    )
    print("\n================ TRI-STATE DISENTANGLEMENT & 1.00x FAST-EXIT DIAGNOSTICS ============================", flush=True)
    for dname, d in diagnostics.items():
        print(
            f"{dname:<30} | Winner P(s2)={d['mean_posterior_winner_s0_s1_s2'][2]:.3f} | "
            f"Dup P(s1)={d['mean_posterior_competing_s0_s1_s2'][1]:.3f} | "
            f"BG P(s2)={d['mean_posterior_background_s0_s1_s2'][2]:.3f} (SNR={d['winner_to_bg_s2_snr']:.1f}x) | "
            f"1x Fast-Exit (Lite/Full)={d['pct_1x_fast_exit_lite']:.0f}%/{d['pct_1x_fast_exit_full']:.0f}%",
            flush=True,
        )
    print("=" * 130, flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
