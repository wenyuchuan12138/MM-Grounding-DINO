"""Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibration Head (Strict 1x Speed).

Trains two ultra-compact, single-scalar 1-to-1 IoU Quality Calibrators ONCE on a strictly
disjoint COCO-80 pool (never touching held-out COCO eval [750..1150) or any ODinW dataset),
and evaluates strictly at 1x single-pass speed (0 TTA, 0 HFlip, 0 ROI crops, 0 WBF) across
all 4 zero-shot benchmarks (COCO-80, ODinW-PascalVOC, ODinW-Aquarium, ODinW-HardHat):

  1. ``Paper Layer-6``   (     0 params, 1x): Frozen MM-Grounding-DINO-T(c3) baseline
  2. ``GeoIoU-Tiny``     ( 2,318 params, 1x): 100% O(256)-invariant 24-D geometry & spatial competition
  3. ``GeoIoU-Residual`` (12,531 params, 1x): 24-D geometry + dh_rel^{(6)} + zero-init bounded residual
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
from scripts.train_and_eval_neural_hmm import (
    NeuralHMMCacheItem,
    cache_neural_hmm_coco,
    collate_neural_hmm,
)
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
from src.iou_calibrator import (
    BaseIoUQualityCalibrator,
    ContinuousIoUQualityLoss,
    GeoIoUResidualHead,
    GeoIoUTinyHead,
)
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy

CHECKPOINT_VERSION = "scheme1_geo_iou_v1"


def count_trainable_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def train_or_load_calibrator(
    tag: str,
    model: BaseIoUQualityCalibrator,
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
            print(
                f"[Scheme 1] Loaded cached {tag} from {ckpt_path} "
                f"(best_val={payload.get('best_val_loss', -1.0):.4f}, beta={float(model.get_cal_beta().item()):.4f})",
                flush=True,
            )
            return payload.get("history", [])

    criterion = ContinuousIoUQualityLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        idxs = list(range(len(train_cache)))
        random.shuffle(idxs)
        tr_tot = tr_qfl = tr_rank = 0.0
        steps = 0
        for s in range(0, len(idxs), batch_size):
            batch = [train_cache[i] for i in idxs[s : s + batch_size]]
            traj, gt_b, gt_t, ev_t = collate_neural_hmm(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            u_hat = model(traj)
            losses = criterion(model, u_hat, traj, gt_b, gt_t, ev_t)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_tot += float(losses["total_loss"].item())
            tr_qfl += float(losses["loss_iou_qfl"].item())
            tr_rank += float(losses["loss_ranking"].item())
            steps += 1
        scheduler.step()

        model.eval()
        val_tot = val_qfl = val_rank = 0.0
        vsteps = 0
        with torch.no_grad():
            for s in range(0, len(val_cache), batch_size):
                batch = val_cache[s : s + batch_size]
                traj, gt_b, gt_t, ev_t = collate_neural_hmm(batch, device=device)
                u_hat = model(traj)
                losses = criterion(model, u_hat, traj, gt_b, gt_t, ev_t)
                val_tot += float(losses["total_loss"].item())
                val_qfl += float(losses["loss_iou_qfl"].item())
                val_rank += float(losses["loss_ranking"].item())
                vsteps += 1

        cur_beta = float(model.get_cal_beta().item())
        row = {
            "epoch": ep,
            "train_total": round(tr_tot / max(steps, 1), 4),
            "train_qfl": round(tr_qfl / max(steps, 1), 4),
            "train_rank": round(tr_rank / max(steps, 1), 4),
            "val_total": round(val_tot / max(vsteps, 1), 4),
            "val_qfl": round(val_qfl / max(vsteps, 1), 4),
            "val_rank": round(val_rank / max(vsteps, 1), 4),
            "cal_beta": round(cur_beta, 4),
        }
        history.append(row)
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"[{tag} Ep {ep:02d}/{epochs}] tr={row['train_total']:.4f} (qfl={row['train_qfl']:.4f}, rank={row['train_rank']:.4f}) "
                f"| val={row['val_total']:.4f} (qfl={row['val_qfl']:.4f}, rank={row['val_rank']:.4f}) | beta={cur_beta:.4f}",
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
            "tag": tag,
            "state_dict": best_state,
            "best_val_loss": best_val,
            "history": history,
        },
        ckpt_path,
    )
    return history


def _new_bucket_acc() -> dict[str, list[float]]:
    return {
        "high_iou_winner": [0.0, 0.0],  # [sum, count] for 1-to-1 winner with GT IoU >= 0.75
        "mid_iou_winner": [0.0, 0.0],   # [sum, count] for 1-to-1 winner with 0.50 <= GT IoU < 0.75
        "duplicate_loser": [0.0, 0.0],  # [sum, count] for non-winner with GT IoU >= 0.40 & peak_p >= 0.05
        "background": [0.0, 0.0],       # [sum, count] for max GT IoU < 0.10
    }


def _accumulate_quality_buckets(
    acc: dict[str, list[float]],
    u_np: np.ndarray,
    boxes_xyxy: torch.Tensor,
    raw_probs: torch.Tensor,
    gt_xyxy: torch.Tensor,
    gt_cids: list[int],
) -> None:
    Q = int(u_np.shape[0])
    peak_p = raw_probs.max(dim=-1).values.detach().cpu().numpy()
    if gt_xyxy.numel() == 0 or len(gt_cids) == 0:
        acc["background"][0] += float(u_np.sum())
        acc["background"][1] += float(Q)
        return

    iou_mat = pairwise_iou_xyxy(boxes_xyxy.cpu(), gt_xyxy.cpu()).numpy()  # (Q, M)
    max_iou = iou_mat.max(axis=-1)
    num_c = int(raw_probs.shape[-1])
    valid_cids = [min(max(int(c), 0), max(num_c - 1, 0)) for c in gt_cids]
    cls_mat = raw_probs[:, valid_cids].detach().cpu().numpy() if num_c > 0 else np.zeros_like(iou_mat)

    row_ind, col_ind = linear_sum_assignment(-iou_mat - 0.5 * cls_mat)
    is_winner = np.zeros((Q,), dtype=bool)
    for r, c in zip(row_ind, col_ind):
        iou_val = float(iou_mat[r, c])
        if iou_val >= 0.25:
            is_winner[r] = True
            if iou_val >= 0.75:
                acc["high_iou_winner"][0] += float(u_np[r])
                acc["high_iou_winner"][1] += 1.0
            elif iou_val >= 0.50:
                acc["mid_iou_winner"][0] += float(u_np[r])
                acc["mid_iou_winner"][1] += 1.0

    dup_mask = (~is_winner) & (max_iou >= 0.40) & (peak_p >= 0.05)
    bg_mask = (~is_winner) & (max_iou < 0.10)
    if dup_mask.any():
        acc["duplicate_loser"][0] += float(u_np[dup_mask].sum())
        acc["duplicate_loser"][1] += float(dup_mask.sum())
    if bg_mask.any():
        acc["background"][0] += float(u_np[bg_mask].sum())
        acc["background"][1] += float(bg_mask.sum())


def _finalize_bucket_acc(acc: dict[str, list[float]]) -> dict[str, float]:
    hi = acc["high_iou_winner"][0] / max(acc["high_iou_winner"][1], 1.0)
    mi = acc["mid_iou_winner"][0] / max(acc["mid_iou_winner"][1], 1.0)
    du = acc["duplicate_loser"][0] / max(acc["duplicate_loser"][1], 1.0)
    bg = acc["background"][0] / max(acc["background"][1], 1.0)
    return {
        "mean_u_high_iou_winner_ge75": round(hi, 4),
        "mean_u_mid_iou_winner_50_75": round(mi, 4),
        "mean_u_duplicate_loser_ge40": round(du, 4),
        "mean_u_background_lt10": round(bg, 4),
        "winner_to_duplicate_ratio": round(hi / max(du, 1e-4), 2),
        "winner_to_bg_snr": round(hi / max(bg, 1e-4), 2),
        "counts": {k: int(v[1]) for k, v in acc.items()},
    }


@torch.no_grad()
def eval_benchmark_geo_iou(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    tiny_head: GeoIoUTinyHead,
    res_head: GeoIoUResidualHead,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    tiny_head.eval()
    res_head.eval()

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_p6: dict[int, list[DetEntry]] = {}
    dets_tiny: dict[int, list[DetEntry]] = {}
    dets_res: dict[int, list[DetEntry]] = {}

    acc_tiny = _new_bucket_acc()
    acc_res = _new_bucket_acc()
    ms_backbone = 0.0
    ms_tiny = 0.0
    ms_res = 0.0

    for img_idx in tqdm(range(len(dataset)), desc=f"[Scheme 1 Strict 1x] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_cxcywh = sample.boxes_cxcywh.float()
        gt_xyxy_t = box_cxcywh_to_xyxy(gt_cxcywh)
        gt_xyxy_np = gt_xyxy_t.numpy()
        gt_areas = (gt_cxcywh[:, 2] * gt_cxcywh[:, 3]).numpy()
        cids_list = sample.class_ids.tolist()
        for k, cid in enumerate(cids_list):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy_np[k], area=float(gt_areas[k]))
            )

        t0 = time.perf_counter()
        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )
        boxes_l6_xyxy = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )
        ms_backbone += (time.perf_counter() - t0) * 1000.0

        # 1. Paper Layer-6 (0 params, 1x)
        _collect_dets(boxes_l6_xyxy, raw_probs, img_idx, dets_p6)

        # 2. GeoIoU-Tiny (2,318 params, 100% O(256)-invariant, 1x)
        t1 = time.perf_counter()
        u_tiny = tiny_head(g_traj)[0]
        probs_tiny = tiny_head.calibrate_probs(raw_probs, u_tiny)
        ms_tiny += (time.perf_counter() - t1) * 1000.0
        _collect_dets(boxes_l6_xyxy, probs_tiny, img_idx, dets_tiny)

        # 3. GeoIoU-Residual (12,531 params, geometry + dh_rel6 + bounded residual, 1x)
        t2 = time.perf_counter()
        u_res = res_head(g_traj)[0]
        probs_res = res_head.calibrate_probs(raw_probs, u_res)
        ms_res += (time.perf_counter() - t2) * 1000.0
        _collect_dets(boxes_l6_xyxy, probs_res, img_idx, dets_res)

        _accumulate_quality_buckets(acc_tiny, u_tiny.detach().cpu().numpy(), boxes_l6_xyxy, raw_probs, gt_xyxy_t, cids_list)
        _accumulate_quality_buckets(acc_res, u_res.detach().cpu().numpy(), boxes_l6_xyxy, raw_probs, gt_xyxy_t, cids_list)

    n_imgs = max(len(dataset), 1)
    num_c = len(class_names)
    metrics = {
        "paper_layer6": _compute_ap_suite(dets_p6, gts, num_c),
        "geo_iou_tiny_1x": _compute_ap_suite(dets_tiny, gts, num_c),
        "geo_iou_residual_1x": _compute_ap_suite(dets_res, gts, num_c),
    }
    diag = {
        "images": len(dataset),
        "backbone_ms_per_img": round(ms_backbone / n_imgs, 2),
        "geo_iou_tiny_overhead_ms_per_img": round(ms_tiny / n_imgs, 3),
        "geo_iou_residual_overhead_ms_per_img": round(ms_res / n_imgs, 3),
        "geo_iou_tiny_quality_buckets": _finalize_bucket_acc(acc_tiny),
        "geo_iou_residual_quality_buckets": _finalize_bucket_acc(acc_res),
    }
    return metrics, diag


def save_geo_iou_figure(summary: dict[str, Any], out_png: Path) -> None:
    benchmarks = summary["benchmarks"]
    diagnostics = summary["diagnostics"]
    domains = list(benchmarks.keys())
    short = [d.split(" ")[0] for d in domains]
    x = np.arange(len(short))

    n_tiny = summary["params"]["geo_iou_tiny"]
    n_res = summary["params"]["geo_iou_residual"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # Panel 1: Strict 1x Speed mAP@50:95
    w = 0.25
    v_p6 = [benchmarks[d]["paper_layer6"]["mAP50_95"] for d in domains]
    v_ti = [benchmarks[d]["geo_iou_tiny_1x"]["mAP50_95"] for d in domains]
    v_re = [benchmarks[d]["geo_iou_residual_1x"]["mAP50_95"] for d in domains]

    b1 = [
        axes[0].bar(x - w, v_p6, width=w, color="#94a3b8", label="Paper L6 (0 params, 1x)"),
        axes[0].bar(x, v_ti, width=w, color="#0ea5e9", label=f"GeoIoU-Tiny ({n_tiny:,} params, O(256)-Inv)"),
        axes[0].bar(x + w, v_re, width=w, color="#10b981", label=f"GeoIoU-Residual ({n_res:,} params, 1x)"),
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=10, ha="right")
    axes[0].set_ylabel("mAP@50:95 (%)")
    axes[0].set_title("Strict 1x Speed Open-Vocabulary mAP@50:95")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.0)
    for grp in b1:
        for bar in grp:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    # Panel 2: Gain Delta over Paper Layer-6 (+AP at Strict 1x Speed)
    w2 = 0.30
    d_ti = [ti - p6 for ti, p6 in zip(v_ti, v_p6)]
    d_re = [re - p6 for re, p6 in zip(v_re, v_p6)]
    axes[1].axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    b2 = [
        axes[1].bar(x - w2 / 2, d_ti, width=w2, color="#0ea5e9", label=f"GeoIoU-Tiny ({n_tiny:,} params) vs. Paper"),
        axes[1].bar(x + w2 / 2, d_re, width=w2, color="#10b981", label=f"GeoIoU-Residual ({n_res:,} params) vs. Paper"),
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=10, ha="right")
    axes[1].set_ylabel("mAP@50:95 Gain over Paper Layer-6 (+AP)")
    axes[1].set_title("1x Speed Gain Without TTA / Cropping / WBF")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.2)
    for grp in b2:
        for bar in grp:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.015
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.8)

    # Panel 3: Held-Out 1-to-1 Physical Quality Monotonicity across 4 Benchmarks
    bucket_keys = [
        ("mean_u_high_iou_winner_ge75", "1-to-1 Winner\n(IoU >= 0.75)"),
        ("mean_u_mid_iou_winner_50_75", "1-to-1 Winner\n(0.50 <= IoU < 0.75)"),
        ("mean_u_duplicate_loser_ge40", "Duplicate Loser\n(Lost 1-to-1, IoU >= 0.40)"),
        ("mean_u_background_lt10", "Background\n(IoU < 0.10)"),
    ]
    xb = np.arange(len(bucket_keys))
    tiny_means = [
        float(np.mean([diagnostics[d]["geo_iou_tiny_quality_buckets"][k] for d in domains]))
        for k, _ in bucket_keys
    ]
    res_means = [
        float(np.mean([diagnostics[d]["geo_iou_residual_quality_buckets"][k] for d in domains]))
        for k, _ in bucket_keys
    ]
    b3 = [
        axes[2].bar(xb - 0.16, tiny_means, width=0.32, color="#0ea5e9", label="GeoIoU-Tiny (O(256)-Invariant)"),
        axes[2].bar(xb + 0.16, res_means, width=0.32, color="#10b981", label="GeoIoU-Residual"),
    ]
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels([lbl for _, lbl in bucket_keys], fontsize=8.0)
    axes[2].set_ylim(0.0, max(max(tiny_means + res_means) * 1.18, 0.50))
    axes[2].set_ylabel("Mean Predicted Quality u_hat in (0, 1)")
    axes[2].set_title("Held-Out 1-to-1 Quality Monotonicity & Duplicate Suppression")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.2)
    for grp in b3:
        for bar in grp:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        "Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibration Head (2.3K / 12.5K Params, Strict 1x Speed)",
        fontsize=12.0,
    )
    fig.subplots_adjust(top=0.86, bottom=0.15, left=0.05, right=0.98, wspace=0.22)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimalist Scheme 1: 1-to-1 Localization Quality Head (Strict 1x Speed).")
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    p.add_argument("--coco-train-samples", type=int, default=2000)
    p.add_argument("--coco-eval-samples", type=int, default=400)
    p.add_argument("--voc-samples", type=int, default=400)
    p.add_argument("--hardhat-samples", type=int, default=400)
    p.add_argument("--top-k-queries", type=int, default=180)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--output-dir", type=str, default="outputs/scheme1_geo_iou")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Scheme 1: GeoIoU 1x] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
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
    tiny_head = GeoIoUTinyHead().to(args.device)
    set_seed(args.seed)
    res_head = GeoIoUResidualHead(d_model=256).to(args.device)

    n_tiny = count_trainable_params(tiny_head)
    n_res = count_trainable_params(res_head)
    print(
        f"[Scheme 1] Disjoint COCO-80 pool: train={len(tr_indices)}, val={len(va_indices)}, heldout_eval={eval_start}..{eval_end}\n"
        f"  - GeoIoUTinyHead     : {n_tiny:,} params ({100.0 * n_tiny / 172e6:.4f}% of 172M backbone, 0 semantic weights, O(256)-invariant)\n"
        f"  - GeoIoUResidualHead : {n_res:,} params ({100.0 * n_res / 172e6:.4f}% of 172M backbone, geometry + dh_rel6 + zero-init residual)",
        flush=True,
    )

    tiny_ckpt = out_dir / "best_geo_iou_tiny.pt"
    res_ckpt = out_dir / "best_geo_iou_residual.pt"
    need_cache = args.retrain or (not tiny_ckpt.exists()) or (not res_ckpt.exists())
    if not need_cache:
        for cp in (tiny_ckpt, res_ckpt):
            pl = torch.load(cp, map_location="cpu", weights_only=False)
            if not (isinstance(pl, dict) and pl.get("version") == CHECKPOINT_VERSION):
                need_cache = True
                break

    if need_cache:
        train_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, tr_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
        val_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, va_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
    else:
        train_cache, val_cache = [], []

    set_seed(args.seed)
    hist_tiny = train_or_load_calibrator(
        "GeoIoU-Tiny (2.3K)", tiny_head, train_cache, val_cache,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        device=args.device, ckpt_path=tiny_ckpt, retrain=args.retrain,
    )
    set_seed(args.seed)
    hist_res = train_or_load_calibrator(
        "GeoIoU-Residual (12.5K)", res_head, train_cache, val_cache,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        device=args.device, ckpt_path=res_ckpt, retrain=args.retrain,
    )

    del train_cache, val_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
        m, d = eval_benchmark_geo_iou(short_tag, ds_obj, cnames, extractor, tiny_head, res_head, args.device)
        benchmarks[key_name] = m
        diagnostics[key_name] = d

    beta_tiny = round(float(tiny_head.get_cal_beta().item()), 4)
    beta_res = round(float(res_head.get_cal_beta().item()), 4)
    mean_p6 = round(float(np.mean([benchmarks[k]["paper_layer6"]["mAP50_95"] for k in benchmarks])), 2)
    mean_tiny = round(float(np.mean([benchmarks[k]["geo_iou_tiny_1x"]["mAP50_95"] for k in benchmarks])), 2)
    mean_res = round(float(np.mean([benchmarks[k]["geo_iou_residual_1x"]["mAP50_95"] for k in benchmarks])), 2)

    summary = {
        "method": "Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibration Head (Strict 1x Speed)",
        "backbone": spec["checkpoint"],
        "inference_views_per_image": 1.0,
        "params": {
            "paper_layer6": 0,
            "geo_iou_tiny": n_tiny,
            "geo_iou_residual": n_res,
        },
        "learned_cal_beta": {
            "geo_iou_tiny": beta_tiny,
            "geo_iou_residual": beta_res,
        },
        "coco_train_pool_size": len(disjoint_pool),
        "four_benchmark_mean_mAP50_95": {
            "paper_layer6": mean_p6,
            "geo_iou_tiny_1x": mean_tiny,
            "geo_iou_residual_1x": mean_res,
        },
        "benchmarks": benchmarks,
        "diagnostics": diagnostics,
        "train_history": {
            "geo_iou_tiny": hist_tiny,
            "geo_iou_residual": hist_res,
        },
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t_start, 1),
    }

    out_json = out_dir / "geo_iou_summary.json"
    out_png = out_dir / "geo_iou_ablation.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_geo_iou_figure(summary, out_png)

    print("\n================ MINIMALIST SCHEME 1: 1-TO-1 LOCALIZATION QUALITY HEAD (STRICT 1x SPEED) ================", flush=True)
    print(
        f"GeoIoU-Tiny: {n_tiny:,} params (beta={beta_tiny:.4f}, O(256)-Inv) | "
        f"GeoIoU-Residual: {n_res:,} params (beta={beta_res:.4f}) | Views/img: 1.00",
        flush=True,
    )
    print(
        f"{'Benchmark':<31} | {'Paper L6 (0)':>12} | {'GeoIoU-Tiny (2.3K)':>19} | {'GeoIoU-Residual (12.5K)':>24} | {'AP_S@50 (L6->Res)':>18}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper_layer6"]["mAP50_95"]
        ti = res["geo_iou_tiny_1x"]["mAP50_95"]
        re = res["geo_iou_residual_1x"]["mAP50_95"]
        s_p6 = res["paper_layer6"]["AP_Small_50"]
        s_re = res["geo_iou_residual_1x"]["AP_Small_50"]
        print(
            f"{dname:<31} | {p6:>12.2f} | {ti:>10.2f} ({ti-p6:+.2f}) | "
            f"{re:>14.2f} ({re-p6:+.2f}) | {s_p6:>7.2f} -> {s_re:>6.2f}",
            flush=True,
        )
    print("-" * 116, flush=True)
    print(
        f"{'4-Benchmark Mean mAP@50:95':<31} | {mean_p6:>12.2f} | {mean_tiny:>10.2f} ({mean_tiny-mean_p6:+.2f}) | "
        f"{mean_res:>14.2f} ({mean_res-mean_p6:+.2f}) | {'1.00x Speed':>18}",
        flush=True,
    )
    print("\n================ HELD-OUT 1-TO-1 QUALITY MONOTONICITY (u_hat: High-IoU > Mid-IoU > Dup > BG) ===========", flush=True)
    for dname, d in diagnostics.items():
        qb = d["geo_iou_residual_quality_buckets"]
        print(
            f"{dname:<31} | Winner>=.75: {qb['mean_u_high_iou_winner_ge75']:.3f} | "
            f"Winner.50-.75: {qb['mean_u_mid_iou_winner_50_75']:.3f} | "
            f"DupLoser: {qb['mean_u_duplicate_loser_ge40']:.3f} | "
            f"BG: {qb['mean_u_background_lt10']:.3f} | "
            f"Overhead: {d['geo_iou_residual_overhead_ms_per_img']:.2f} ms",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
