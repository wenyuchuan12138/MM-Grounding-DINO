"""Route 2: Train Pure 1-to-1 Hungarian Neural-HMM (~42K params) on COCO-80 & Eval Zero-Shot on 4 Benchmarks.

Compares strictly zero-shot across Paper Table 3 & Table 14 (COCO-80, PascalVOC, Aquarium, HardHat):
    1. Paper MM-G-T(c3) Layer-6 (1x speed)
    2. Pure Neural-HMM (1x single-pass Bayesian calibration, 0 semantic corruption)
    3. Neural-HMM + POMDP (Ours Route 2: s1-driven Macro-ROIs + s2-weighted Bayesian WBF)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from dataclasses import dataclass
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
from torch.utils.data import DataLoader, Dataset, Subset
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
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.hmm_decoder import NeuralHMMLoss, NeuralHMMPOMDPDetector, NeuralLatentHMMDecoder
from src.utils.datasets import CocoDetectionDataset, collate_detection_samples
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy


@dataclass
class NeuralHMMCacheItem:
    layer_logits: torch.Tensor          # (L, K, T_valid) fp16
    layer_boxes: torch.Tensor           # (L, K, 4) fp16
    layer_hidden_states: torch.Tensor   # (L, K, D) fp16
    text_token_mask: torch.Tensor       # (T_valid,) bool
    eval_token_mask: torch.Tensor       # (T_valid,) bool
    gt_boxes: torch.Tensor              # (M, 4) fp32
    gt_token_masks: torch.Tensor        # (M, T_valid) fp32


@torch.no_grad()
def cache_neural_hmm_coco(
    extractor: LLMDetBackboneExtractor,
    dataset: Dataset,
    class_names: list[str],
    top_k_queries: int,
    batch_size: int,
    device: str,
) -> list[NeuralHMMCacheItem]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_detection_samples)
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    cache: list[NeuralHMMCacheItem] = []

    for samples in tqdm(loader, desc=f"[Route 2 Cache] COCO-80 ({len(dataset)} imgs, K={top_k_queries})"):
        images = [s.image for s in samples]
        labels_batch = [class_names for _ in samples]
        inputs = extractor.prepare_inputs(images, labels_batch, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
        if traj.layer_hidden_states is None:
            raise RuntimeError("Backbone extractor did not return layer_hidden_states.")

        spans = extractor.match_label_token_spans(inputs["input_ids"], tokenizer, class_names)
        for b in range(traj.layer_boxes.shape[0]):
            mask_b = traj.text_token_mask[b]
            valid_idx = mask_b.nonzero(as_tuple=False)
            t_valid = int(valid_idx.max().item()) + 1 if valid_idx.numel() > 0 else 1

            eval_tok = torch.zeros((t_valid,), dtype=torch.bool)
            for sp in spans:
                for tok_i in sp:
                    if tok_i < t_valid:
                        eval_tok[tok_i] = True

            cids = samples[b].class_ids.tolist()
            gt_tok = torch.zeros((len(cids), t_valid), dtype=torch.float32)
            for m_i, cid in enumerate(cids):
                if 0 <= cid < len(spans):
                    for tok_i in spans[cid]:
                        if tok_i < t_valid:
                            gt_tok[m_i, tok_i] = 1.0

            gt_b = samples[b].boxes_cxcywh.to(device=device, dtype=torch.float32)
            last_l = torch.nan_to_num(traj.layer_logits[b, -1, :, :t_valid].float(), nan=-20.0, neginf=-20.0, posinf=20.0)
            q_scores = torch.sigmoid(last_l).masked_fill(~eval_tok.to(device).unsqueeze(0), 0.0).max(dim=-1).values
            Q = int(q_scores.shape[0])
            k_eff = min(Q, top_k_queries)
            keep_mask = torch.zeros((Q,), dtype=torch.bool, device=device)
            keep_mask[torch.topk(q_scores, k=k_eff).indices] = True
            if gt_b.numel() > 0:
                last_b = traj.layer_boxes[b, -1].float()
                iou_m = pairwise_iou_xyxy(box_cxcywh_to_xyxy(last_b), box_cxcywh_to_xyxy(gt_b))
                keep_mask |= iou_m.max(dim=-1).values >= 0.35
            keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(-1)
            if keep_idx.numel() > top_k_queries:
                keep_idx = keep_idx[torch.topk(q_scores[keep_idx], k=top_k_queries).indices]
            elif keep_idx.numel() < k_eff:
                keep_idx = torch.topk(q_scores, k=k_eff).indices

            cache.append(
                NeuralHMMCacheItem(
                    layer_logits=traj.layer_logits[b, :, keep_idx, :t_valid].detach().to("cpu", dtype=torch.float16),
                    layer_boxes=traj.layer_boxes[b, :, keep_idx, :].detach().to("cpu", dtype=torch.float16),
                    layer_hidden_states=traj.layer_hidden_states[b, :, keep_idx, :].detach().to("cpu", dtype=torch.float16),
                    text_token_mask=mask_b[:t_valid].detach().to("cpu"),
                    eval_token_mask=eval_tok,
                    gt_boxes=samples[b].boxes_cxcywh.detach().to("cpu", dtype=torch.float32),
                    gt_token_masks=gt_tok,
                )
            )
    return cache


def collate_neural_hmm(
    batch: list[NeuralHMMCacheItem],
    device: str,
) -> tuple[DecoderTrajectory, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    bsz = len(batch)
    num_layers = batch[0].layer_boxes.shape[0]
    d_model = batch[0].layer_hidden_states.shape[-1]
    max_q = max(int(it.layer_boxes.shape[1]) for it in batch)
    max_t = max(int(it.layer_logits.shape[-1]) for it in batch)

    logits = torch.full((bsz, num_layers, max_q, max_t), -20.0, dtype=torch.float32)
    boxes = torch.full((bsz, num_layers, max_q, 4), 0.5, dtype=torch.float32)
    hidden = torch.zeros((bsz, num_layers, max_q, d_model), dtype=torch.float32)
    masks = torch.zeros((bsz, max_t), dtype=torch.bool)
    gt_b_list, gt_t_list, ev_t_list = [], [], []

    for i, it in enumerate(batch):
        kq, tl = it.layer_boxes.shape[1], it.layer_logits.shape[-1]
        logits[i, :, :kq, :tl] = it.layer_logits.float()
        boxes[i, :, :kq, :] = it.layer_boxes.float()
        hidden[i, :, :kq, :] = it.layer_hidden_states.float()
        masks[i, :tl] = it.text_token_mask

        gt_b_list.append(it.gt_boxes.to(device))
        gt_pad = torch.zeros((it.gt_token_masks.shape[0], max_t), dtype=torch.float32, device=device)
        gt_pad[:, :tl] = it.gt_token_masks.to(device)
        gt_t_list.append(gt_pad)
        ev_pad = torch.zeros((max_t,), dtype=torch.bool, device=device)
        ev_pad[:tl] = it.eval_token_mask.to(device)
        ev_t_list.append(ev_pad)

    traj = DecoderTrajectory(
        layer_logits=logits.to(device),
        layer_boxes=boxes.to(device),
        layer_hidden_states=hidden.to(device),
        init_reference_points=boxes[:, 0].to(device),
        text_token_mask=masks.to(device),
    )
    return traj, gt_b_list, gt_t_list, ev_t_list


def train_neural_hmm(
    model: NeuralLatentHMMDecoder,
    train_cache: list[NeuralHMMCacheItem],
    val_cache: list[NeuralHMMCacheItem],
    epochs: int,
    lr: float,
    batch_size: int,
    device: str,
    save_path: Path,
) -> list[dict[str, float]]:
    criterion = NeuralHMMLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        idxs = list(range(len(train_cache)))
        random.shuffle(idxs)
        tr_tot = tr_hmm = tr_rank = 0.0
        steps = 0
        for s in range(0, len(idxs), batch_size):
            batch = [train_cache[i] for i in idxs[s : s + batch_size]]
            traj, gt_b, gt_t, ev_t = collate_neural_hmm(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            out = model(traj)
            losses = criterion(model, out, traj, gt_b, gt_t, ev_t)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_tot += float(losses["total_loss"].item())
            tr_hmm += float(losses["loss_hmm_state"].item())
            tr_rank += float(losses["loss_ranking"].item())
            steps += 1
        scheduler.step()

        model.eval()
        val_tot = val_hmm = val_rank = 0.0
        vsteps = 0
        with torch.no_grad():
            for s in range(0, len(val_cache), batch_size):
                batch = val_cache[s : s + batch_size]
                traj, gt_b, gt_t, ev_t = collate_neural_hmm(batch, device=device)
                out = model(traj)
                losses = criterion(model, out, traj, gt_b, gt_t, ev_t)
                val_tot += float(losses["total_loss"].item())
                val_hmm += float(losses["loss_hmm_state"].item())
                val_rank += float(losses["loss_ranking"].item())
                vsteps += 1

        cur_beta = float(model.get_cal_beta().item())
        row = {
            "epoch": ep,
            "train_total": round(tr_tot / max(steps, 1), 4),
            "train_hmm_ce": round(tr_hmm / max(steps, 1), 4),
            "train_rank": round(tr_rank / max(steps, 1), 4),
            "val_total": round(val_tot / max(vsteps, 1), 4),
            "val_hmm_ce": round(val_hmm / max(vsteps, 1), 4),
            "val_rank": round(val_rank / max(vsteps, 1), 4),
            "cal_beta": round(cur_beta, 4),
        }
        history.append(row)
        print(
            f"[Epoch {ep:02d}/{epochs}] tr={row['train_total']:.4f} (ce={row['train_hmm_ce']:.4f}, rank={row['train_rank']:.4f}) "
            f"| val={row['val_total']:.4f} (ce={row['val_hmm_ce']:.4f}, rank={row['val_rank']:.4f}) | beta={cur_beta:.4f}",
            flush=True,
        )
        if row["val_total"] < best_val:
            best_val = row["val_total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "route2.5", "state_dict": best_state, "best_val_loss": best_val, "history": history}, save_path)
    return history


@torch.no_grad()
def eval_benchmark_route2(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    neural_hmm: NeuralLatentHMMDecoder,
    pomdp_detector: NeuralHMMPOMDPDetector,
    device: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    neural_hmm.eval()

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_p6: dict[int, list[DetEntry]] = {}
    dets_1x: dict[int, list[DetEntry]] = {}
    dets_pomdp: dict[int, list[DetEntry]] = {}

    tot_views = 0
    obj_post_sum = np.zeros((6, 3), dtype=np.float64)
    bg_post_sum = np.zeros((6, 3), dtype=np.float64)
    obj_cnt = bg_cnt = 0

    for img_idx in tqdm(range(len(dataset)), desc=f"[Route 2 Zero-Shot] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
        gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
        for k, cid in enumerate(sample.class_ids.tolist()):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k])))

        g_in = extractor.prepare_inputs(sample.image, class_names, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            g_traj = extractor(
                pixel_values=g_in["pixel_values"],
                input_ids=g_in["input_ids"],
                token_type_ids=g_in.get("token_type_ids"),
                attention_mask=g_in.get("attention_mask"),
                pixel_mask=g_in.get("pixel_mask"),
            )

        raw_boxes = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )

        # 1. Paper Layer-6 (1x)
        _collect_dets(raw_boxes, raw_probs, img_idx, dets_p6)

        # 2. Pure Neural-HMM Route 2.5 (1x Forward-Backward smoothed boxes + learned ranking beta)
        g_hmm = neural_hmm(g_traj)
        eff_beta = pomdp_detector._effective_beta()
        stab_boxes_xyxy = box_cxcywh_to_xyxy(g_hmm.stabilized_boxes[0].float()).clamp(0.0, 1.0)
        probs_1x = neural_hmm.calibrate_phrase_probs(raw_probs, g_hmm.converged_belief[0], beta=eff_beta)
        _collect_dets(stab_boxes_xyxy, probs_1x, img_idx, dets_1x)

        # 3. Route 2.5: Adaptive-Scale s1-POMDP Active Re-Observation + s2 Bayesian WBF
        res_p = pomdp_detector.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            global_hmm_posteriors=g_hmm.state_posteriors[0],
            global_stabilized_boxes=g_hmm.stabilized_boxes[0],
            max_per_image=100,
        )
        tot_views += res_p.num_views_run
        for k in range(len(res_p.scores)):
            cid = int(res_p.class_ids[k])
            dets_pomdp.setdefault(cid, []).append(
                DetEntry(image_idx=img_idx, score=float(res_p.scores[k]), box_xyxy=res_p.boxes_xyxy_norm[k])
            )

        if g_hmm.state_posteriors.shape[1] == 6:
            post_np = g_hmm.state_posteriors[0].cpu().numpy()
            peak = raw_probs.max(dim=-1).values.cpu().numpy()
            om = peak >= 0.30
            bm = peak < 0.08
            if om.any():
                obj_post_sum += post_np[:, om, :].sum(axis=1)
                obj_cnt += int(om.sum())
            if bm.any():
                bg_post_sum += post_np[:, bm, :].sum(axis=1)
                bg_cnt += int(bm.sum())

    metrics = {
        "paper_layer6": _compute_ap_suite(dets_p6, gts, len(class_names)),
        "pure_neural_hmm_1x": _compute_ap_suite(dets_1x, gts, len(class_names)),
        "neural_hmm_pomdp_route2": _compute_ap_suite(dets_pomdp, gts, len(class_names)),
        "avg_views": round(tot_views / max(len(dataset), 1), 2),
    }
    stats = {
        "obj_post_sum": obj_post_sum,
        "obj_cnt": np.array([obj_cnt], dtype=np.int64),
        "bg_post_sum": bg_post_sum,
        "bg_cnt": np.array([bg_cnt], dtype=np.int64),
    }
    return metrics, stats


def save_route2_figure(
    summary: dict[str, Any],
    obj_mean: np.ndarray,
    bg_mean: np.ndarray,
    learned_A: np.ndarray,
    out_png: Path,
) -> None:
    domains = list(summary["benchmarks"].keys())
    short = [d.split(" ")[0] for d in domains]
    p6 = [summary["benchmarks"][d]["paper_layer6"]["mAP50_95"] for d in domains]
    h1 = [summary["benchmarks"][d]["pure_neural_hmm_1x"]["mAP50_95"] for d in domains]
    r2 = [summary["benchmarks"][d]["neural_hmm_pomdp_route2"]["mAP50_95"] for d in domains]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    x = np.arange(len(short))
    w = 0.26
    b1 = axes[0].bar(x - w, p6, width=w, color="#7c8798", label="Paper L6 (1x)")
    b2 = axes[0].bar(x, h1, width=w, color="#4c78a8", label="Pure Neural-HMM (1x)")
    b3 = axes[0].bar(x + w, r2, width=w, color="#10b981", label="Neural-HMM + POMDP (Ours)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=10, ha="right")
    axes[0].set_ylabel("mAP@50:95 (%)")
    axes[0].set_title("Zero-Shot 4-Benchmark Comparison")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    layers = np.arange(1, 7)
    axes[1].plot(layers, obj_mean[:, 2], "o-", color="#10b981", linewidth=2.2, label="Object: alpha(s2)")
    axes[1].plot(layers, obj_mean[:, 1], "s--", color="#f59e0b", linewidth=1.8, label="Object: alpha(s1)")
    axes[1].plot(layers, bg_mean[:, 2], "o:", color="#ef4444", linewidth=2.0, label="Background: alpha(s2)")
    axes[1].plot(layers, bg_mean[:, 0], "v-", color="#334155", linewidth=1.9, label="Background: alpha(s0)")
    axes[1].set_xticks(layers)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_xlabel("Decoder Layer (Markov Step l = 1..6)")
    axes[1].set_ylabel("Mean Posterior Belief")
    axes[1].set_title(f"1-to-1 Hungarian HMM (BG s2: {bg_mean[-1, 2]:.3f})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    im = axes[2].imshow(learned_A, cmap="Blues", vmin=0.0, vmax=1.0)
    names_s = ["s0 BG", "s1 Trans", "s2 Obj"]
    axes[2].set_xticks([0, 1, 2]); axes[2].set_xticklabels(names_s)
    axes[2].set_yticks([0, 1, 2]); axes[2].set_yticklabels(names_s)
    axes[2].set_title("Learned 3x3 Transition Matrix A_theta")
    for r in range(3):
        for c in range(3):
            axes[2].text(c, r, f"{learned_A[r, c]:.3f}", ha="center", va="center",
                         color="white" if learned_A[r, c] > 0.55 else "black", fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle("Route 2.5: Forward-Backward Ranking-Calibrated Neural-HMM (~43K) + Adaptive-Scale s1-POMDP")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Route 2 Pure Neural-HMM (~42K params) + s1-POMDP training & 4-benchmark eval.")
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
    p.add_argument("--belief-beta", type=float, default=-1.0, help="<0 uses learned cal_beta from Neural-HMM.")
    p.add_argument("--max-macro-rois", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=str, default="outputs/latent_hmm_step2")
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
    print(f"[Route 2 Neural-HMM + POMDP] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"], fallback_checkpoint=spec["fallback"], freeze=True, device=args.device
    )

    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    eval_start = 750
    eval_end = 750 + args.coco_eval_samples
    needed = max(eval_end + args.coco_train_samples, 1150 + args.coco_train_samples)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=min(5000, needed), shuffle_seed=2026)

    # Strictly disjoint COCO training pool: [0..750) U [eval_end..end), never touching eval [750..1150)!
    disjoint_pool = list(range(0, min(eval_start, len(full_coco)))) + list(range(min(eval_end, len(full_coco)), len(full_coco)))
    disjoint_pool = disjoint_pool[: args.coco_train_samples]
    n_val = max(120, int(0.10 * len(disjoint_pool)))
    tr_indices = disjoint_pool[:-n_val]
    va_indices = disjoint_pool[-n_val:]
    print(f"[Route 2.5] Disjoint COCO pool: train={len(tr_indices)}, val={len(va_indices)}, heldout_eval={eval_start}..{eval_end}", flush=True)

    train_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, tr_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
    val_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, va_indices), full_coco.class_names, args.top_k_queries, 2, args.device)

    neural_hmm = NeuralLatentHMMDecoder(d_model=256, hidden_dim=64).to(args.device)
    n_params = int(sum(p.numel() for p in neural_hmm.parameters() if p.requires_grad))
    print(f"[Route 2.5] Pure Neural-HMM trainable params: {n_params:,} ({100.0*n_params/172e6:.4f}% of frozen 172M backbone)", flush=True)

    history = train_neural_hmm(
        neural_hmm, train_cache, val_cache, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, device=args.device, save_path=out_dir / "best_neural_hmm.pt",
    )
    del train_cache, val_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    learned_beta = float(neural_hmm.get_cal_beta().item())
    eff_beta = learned_beta if args.belief_beta < 0.0 else float(args.belief_beta)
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

    benchmarks: dict[str, Any] = {}
    tot_obj_sum = np.zeros((6, 3), dtype=np.float64)
    tot_bg_sum = np.zeros((6, 3), dtype=np.float64)
    tot_obj_cnt = tot_bg_cnt = 0

    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.coco_eval_samples))))
    m, st = eval_benchmark_route2("COCO-80", coco_eval, full_coco.class_names, extractor, neural_hmm, pomdp_detector, args.device)
    benchmarks["COCO-80 (Paper Table 3)"] = m
    tot_obj_sum += st["obj_post_sum"]; tot_obj_cnt += int(st["obj_cnt"][0])
    tot_bg_sum += st["bg_post_sum"]; tot_bg_cnt += int(st["bg_cnt"][0])

    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.voc_samples)
    m, st = eval_benchmark_route2("ODinW35 PascalVOC", voc_ds, voc_ds.class_names, extractor, neural_hmm, pomdp_detector, args.device)
    benchmarks["ODinW-PascalVOC (Paper Tab.14)"] = m
    tot_obj_sum += st["obj_post_sum"]; tot_obj_cnt += int(st["obj_cnt"][0])
    tot_bg_sum += st["bg_post_sum"]; tot_bg_cnt += int(st["bg_cnt"][0])

    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann)
    m, st = eval_benchmark_route2("ODinW35 Aquarium", aq_ds, aq_ds.class_names, extractor, neural_hmm, pomdp_detector, args.device)
    benchmarks["ODinW-Aquarium (Paper Tab.14)"] = m
    tot_obj_sum += st["obj_post_sum"]; tot_obj_cnt += int(st["obj_cnt"][0])
    tot_bg_sum += st["bg_post_sum"]; tot_bg_cnt += int(st["bg_cnt"][0])

    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_samples, class_names_override=HARDHAT_CLASSES)
    m, st = eval_benchmark_route2("ODinW35 HardHatWorkers", hh_ds, HARDHAT_CLASSES, extractor, neural_hmm, pomdp_detector, args.device)
    benchmarks["ODinW-HardHat (Paper Tab.14)"] = m
    tot_obj_sum += st["obj_post_sum"]; tot_obj_cnt += int(st["obj_cnt"][0])
    tot_bg_sum += st["bg_post_sum"]; tot_bg_cnt += int(st["bg_cnt"][0])

    obj_mean = tot_obj_sum / max(tot_obj_cnt, 1)
    bg_mean = tot_bg_sum / max(tot_bg_cnt, 1)
    learned_A = torch.softmax(neural_hmm.log_A_raw.detach().cpu(), dim=-1).numpy()

    summary = {
        "method": "Route 2.5: Forward-Backward Ranking-Calibrated Neural-HMM (~43K) + Adaptive-Scale s1-POMDP",
        "backbone": spec["checkpoint"],
        "trainable_params": n_params,
        "coco_train_pool_size": len(disjoint_pool),
        "belief_beta": round(eff_beta, 4),
        "learned_cal_beta": round(learned_beta, 4),
        "learned_transition_matrix": np.round(learned_A, 4).tolist(),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "train_history": history,
        "benchmarks": benchmarks,
        "final_layer_s2_separation": {
            "object_queries_mean_s2": round(float(obj_mean[-1, 2]), 4),
            "background_queries_mean_s2": round(float(bg_mean[-1, 2]), 4),
        },
    }

    out_json = out_dir / "step2_summary.json"
    out_png = out_dir / "neural_hmm_step2_results.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_route2_figure(summary, obj_mean, bg_mean, learned_A, out_png)

    print("\n================ ROUTE 2.5: FB NEURAL-HMM + ADAPTIVE s1-POMDP vs. PAPER TABLE 3 & 14 ================", flush=True)
    print(f"Neural-HMM: {n_params:,} params | COCO pool: {len(disjoint_pool)} | Learned beta={learned_beta:.4f} (used={eff_beta:.4f})", flush=True)
    print(f"{'Benchmark':<31} | {'Paper L6':>9} | {'HMM 1x':>10} | {'HMM+POMDP':>17} | {'AP_S@50 (L6->R2)':>17} | {'Views':>5}", flush=True)
    print("-" * 116, flush=True)
    for dname, res in benchmarks.items():
        p6, h1, r2 = res["paper_layer6"], res["pure_neural_hmm_1x"], res["neural_hmm_pomdp_route2"]
        d_1x = h1["mAP50_95"] - p6["mAP50_95"]
        d_r2 = r2["mAP50_95"] - p6["mAP50_95"]
        print(
            f"{dname:<31} | {p6['mAP50_95']:>9.2f} | {h1['mAP50_95']:>5.2f}({d_1x:+.2f}) | "
            f"{r2['mAP50_95']:>8.2f} ({d_r2:+.2f}) | "
            f"{p6['AP_Small_50']:>6.2f}->{r2['AP_Small_50']:>6.2f}  | {res['avg_views']:>5.2f}",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(f"Final-Layer s2 Belief -> Object: {obj_mean[-1, 2]:.3f} | Background: {bg_mean[-1, 2]:.3f}", flush=True)
    print("Learned Transition Matrix A_theta:", np.round(learned_A, 3).tolist(), flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
