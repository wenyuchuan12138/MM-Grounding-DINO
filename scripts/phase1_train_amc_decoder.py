"""Phase 1: Train Route 3 Absorbing Markov Chain Decoder (AMC-Decoder) on Frozen LLMDet-Tiny.

Freezes Swin-T + BERT + Feature Enhancer + 6-layer Decoder, training ONLY the lightweight
MarkovAbsorptionGate and zero-initialized TransientQueryRefiner (< 0.5M trainable params)
with PonderNet + Observability Calibration loss.

Optimization for Colab T4 (16GB):
Since the LLMDet-Tiny backbone is 100% frozen, we extract the 6-layer DecoderTrajectory
features ONCE (~2 mins on T4 for 800 train + 200 val images, cached in compact FP16 CPU RAM),
then train AMC-Decoder for 12 epochs in ~10 seconds total — preventing 40-minute runs and
Colab idle disconnects! Also flushes train_history.json every epoch and evaluates TP/FP
Observability AUROC & stratified exit depth at completion.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_decoder.losses import AMCDecoderLoss
from src.utils.datasets import YoloDetectionDataset, collate_detection_samples, load_yaml_config
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class CachedSampleTrajectory:
    """Compact CPU FP16 cached 6-layer trajectory for a single image."""

    layer_logits: torch.Tensor          # (L, Q, T_valid) float16
    layer_boxes: torch.Tensor           # (L, Q, 4) float16
    layer_hidden_states: torch.Tensor   # (L, Q, D) float16
    init_reference_points: torch.Tensor  # (Q, 4) float16
    text_token_mask: torch.Tensor       # (T_valid,) bool
    gt_boxes: torch.Tensor              # (M, 4) float32


def compute_binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistics (zero sklearn dependency)."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Handle ties via average rank
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg_rank = 0.5 * (i + 1 + j + 1)
            ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[pos].sum()
    auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auroc)


@torch.no_grad()
def extract_cached_trajectories(
    extractor: LLMDetBackboneExtractor,
    loader: DataLoader,
    device: str,
    use_fp16: bool,
    desc: str,
) -> list[CachedSampleTrajectory]:
    """Run frozen LLMDet-Tiny once over the split and cache compact FP16 trajectories in CPU RAM."""
    cache: list[CachedSampleTrajectory] = []
    for samples in tqdm(loader, desc=desc):
        images = [s.image for s in samples]
        labels_batch = [s.class_names for s in samples]
        inputs = extractor.prepare_inputs(images, labels_batch, device=device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )

        bsz = traj.layer_boxes.shape[0]
        for b in range(bsz):
            mask_b = traj.text_token_mask[b]
            valid_indices = mask_b.nonzero(as_tuple=False)
            t_valid = int(valid_indices.max().item()) + 1 if valid_indices.numel() > 0 else 1

            cache.append(
                CachedSampleTrajectory(
                    layer_logits=traj.layer_logits[b, :, :, :t_valid].detach().to("cpu", dtype=torch.float16),
                    layer_boxes=traj.layer_boxes[b].detach().to("cpu", dtype=torch.float16),
                    layer_hidden_states=traj.layer_hidden_states[b].detach().to("cpu", dtype=torch.float16),
                    init_reference_points=traj.init_reference_points[b].detach().to("cpu", dtype=torch.float16),
                    text_token_mask=mask_b[:t_valid].detach().to("cpu"),
                    gt_boxes=samples[b].boxes_cxcywh.detach().to("cpu", dtype=torch.float32),
                )
            )
    return cache


def collate_cached_batch(batch: list[CachedSampleTrajectory], device: str) -> tuple[DecoderTrajectory, list[torch.Tensor]]:
    """Stack cached per-image trajectories into a batched DecoderTrajectory on target device."""
    max_t = max(int(item.layer_logits.shape[-1]) for item in batch)
    bsz = len(batch)
    num_layers, num_queries, _ = batch[0].layer_boxes.shape
    d_model = batch[0].layer_hidden_states.shape[-1]

    logits = torch.full((bsz, num_layers, num_queries, max_t), -1e4, dtype=torch.float32)
    masks = torch.zeros((bsz, max_t), dtype=torch.bool)
    boxes = torch.empty((bsz, num_layers, num_queries, 4), dtype=torch.float32)
    hidden = torch.empty((bsz, num_layers, num_queries, d_model), dtype=torch.float32)
    init_ref = torch.empty((bsz, num_queries, 4), dtype=torch.float32)
    gt_list: list[torch.Tensor] = []

    for i, item in enumerate(batch):
        t_len = item.layer_logits.shape[-1]
        logits[i, :, :, :t_len] = item.layer_logits.float()
        masks[i, :t_len] = item.text_token_mask
        boxes[i] = item.layer_boxes.float()
        hidden[i] = item.layer_hidden_states.float()
        init_ref[i] = item.init_reference_points.float()
        gt_list.append(item.gt_boxes.to(device))

    traj = DecoderTrajectory(
        layer_logits=logits.to(device),
        layer_boxes=boxes.to(device),
        layer_hidden_states=hidden.to(device),
        init_reference_points=init_ref.to(device),
        text_token_mask=masks.to(device),
    )
    return traj, gt_list


@torch.no_grad()
def evaluate_amc_on_val_cache(
    amc_decoder: AMCDecoder,
    val_cache: list[CachedSampleTrajectory],
    criterion: AMCDecoderLoss,
    batch_size: int,
    device: str,
    score_threshold: float = 0.20,
    iou_threshold: float = 0.50,
) -> dict[str, float]:
    """Compute validation loss, TP/FP observability calibration AUROC, and stratified exit layers."""
    amc_decoder.eval()
    val_loss = 0.0
    val_obs_loss = 0.0
    val_steps = 0

    tp_obs: list[float] = []
    fp_obs: list[float] = []
    all_labels: list[int] = []
    all_obs_scores: list[float] = []
    all_raw_scores: list[float] = []
    all_joint_scores: list[float] = []

    exit_large_tp: list[float] = []
    exit_small_tp: list[float] = []
    exit_fp: list[float] = []
    exit_all: list[float] = []

    for start in range(0, len(val_cache), batch_size):
        batch = val_cache[start : start + batch_size]
        traj, gt_list = collate_cached_batch(batch, device=device)
        amc_out = amc_decoder(traj)
        losses = criterion(amc_out, traj, gt_list)

        val_loss += float(losses["total_loss"].item())
        val_obs_loss += float(losses["loss_obs"].item())
        exit_all.append(float(amc_out.expected_exit_layer.mean().item()))
        val_steps += 1

        bsz = amc_out.final_boxes.shape[0]
        for b in range(bsz):
            probs = amc_out.final_logits[b].sigmoid()
            probs = probs * traj.text_token_mask[b][None, :].to(probs.dtype)
            scores = probs.max(dim=-1).values
            keep = torch.where(scores >= score_threshold)[0]
            if keep.numel() == 0:
                continue

            boxes_b = amc_out.final_boxes[b, keep]
            obs_b = amc_out.observability[b, keep]
            exit_b = amc_out.expected_exit_layer[b, keep]
            raw_b = scores[keep]

            pred_xyxy = box_cxcywh_to_xyxy(boxes_b)
            gt_xyxy = box_cxcywh_to_xyxy(gt_list[b])
            if gt_xyxy.numel() > 0:
                ious = pairwise_iou_xyxy(pred_xyxy, gt_xyxy)
                max_iou, _ = ious.max(dim=-1)
            else:
                max_iou = torch.zeros((keep.numel(),), device=device)

            areas = boxes_b[:, 2] * boxes_b[:, 3]
            for k in range(keep.numel()):
                is_tp = 1 if float(max_iou[k].item()) >= iou_threshold else 0
                v_val = float(obs_b[k].item())
                s_val = float(raw_b[k].item())
                e_val = float(exit_b[k].item())
                a_val = float(areas[k].item())

                all_labels.append(is_tp)
                all_obs_scores.append(v_val)
                all_raw_scores.append(s_val)
                all_joint_scores.append(s_val * v_val)

                if is_tp == 1:
                    tp_obs.append(v_val)
                    if a_val >= 0.02:
                        exit_large_tp.append(e_val)
                    elif a_val < 0.01:
                        exit_small_tp.append(e_val)
                else:
                    fp_obs.append(v_val)
                    exit_fp.append(e_val)

    labels_np = np.array(all_labels, dtype=np.int32)
    return {
        "val_total_loss": val_loss / max(val_steps, 1),
        "val_obs_loss": val_obs_loss / max(val_steps, 1),
        "val_mean_exit_layer": float(np.mean(exit_all)) if exit_all else 0.0,
        "tp_count": len(tp_obs),
        "fp_count": len(fp_obs),
        "tp_mean_observability": float(np.mean(tp_obs)) if tp_obs else 0.0,
        "fp_mean_observability": float(np.mean(fp_obs)) if fp_obs else 0.0,
        "auroc_raw_confidence": compute_binary_auroc(labels_np, np.array(all_raw_scores)),
        "auroc_observability_V": compute_binary_auroc(labels_np, np.array(all_obs_scores)),
        "auroc_joint_score_O_times_V": compute_binary_auroc(labels_np, np.array(all_joint_scores)),
        "exit_layer_clear_large_tp": float(np.mean(exit_large_tp)) if exit_large_tp else 0.0,
        "exit_layer_distant_small_tp": float(np.mean(exit_small_tp)) if exit_small_tp else 0.0,
        "exit_layer_false_positive": float(np.mean(exit_fp)) if exit_fp else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1: Train AMC-Decoder on frozen LLMDet-Tiny.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(int(cfg["training"].get("seed", 42)))

    dataset_root = args.dataset_root or cfg["data"]["construction_ppe_root"]
    epochs = args.epochs or int(cfg["training"]["epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    lr = args.lr or float(cfg["training"]["lr"])
    use_fp16 = bool(cfg["training"].get("fp16", True)) and args.device.startswith("cuda")
    save_dir = Path(args.save_dir or cfg["training"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YoloDetectionDataset(dataset_root, split="train", max_samples=args.max_train_samples)
    val_ds = YoloDetectionDataset(dataset_root, split="val", max_samples=args.max_val_samples)

    extract_loader_train = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        collate_fn=collate_detection_samples,
    )
    extract_loader_val = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        collate_fn=collate_detection_samples,
    )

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

    trainable_params = sum(p.numel() for p in amc_decoder.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in extractor.parameters())
    print(
        f"[Phase 1] Frozen backbone params: {frozen_params:,} | "
        f"Trainable AMC-Decoder params: {trainable_params:,} ({100.0 * trainable_params / max(frozen_params, 1):.3f}%)",
        flush=True,
    )

    print("[Phase 1] Caching 1-pass frozen 6-layer trajectories (avoids redundant 12x backbone compute)...", flush=True)
    train_cache = extract_cached_trajectories(
        extractor, extract_loader_train, device=args.device, use_fp16=use_fp16, desc="Caching train split"
    )
    val_cache = extract_cached_trajectories(
        extractor, extract_loader_val, device=args.device, use_fp16=use_fp16, desc="Caching val split"
    )

    # Free GPU memory occupied by the frozen backbone during lightweight AMC training
    del extractor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    criterion = AMCDecoderLoss(
        ponder_lambda_prior=float(amc_cfg["ponder_lambda_prior"]),
        ponder_beta=float(amc_cfg["ponder_beta"]),
        iou_match_threshold=float(cfg["training"]["iou_match_threshold"]),
    )
    optimizer = torch.optim.AdamW(
        amc_decoder.parameters(),
        lr=lr,
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    # Record Epoch 0 (untrained gate baseline) metrics first
    init_eval = evaluate_amc_on_val_cache(amc_decoder, val_cache, criterion, batch_size=16, device=args.device)
    print(
        f"[Epoch 0 Baseline] val_loss={init_eval['val_total_loss']:.4f} | "
        f"TP_V={init_eval['tp_mean_observability']:.3f} vs FP_V={init_eval['fp_mean_observability']:.3f} | "
        f"AUROC(raw)={init_eval['auroc_raw_confidence']:.4f} -> AUROC(O*V)={init_eval['auroc_joint_score_O_times_V']:.4f}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_eval: dict[str, float] = init_eval
    history: list[dict[str, float]] = []
    train_batch_size = max(batch_size, 8)  # Cached trajectories are tiny on GPU

    for epoch in range(1, epochs + 1):
        amc_decoder.train()
        indices = list(range(len(train_cache)))
        random.shuffle(indices)

        train_metrics = {"total_loss": 0.0, "loss_ponder": 0.0, "loss_refine": 0.0, "loss_obs": 0.0, "loss_kl": 0.0}
        steps = 0

        for start in range(0, len(indices), train_batch_size):
            batch_items = [train_cache[idx] for idx in indices[start : start + train_batch_size]]
            traj, gt_boxes_list = collate_cached_batch(batch_items, device=args.device)

            optimizer.zero_grad(set_to_none=True)
            amc_out = amc_decoder(traj)
            losses = criterion(amc_out, traj, gt_boxes_list)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(amc_decoder.parameters(), max_norm=1.0)
            optimizer.step()

            for k in train_metrics:
                train_metrics[k] += float(losses[k].detach().item())
            steps += 1

        scheduler.step()
        for k in train_metrics:
            train_metrics[k] /= max(steps, 1)

        val_eval = evaluate_amc_on_val_cache(amc_decoder, val_cache, criterion, batch_size=16, device=args.device)
        row = {
            "epoch": epoch,
            "train_total_loss": train_metrics["total_loss"],
            "train_obs_loss": train_metrics["loss_obs"],
            **val_eval,
        }
        history.append(row)

        # Flush train_history.json every single epoch so disconnects never lose history
        with open(save_dir / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] train_loss={train_metrics['total_loss']:.4f} | "
            f"val_loss={val_eval['val_total_loss']:.4f} | val_obs={val_eval['val_obs_loss']:.4f} | "
            f"TP_V={val_eval['tp_mean_observability']:.3f} vs FP_V={val_eval['fp_mean_observability']:.3f} | "
            f"AUROC(V)={val_eval['auroc_observability_V']:.4f} | AUROC(O*V)={val_eval['auroc_joint_score_O_times_V']:.4f}",
            flush=True,
        )

        if val_eval["val_total_loss"] < best_val_loss:
            best_val_loss = val_eval["val_total_loss"]
            best_eval = val_eval
            ckpt_path = save_dir / "best_amc_decoder.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_metrics": best_eval,
                    "amc_decoder_state_dict": amc_decoder.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )

    elapsed = time.perf_counter() - t_start
    final_summary = {
        "trainable_params": trainable_params,
        "frozen_backbone_params": frozen_params,
        "total_runtime_sec": round(elapsed, 2),
        "epoch0_baseline": init_eval,
        "best_val_metrics": best_eval,
    }
    with open(save_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n[Phase 1 Complete in {elapsed:.1f}s] Summary saved to {save_dir / 'eval_summary.json'}:", flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
