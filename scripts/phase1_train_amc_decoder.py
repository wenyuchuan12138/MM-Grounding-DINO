"""Phase 1: Train Route 3 Absorbing Markov Chain Decoder (AMC-Decoder) on Frozen LLMDet-Tiny.

Freezes Swin-T + BERT + Feature Enhancer + 6-layer Decoder, training ONLY the lightweight
MarkovAbsorptionGate and zero-initialized TransientQueryRefiner (< 0.5M trainable params)
with PonderNet + Observability Calibration loss. Designed to run cleanly on Colab T4 (16GB).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_decoder.losses import AMCDecoderLoss
from src.utils.datasets import YoloDetectionDataset, collate_detection_samples, load_yaml_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(int(cfg["training"].get("seed", 42)))

    dataset_root = args.dataset_root or cfg["data"]["construction_ppe_root"]
    epochs = args.epochs or int(cfg["training"]["epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    lr = args.lr or float(cfg["training"]["lr"])
    grad_accum = int(cfg["training"].get("grad_accum_steps", 1))
    use_fp16 = bool(cfg["training"].get("fp16", True)) and args.device.startswith("cuda")
    save_dir = Path(args.save_dir or cfg["training"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YoloDetectionDataset(dataset_root, split="train", max_samples=args.max_train_samples)
    val_ds = YoloDetectionDataset(dataset_root, split="val", max_samples=args.max_val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        collate_fn=collate_detection_samples,
    )
    val_loader = DataLoader(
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
    print(f"[Phase 1] Frozen backbone params: {frozen_params:,} | Trainable AMC-Decoder params: {trainable_params:,}")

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
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        amc_decoder.train()
        optimizer.zero_grad(set_to_none=True)
        train_metrics = {"total_loss": 0.0, "loss_ponder": 0.0, "loss_refine": 0.0, "loss_obs": 0.0, "loss_kl": 0.0}
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]")
        for step_idx, samples in enumerate(pbar, start=1):
            images = [s.image for s in samples]
            labels_batch = [s.class_names for s in samples]
            gt_boxes_list = [s.boxes_cxcywh for s in samples]

            inputs = extractor.prepare_inputs(images, labels_batch, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                trajectory = extractor(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    token_type_ids=inputs.get("token_type_ids"),
                    attention_mask=inputs.get("attention_mask"),
                    pixel_mask=inputs.get("pixel_mask"),
                )
                amc_out = amc_decoder(trajectory)
                losses = criterion(amc_out, trajectory, gt_boxes_list)
                loss = losses["total_loss"] / grad_accum

            scaler.scale(loss).backward()
            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(amc_decoder.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            for k in train_metrics:
                train_metrics[k] += float(losses[k].detach().item())
            steps += 1
            pbar.set_postfix(loss=f"{losses['total_loss'].item():.4f}", obs=f"{losses['loss_obs'].item():.4f}")

        scheduler.step()
        for k in train_metrics:
            train_metrics[k] /= max(steps, 1)

        # Validation
        amc_decoder.eval()
        val_loss = 0.0
        val_obs_loss = 0.0
        val_exit_layers: list[float] = []
        val_steps = 0
        with torch.no_grad():
            for samples in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]"):
                images = [s.image for s in samples]
                labels_batch = [s.class_names for s in samples]
                gt_boxes_list = [s.boxes_cxcywh for s in samples]
                inputs = extractor.prepare_inputs(images, labels_batch, device=args.device)
                trajectory = extractor(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    token_type_ids=inputs.get("token_type_ids"),
                    attention_mask=inputs.get("attention_mask"),
                    pixel_mask=inputs.get("pixel_mask"),
                )
                amc_out = amc_decoder(trajectory)
                losses = criterion(amc_out, trajectory, gt_boxes_list)
                val_loss += float(losses["total_loss"].item())
                val_obs_loss += float(losses["loss_obs"].item())
                val_exit_layers.append(float(amc_out.expected_exit_layer.mean().item()))
                val_steps += 1

        val_loss /= max(val_steps, 1)
        val_obs_loss /= max(val_steps, 1)
        mean_exit = float(np.mean(val_exit_layers)) if val_exit_layers else 0.0

        row = {
            "epoch": epoch,
            "train_total_loss": train_metrics["total_loss"],
            "train_obs_loss": train_metrics["loss_obs"],
            "val_total_loss": val_loss,
            "val_obs_loss": val_obs_loss,
            "val_mean_exit_layer": mean_exit,
        }
        history.append(row)
        print(
            f"[Epoch {epoch}] train_loss={train_metrics['total_loss']:.4f} | "
            f"val_loss={val_loss:.4f} | val_obs={val_obs_loss:.4f} | mean_exit_layer={mean_exit:.2f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = save_dir / "best_amc_decoder.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "amc_decoder_state_dict": amc_decoder.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"[Phase 1] Saved new best checkpoint to {ckpt_path}")

    with open(save_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
