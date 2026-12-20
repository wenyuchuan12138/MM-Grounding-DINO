"""Train-Once Generalist Open-Vocabulary Calibration & Multi-Domain Zero-Shot Benchmark.

Implements the true Generalist Open-Vocabulary validation protocol:
1. **Train ONCE on General Everyday Objects (COCO 80 Classes)**:
   Trains ONLY the ~14K category-agnostic trajectory parameters of ``UniversalAMCDecoder``
   (scale-unbiased NWD halting, ``Q_i`` objectness gate, ``W_i`` evidence weight, and
   vocabulary-agnostic contrastive momentum) on a strictly disjoint subset of COCO 2017.
   Zero domain-specific labels (no hard-hat or underwater training!).

2. **Evaluate 100% ZERO-SHOT Across Diverse Unseen Vocabularies & Domains**:
   Using the exact same frozen COCO-trained ``universal_amc.pt`` weights without tuning:
   - Domain A (Everyday 80 Classes): Unseen COCO val2017 split (cf. Paper Table 3)
   - Domain B (Underwater Marine Biology, 7 Classes): ODinW35 ``Aquarium`` (cf. Paper Table 14)
   - Domain C (Industrial Multi-Gear & Negation, 12 Classes): ``construction-ppe`` val
   - Domain D (Workplace Safety Compliance, 3 Classes): ODinW35 ``HardHatWorkers`` (cf. Paper Table 14)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
import urllib.request
import zipfile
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
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_ablation_map import DetEntry, GTEntry, compute_coco_ap_for_class
from scripts.eval_odinw_hardhatworkers import BACKBONE_REGISTRY, HARDHAT_CLASSES, ensure_hardhatworkers_dataset
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.markov_decoder.universal_amc import UniversalAMCDecoder, UniversalAMCLoss
from src.utils.datasets import (
    CocoDetectionDataset,
    YoloDetectionDataset,
    collate_detection_samples,
    load_yaml_config,
    resolve_odinw_split_annotation,
)
from src.utils.geometry import box_cxcywh_to_xyxy


COCO_VAL_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
PPE_ZIP_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
AQUARIUM_ZIP_URL = "https://huggingface.co/GLIPModel/GLIP/resolve/main/odinw_35/Aquarium.zip"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stream_download(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Download] Fetching {label} from {url} ...", flush=True)
    with urllib.request.urlopen(url, timeout=180) as resp, open(dest, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", 0))
        got = 0
        next_log = 100 * 1024 * 1024
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            got += len(chunk)
            if got >= next_log:
                tot_mb = total / (1024 * 1024) if total else 0.0
                print(f"  {label}: {got / (1024 * 1024):.0f} / {tot_mb:.0f} MB", flush=True)
                next_log += 100 * 1024 * 1024


def ensure_coco_val2017(data_root: Path) -> tuple[Path, Path]:
    """Download COCO val2017 images & instances_val2017.json if not already cached."""
    coco_dir = data_root / "coco2017"
    img_dir = coco_dir / "val2017"
    ann_file = coco_dir / "annotations" / "instances_val2017.json"

    if not img_dir.is_dir() or not any(img_dir.glob("*.jpg")):
        zpath = coco_dir / "val2017.zip"
        _stream_download(COCO_VAL_ZIP_URL, zpath, "COCO val2017.zip")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(coco_dir)
        zpath.unlink(missing_ok=True)

    if not ann_file.is_file():
        apath = coco_dir / "annotations_trainval2017.zip"
        _stream_download(COCO_ANN_ZIP_URL, apath, "COCO annotations_trainval2017.zip")
        with zipfile.ZipFile(apath, "r") as zf:
            zf.extractall(coco_dir)
        apath.unlink(missing_ok=True)

    return ann_file, img_dir


def ensure_odinw_aquarium(data_root: Path) -> Path:
    """Download ODinW35 Aquarium underwater dataset (7 marine classes) from GLIPModel/GLIP."""
    aq_dir = data_root / "odinw_aquarium"
    aq_dir.mkdir(parents=True, exist_ok=True)
    try:
        return resolve_odinw_split_annotation(aq_dir, "valid")
    except FileNotFoundError:
        pass

    zip_path: Path | None = None
    cleanup = False
    try:
        from huggingface_hub import hf_hub_download

        zip_path = Path(hf_hub_download(repo_id="GLIPModel/GLIP", filename="odinw_35/Aquarium.zip", repo_type="model"))
    except Exception:
        zip_path = aq_dir / "Aquarium.zip"
        cleanup = True
        _stream_download(AQUARIUM_ZIP_URL, zip_path, "ODinW35 Aquarium.zip")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(aq_dir)
    if cleanup and zip_path.exists():
        zip_path.unlink(missing_ok=True)

    return resolve_odinw_split_annotation(aq_dir, "valid")


def ensure_construction_ppe(data_root: Path) -> Path:
    """Download Ultralytics 12-class construction-ppe dataset if not already present."""
    candidates = [
        Path("/content/data/construction-ppe"),
        data_root / "construction-ppe",
        Path("D:/openvision/data/construction_ppe/raw/construction-ppe"),
    ]
    for c in candidates:
        if (c / "images" / "val").is_dir():
            return c

    ppe_base = data_root
    zpath = ppe_base / "construction-ppe.zip"
    _stream_download(PPE_ZIP_URL, zpath, "construction-ppe.zip")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(ppe_base)
    zpath.unlink(missing_ok=True)
    if (ppe_base / "construction-ppe" / "images" / "val").is_dir():
        return ppe_base / "construction-ppe"
    return ppe_base


@dataclass
class CompactUniversalCacheItem:
    """Memory-efficient FP16 cached 6-layer trajectory (omits 256-D hidden states -> ~2.1 MB/image even for 80 classes)."""

    layer_logits: torch.Tensor           # (L, Q, T_valid) float16
    layer_boxes: torch.Tensor            # (L, Q, 4) float16
    init_reference_points: torch.Tensor  # (Q, 4) float16
    text_token_mask: torch.Tensor        # (T_valid,) bool
    eval_token_mask: torch.Tensor        # (T_valid,) bool
    gt_boxes: torch.Tensor               # (M, 4) float32
    gt_token_masks: torch.Tensor         # (M, T_valid) float32


@torch.no_grad()
def cache_universal_trajectories(
    extractor: LLMDetBackboneExtractor,
    dataset: Dataset,
    class_names: list[str],
    batch_size: int,
    device: str,
    desc: str,
) -> list[CompactUniversalCacheItem]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_detection_samples)
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    cache: list[CompactUniversalCacheItem] = []

    for samples in tqdm(loader, desc=desc):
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

        spans = extractor.match_label_token_spans(inputs["input_ids"], tokenizer, class_names)
        bsz = traj.layer_boxes.shape[0]
        for b in range(bsz):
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

            cache.append(
                CompactUniversalCacheItem(
                    layer_logits=traj.layer_logits[b, :, :, :t_valid].detach().to("cpu", dtype=torch.float16),
                    layer_boxes=traj.layer_boxes[b].detach().to("cpu", dtype=torch.float16),
                    init_reference_points=traj.init_reference_points[b].detach().to("cpu", dtype=torch.float16),
                    text_token_mask=mask_b[:t_valid].detach().to("cpu"),
                    eval_token_mask=eval_tok,
                    gt_boxes=samples[b].boxes_cxcywh.detach().to("cpu", dtype=torch.float32),
                    gt_token_masks=gt_tok,
                )
            )
    return cache


def collate_compact_universal(
    batch: list[CompactUniversalCacheItem],
    device: str,
) -> tuple[DecoderTrajectory, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    max_t = max(int(it.layer_logits.shape[-1]) for it in batch)
    bsz = len(batch)
    num_layers, num_queries, _ = batch[0].layer_boxes.shape

    logits = torch.full((bsz, num_layers, num_queries, max_t), -20.0, dtype=torch.float32)
    masks = torch.zeros((bsz, max_t), dtype=torch.bool)
    boxes = torch.empty((bsz, num_layers, num_queries, 4), dtype=torch.float32)
    init_ref = torch.empty((bsz, num_queries, 4), dtype=torch.float32)

    gt_b_list: list[torch.Tensor] = []
    gt_t_list: list[torch.Tensor] = []
    ev_t_list: list[torch.Tensor] = []

    for i, it in enumerate(batch):
        tl = it.layer_logits.shape[-1]
        logits[i, :, :, :tl] = it.layer_logits.float()
        masks[i, :tl] = it.text_token_mask
        boxes[i] = it.layer_boxes.float()
        init_ref[i] = it.init_reference_points.float()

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
        layer_hidden_states=None,
        init_reference_points=init_ref.to(device),
        text_token_mask=masks.to(device),
    )
    return traj, gt_b_list, gt_t_list, ev_t_list


def train_universal_amc_on_coco(
    universal_amc: UniversalAMCDecoder,
    train_cache: list[CompactUniversalCacheItem],
    monitor_cache: list[CompactUniversalCacheItem],
    epochs: int,
    lr: float,
    device: str,
    save_path: Path,
) -> float:
    """Train ~14K category-agnostic trajectory parameters on general COCO everyday objects."""
    criterion = UniversalAMCLoss(sigma_grid=universal_amc.sigma_grid, occlusion_prob=0.50)
    optimizer = torch.optim.AdamW(universal_amc.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_mon = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in universal_amc.state_dict().items()}
    batch_size = 12
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        universal_amc.train()
        idxs = list(range(len(train_cache)))
        random.shuffle(idxs)
        tr_loss = 0.0
        steps = 0

        for s in range(0, len(idxs), batch_size):
            batch = [train_cache[i] for i in idxs[s : s + batch_size]]
            traj, gt_b, gt_t, ev_t = collate_compact_universal(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            out = universal_amc(traj)
            losses = criterion(universal_amc, out, traj, gt_b, gt_token_masks_list=gt_t, eval_token_mask_list=ev_t)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(universal_amc.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += float(losses["total_loss"].detach().item())
            steps += 1

        scheduler.step()

        universal_amc.eval()
        mon_loss = 0.0
        m_steps = 0
        with torch.no_grad():
            for s in range(0, len(monitor_cache), 16):
                batch = [monitor_cache[s : s + 16][k] for k in range(len(monitor_cache[s : s + 16]))]
                traj, gt_b, gt_t, ev_t = collate_compact_universal(batch, device=device)
                out = universal_amc(traj)
                losses = criterion(universal_amc, out, traj, gt_b, gt_token_masks_list=gt_t, eval_token_mask_list=ev_t)
                mon_loss += float(losses["total_loss"].item())
                m_steps += 1

        avg_tr = tr_loss / max(steps, 1)
        avg_mon = mon_loss / max(m_steps, 1)
        if avg_mon < best_mon:
            best_mon = avg_mon
            best_state = {k: v.detach().cpu().clone() for k, v in universal_amc.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [COCO Universal AMC Epoch {ep:02d}/{epochs:02d}] train_loss={avg_tr:.4f} | "
                f"monitor_loss={avg_mon:.4f} | beta_Q={float(universal_amc.beta_Q.item()):.3f} | "
                f"lambda_mom={float(universal_amc.lambda_momentum.item()):.3f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    universal_amc.load_state_dict(best_state)
    universal_amc.eval()
    torch.save({"universal_amc_state_dict": best_state, "best_monitor_loss": best_mon}, save_path)
    return elapsed


def _collect_dets(
    boxes_xyxy: torch.Tensor,
    scores_qc: torch.Tensor,
    image_idx: int,
    dest: dict[int, list[DetEntry]],
    min_score: float = 0.005,
    nms_iou: float = 0.65,
    max_per_image: int = 100,
) -> None:
    num_classes = scores_qc.shape[1]
    cands: list[tuple[int, float, np.ndarray]] = []
    for c in range(num_classes):
        sc = scores_qc[:, c]
        keep = torch.where(sc >= min_score)[0]
        if keep.numel() == 0:
            continue
        bc = boxes_xyxy[keep]
        scc = sc[keep]
        if bc.shape[0] > 1:
            nk = nms(bc, scc, nms_iou)
            bc = bc[nk]
            scc = scc[nk]
        b_np = bc.cpu().numpy()
        s_np = scc.cpu().numpy()
        for k in range(len(s_np)):
            cands.append((c, float(s_np[k]), b_np[k]))

    cands.sort(key=lambda x: x[1], reverse=True)
    for c, sv, b_np in cands[:max_per_image]:
        dest.setdefault(c, []).append(DetEntry(image_idx=image_idx, score=sv, box_xyxy=b_np))


def _compute_ap_suite(
    dets: dict[int, list[DetEntry]],
    gts: dict[int, dict[int, list[GTEntry]]],
    num_classes: int,
) -> dict[str, float]:
    iou_thrs = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    ap50s: list[float] = []
    ap50_95s: list[float] = []
    ap_smalls: list[float] = []

    for c in range(num_classes):
        cd = dets.get(c, [])
        cg = gts.get(c, {})
        a50 = compute_coco_ap_for_class(cd, cg, iou_thr=0.50, area_range=(0.0, 10.0))
        if a50 is not None:
            ap50s.append(a50)
            ap50_95s.append(
                float(np.mean([compute_coco_ap_for_class(cd, cg, iou_thr=t, area_range=(0.0, 10.0)) or 0.0 for t in iou_thrs]))
            )
        a_s = compute_coco_ap_for_class(cd, cg, iou_thr=0.50, area_range=(0.0, 0.01))
        if a_s is not None:
            ap_smalls.append(a_s)

    return {
        "mAP50_95": round(100.0 * float(np.mean(ap50_95s)) if ap50_95s else 0.0, 2),
        "mAP50": round(100.0 * float(np.mean(ap50s)) if ap50s else 0.0, 2),
        "AP_Small_50": round(100.0 * float(np.mean(ap_smalls)) if ap_smalls else 0.0, 2),
    }


@torch.no_grad()
def evaluate_zero_shot_domain(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    universal_amc: UniversalAMCDecoder,
    batch_size: int,
    device: str,
) -> dict[str, dict[str, float]]:
    """Evaluate Frozen Baseline vs. Zero-Shot Universal AMC-Decoder on an entire benchmark in 1 backbone pass."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_detection_samples)
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_base: dict[int, list[DetEntry]] = {}
    dets_univ: dict[int, list[DetEntry]] = {}
    img_idx = 0

    for samples in tqdm(loader, desc=f"[Zero-Shot Eval] {domain_name} ({len(dataset)} imgs, {len(class_names)} classes)"):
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
        u_out = universal_amc(traj)

        for b, sample in enumerate(samples):
            cur_idx = img_idx
            img_idx += 1

            gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
            gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
            for k, cid in enumerate(sample.class_ids.tolist()):
                gts.setdefault(cid, {}).setdefault(cur_idx, []).append(
                    GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k]))
                )

            ids_b = inputs["input_ids"][b : b + 1]

            # 1. Frozen Baseline (Layer 6)
            raw_boxes = box_cxcywh_to_xyxy(traj.layer_boxes[b, -1].float()).clamp(0.0, 1.0)
            raw_probs = extractor.aggregate_phrase_scores(
                traj.layer_logits[b, -1].float(), ids_b, tokenizer=tokenizer, text_labels=class_names
            )
            _collect_dets(raw_boxes, raw_probs, cur_idx, dets_base)

            # 2. Universal Markov-Grounding-DINO (Zero-Shot COCO-trained Q_i + NWD Halting + Contrastive Momentum)
            u_boxes = box_cxcywh_to_xyxy(u_out.final_boxes[b].float()).clamp(0.0, 1.0)
            u_probs = extractor.aggregate_phrase_scores(
                u_out.final_logits[b].float(), ids_b, tokenizer=tokenizer, text_labels=class_names
            )
            u_cal_scores = universal_amc.calibrate_image_scores(u_probs, u_out.objectness_Q[b])
            _collect_dets(u_boxes, u_cal_scores, cur_idx, dets_univ)

    return {
        "frozen_baseline": _compute_ap_suite(dets_base, gts, len(class_names)),
        "universal_markov_ours": _compute_ap_suite(dets_univ, gts, len(class_names)),
    }


def save_multidomain_chart(summary: dict[str, Any], out_png: Path) -> None:
    domains = list(summary["benchmarks"].keys())
    base_ap = [summary["benchmarks"][d]["frozen_baseline"]["mAP50_95"] for d in domains]
    ours_ap = [summary["benchmarks"][d]["universal_markov_ours"]["mAP50_95"] for d in domains]
    base_50 = [summary["benchmarks"][d]["frozen_baseline"]["mAP50"] for d in domains]
    ours_50 = [summary["benchmarks"][d]["universal_markov_ours"]["mAP50"] for d in domains]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    x = np.arange(len(domains))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, base_ap, width=w, color="#4c78a8", label="Frozen Paper Baseline")
    b2 = axes[0].bar(x + w / 2, ours_ap, width=w, color="#e45756", label="Universal Markov-Grounding-DINO (Ours, Zero-Shot)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(domains, rotation=12, ha="right", fontsize=9)
    axes[0].set_ylabel("COCO mAP@50:95 (%)")
    axes[0].set_title("Cross-Domain Zero-Shot Generalization (mAP@50:95)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    b3 = axes[1].bar(x - w / 2, base_50, width=w, color="#72b7b2", label="Frozen Paper Baseline")
    b4 = axes[1].bar(x + w / 2, ours_50, width=w, color="#f58518", label="Universal Markov-Grounding-DINO (Ours, Zero-Shot)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(domains, rotation=12, ha="right", fontsize=9)
    axes[1].set_ylabel("COCO mAP@50 (%)")
    axes[1].set_title("Cross-Domain Zero-Shot Generalization (mAP@50)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Train-Once on COCO Everyday Objects -> Zero-Shot Transfer Across Arbitrary Vocabularies & Domains")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train-once COCO Universal AMC-Decoder & Multi-Domain Zero-Shot Evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-root", type=str, default="/content/data")
    parser.add_argument("--backbone", type=str, default="mm_gdino_c3", choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--coco-train-samples", type=int, default=600)
    parser.add_argument("--coco-monitor-samples", type=int, default=150)
    parser.add_argument("--coco-eval-samples", type=int, default=500)
    parser.add_argument("--hardhat-eval-samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--output-dir", type=str, default="outputs/universal_ovd")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t_all = time.perf_counter()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(2026)

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Frozen Backbone
    spec = BACKBONE_REGISTRY[args.backbone]
    print(f"[Universal OVD] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"],
        fallback_checkpoint=spec["fallback"],
        freeze=True,
        device=args.device,
    )
    frozen_params = sum(p.numel() for p in extractor.parameters())

    universal_amc = UniversalAMCDecoder(hidden_dim=48, sigma_grid=0.012).to(args.device)
    trainable_params = sum(p.numel() for p in universal_amc.parameters() if p.requires_grad)
    print(
        f"[Universal OVD] Frozen params: {frozen_params:,} | "
        f"Category-agnostic UniversalAMC params: {trainable_params:,} ({100.0*trainable_params/max(frozen_params,1):.4f}%)",
        flush=True,
    )

    # 2. Prepare Strictly Disjoint COCO 80-Class Splits (Train / Monitor / Unseen Eval)
    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    total_coco_needed = args.coco_train_samples + args.coco_monitor_samples + args.coco_eval_samples
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=total_coco_needed, shuffle_seed=2026)

    from torch.utils.data import Subset

    n_tr = args.coco_train_samples
    n_mon = args.coco_monitor_samples
    n_ev = min(args.coco_eval_samples, max(0, len(full_coco) - n_tr - n_mon))
    coco_tr_sub = Subset(full_coco, list(range(0, n_tr)))
    coco_mon_sub = Subset(full_coco, list(range(n_tr, n_tr + n_mon)))
    coco_eval_sub = Subset(full_coco, list(range(n_tr + n_mon, n_tr + n_mon + n_ev)))

    print(
        f"[COCO 80-Class Disjoint Split] Train={len(coco_tr_sub)} | Monitor={len(coco_mon_sub)} | "
        f"Strictly Unseen Eval={len(coco_eval_sub)} | Classes={len(full_coco.class_names)}",
        flush=True,
    )

    # 3. Cache COCO Trajectories & Train UniversalAMCDecoder ONCE (~6s training!)
    tr_cache = cache_universal_trajectories(
        extractor, coco_tr_sub, full_coco.class_names, args.batch_size, args.device, "Caching COCO 80-cls Train"
    )
    mon_cache = cache_universal_trajectories(
        extractor, coco_mon_sub, full_coco.class_names, args.batch_size, args.device, "Caching COCO 80-cls Monitor"
    )
    ckpt_path = out_dir / f"universal_amc_{args.backbone}.pt"
    train_sec = train_universal_amc_on_coco(
        universal_amc=universal_amc,
        train_cache=tr_cache,
        monitor_cache=mon_cache,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        save_path=ckpt_path,
    )
    print(f"[Universal OVD] COCO training complete in {train_sec:.1f}s -> saved universal weights to {ckpt_path}", flush=True)

    del tr_cache, mon_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Evaluate 100% ZERO-SHOT Across Multiple Completely Different Vocabularies & Domains
    benchmarks: dict[str, Any] = {}

    # Domain A: COCO 80 Everyday Categories (Unseen Disjoint Split)
    benchmarks["COCO-80 (Everyday)"] = evaluate_zero_shot_domain(
        "COCO-80 Unseen", coco_eval_sub, full_coco.class_names, extractor, universal_amc, args.batch_size, args.device
    )

    # Domain B: ODinW35 Aquarium (7 Marine Biology Categories — Underwater Scene)
    aq_ann = ensure_odinw_aquarium(data_root)
    aq_ds = CocoDetectionDataset(aq_ann)
    benchmarks["ODinW-Aquarium (7 Marine)"] = evaluate_zero_shot_domain(
        "ODinW35 Aquarium", aq_ds, aq_ds.class_names, extractor, universal_amc, args.batch_size, args.device
    )

    # Domain C: construction-ppe (12 Industrial Gear & Missing-Gear Categories)
    ppe_root = ensure_construction_ppe(data_root)
    ppe_ds = YoloDetectionDataset(ppe_root, split="val", max_samples=200)
    benchmarks["Construction-PPE (12 Gear)"] = evaluate_zero_shot_domain(
        "Construction-PPE", ppe_ds, ppe_ds.class_names, extractor, universal_amc, args.batch_size, args.device
    )

    # Domain D: ODinW35 HardHatWorkers (Zero-Shot without ANY HardHat training!)
    if args.hardhat_eval_samples > 0:
        _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
        hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_eval_samples, class_names_override=HARDHAT_CLASSES)
        benchmarks["ODinW-HardHat (Zero-Shot)"] = evaluate_zero_shot_domain(
            "ODinW35 HardHatWorkers (Zero-Shot)", hh_ds, HARDHAT_CLASSES, extractor, universal_amc, args.batch_size, args.device
        )

    summary = {
        "backbone": spec["checkpoint"],
        "backbone_label": spec["label"],
        "trainable_params": trainable_params,
        "frozen_backbone_params": frozen_params,
        "training_domain": "COCO 2017 (80 everyday classes ONLY — zero target-domain fine-tuning)",
        "learned_scalars": {
            "beta_Q": round(float(universal_amc.beta_Q.item()), 4),
            "lambda_momentum": round(float(universal_amc.lambda_momentum.item()), 4),
            "lambda_sharpen": round(float(universal_amc.lambda_sharpen.item()), 4),
            "alpha_box_vel": round(float(universal_amc.alpha_box_vel.item()), 4),
        },
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "benchmarks": benchmarks,
    }

    out_json = out_dir / "universal_ovd_summary.json"
    out_png = out_dir / "universal_ovd_multidomain.png"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_multidomain_chart(summary, out_png)

    print("\n================ UNIVERSAL OPEN-VOCABULARY ZERO-SHOT BENCHMARK ================", flush=True)
    print(f"Trained ONCE on COCO-80 ({trainable_params:,} category-agnostic params = {100.0*trainable_params/max(frozen_params,1):.4f}%)", flush=True)
    print("-" * 88, flush=True)
    print(f"{'Benchmark Domain':<28} | {'Method':<22} | {'mAP@50:95':>9} | {'mAP@50':>8} | {'AP_S@50':>8}", flush=True)
    print("-" * 88, flush=True)
    for dname, res in benchmarks.items():
        b_m = res["frozen_baseline"]
        u_m = res["universal_markov_ours"]
        d_95 = u_m["mAP50_95"] - b_m["mAP50_95"]
        d_50 = u_m["mAP50"] - b_m["mAP50"]
        print(f"{dname:<28} | {'Frozen Baseline':<22} | {b_m['mAP50_95']:>9.2f} | {b_m['mAP50']:>8.2f} | {b_m['AP_Small_50']:>8.2f}", flush=True)
        print(
            f"{'':<28} | {'Universal Ours (ZS)':<22} | {u_m['mAP50_95']:>9.2f} ({d_95:+.2f}) | "
            f"{u_m['mAP50']:>8.2f} ({d_50:+.2f}) | {u_m['AP_Small_50']:>8.2f}",
            flush=True,
        )
        print("-" * 88, flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
