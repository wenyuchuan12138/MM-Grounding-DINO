"""Apple-to-Apples ODinW35 HardHatWorkers Benchmark vs. MM-Grounding-DINO Paper Table 14.

Downloads the official ODinW35 ``HardHatWorkers`` dataset from HuggingFace (``GLIPModel/GLIP``)
and evaluates on the exact MMDetection validation protocol:
    - Annotation: ``valid/annotations_without_background.json`` (1,766 images)
    - Classes: ``('head', 'helmet', 'person')``
    - Primary Metric: Standard 101-point COCO ``box AP`` (``mAP@50:95``), matching Table 14
      (page 12) of Zhao et al., *An Open and Comprehensive Pipeline for Unified Object Grounding
      and Detection* (arXiv:2401.02361v2).

Evaluates:
    1. Official Paper Table 14 reference baselines (G-DINO-T(c)=4.6, MM-G-T(b)=4.8,
       MM-G-T(c1/c2)=7.0, MM-G-T(c3)=10.8 box AP).
    2. Exact paper checkpoint ``MM-G-T(c3)`` (``openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det``):
       - Frozen Zero-Shot Baseline (0 trained params)
       - + Route 3 Markov Observability V_i Re-scoring
       - + Route 3 Full AMC-Decoder (100% frozen 172M backbone, ~0.14M trainable params = 0.08%)
    3. Modern ``LLMDet-Tiny`` (``iSEE-Laboratory/llmdet_tiny``, same MM-Grounding-DINO-Tiny architecture):
       - Frozen Zero-Shot Baseline (0 trained params)
       - + Cross-Dataset Zero-Shot AMC-Decoder (if construction-ppe checkpoint exists)
       - + Route 3 Full AMC-Decoder (100% frozen 172M backbone, ~0.14M trainable params = 0.08%)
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
from torch.utils.data import DataLoader, Subset
from torchvision.ops import nms
from tqdm import tqdm

from scripts.eval_ablation_map import DetEntry, GTEntry, compute_coco_ap_for_class
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_decoder.losses import AMCDecoderLoss
from src.utils.datasets import (
    CocoDetectionDataset,
    collate_detection_samples,
    load_yaml_config,
    resolve_odinw_split_annotation,
)
from src.utils.geometry import box_cxcywh_to_xyxy


HARDHAT_ZIP_URL = "https://huggingface.co/GLIPModel/GLIP/resolve/main/odinw_35/HardHatWorkers.zip"
HARDHAT_CLASSES = ["head", "helmet", "person"]

PAPER_TABLE14_BASELINES = {
    "[Paper Table 14] G-DINO-T(c) (Zero-Shot)": 4.60,
    "[Paper Table 14] MM-G-T(b) (Zero-Shot)": 4.80,
    "[Paper Table 14] MM-G-T(c1/c2) (Zero-Shot)": 7.00,
    "[Paper Table 14] MM-G-T(c3) (Zero-Shot)": 10.80,
}

BACKBONE_REGISTRY = {
    "mm_gdino_c3": {
        "label": "MM-G-T(c3)",
        "checkpoint": "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det",
        "fallback": "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
    },
    "llmdet_tiny": {
        "label": "LLMDet-Tiny",
        "checkpoint": "iSEE-Laboratory/llmdet_tiny",
        "fallback": "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_hardhatworkers_dataset(dataset_dir: str | Path) -> tuple[Path, Path]:
    """Download and extract ODinW35 HardHatWorkers if not already present."""
    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=True)

    try:
        train_ann = resolve_odinw_split_annotation(root, "train")
        val_ann = resolve_odinw_split_annotation(root, "valid")
        print(f"[Dataset] Found existing HardHatWorkers annotations:\n  train: {train_ann}\n  valid: {val_ann}", flush=True)
        return train_ann, val_ann
    except FileNotFoundError:
        pass

    zip_path: Path | None = None
    cleanup_zip = False

    print("[Dataset] Downloading official ODinW35 HardHatWorkers.zip from HuggingFace (GLIPModel/GLIP)...", flush=True)
    try:
        from huggingface_hub import hf_hub_download

        cached_zip = hf_hub_download(
            repo_id="GLIPModel/GLIP",
            filename="odinw_35/HardHatWorkers.zip",
            repo_type="model",
        )
        zip_path = Path(cached_zip)
    except Exception as exc:
        print(f"[Dataset] hf_hub_download unavailable ({exc}); falling back to streamed HTTP download...", flush=True)
        zip_path = root / "HardHatWorkers.zip"
        cleanup_zip = True
        with urllib.request.urlopen(HARDHAT_ZIP_URL, timeout=120) as resp, open(zip_path, "wb") as out_f:
            total_bytes = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            next_report = 50 * 1024 * 1024
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    mb = downloaded / (1024 * 1024)
                    tot_mb = total_bytes / (1024 * 1024) if total_bytes else 0.0
                    print(f"  Downloaded {mb:.1f} / {tot_mb:.1f} MB...", flush=True)
                    next_report += 50 * 1024 * 1024

    if zip_path is None or not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"Downloaded HardHatWorkers archive is invalid: {zip_path}")

    print(f"[Dataset] Extracting {zip_path} -> {root} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)

    if cleanup_zip and zip_path.exists():
        zip_path.unlink(missing_ok=True)

    train_ann = resolve_odinw_split_annotation(root, "train")
    val_ann = resolve_odinw_split_annotation(root, "valid")
    print(f"[Dataset] Extraction complete:\n  train: {train_ann}\n  valid: {val_ann}", flush=True)
    return train_ann, val_ann


@dataclass
class SemanticCachedTrajectory:
    """Compact CPU FP16 cached 6-layer trajectory with text embeddings and token targets."""

    layer_logits: torch.Tensor               # (L, Q, T_valid) float16
    layer_boxes: torch.Tensor                # (L, Q, 4) float16
    layer_hidden_states: torch.Tensor        # (L, Q, D) float16
    init_reference_points: torch.Tensor      # (Q, 4) float16
    encoder_text_hidden_state: torch.Tensor  # (T_valid, D) float16
    text_token_mask: torch.Tensor            # (T_valid,) bool
    eval_token_mask: torch.Tensor            # (T_valid,) bool
    gt_boxes: torch.Tensor                   # (M, 4) float32
    gt_token_masks: torch.Tensor             # (M, T_valid) float32


@torch.no_grad()
def extract_semantic_cache(
    extractor: LLMDetBackboneExtractor,
    loader: DataLoader,
    class_names: list[str],
    device: str,
    use_fp16: bool,
    desc: str,
) -> list[SemanticCachedTrajectory]:
    """Extract compact FP16 6-layer trajectories once for lightweight AMC training."""
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    cache: list[SemanticCachedTrajectory] = []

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
            valid_indices = mask_b.nonzero(as_tuple=False)
            t_valid = int(valid_indices.max().item()) + 1 if valid_indices.numel() > 0 else 1
            if traj.encoder_text_hidden_state is not None:
                t_valid = min(t_valid, int(traj.encoder_text_hidden_state.shape[1]))

            eval_tok_mask = torch.zeros((t_valid,), dtype=torch.bool)
            for sp in spans:
                for idx_tok in sp:
                    if idx_tok < t_valid:
                        eval_tok_mask[idx_tok] = True

            cids = samples[b].class_ids.tolist()
            gt_tok_masks = torch.zeros((len(cids), t_valid), dtype=torch.float32)
            for m_i, cid in enumerate(cids):
                if 0 <= cid < len(spans):
                    for idx_tok in spans[cid]:
                        if idx_tok < t_valid:
                            gt_tok_masks[m_i, idx_tok] = 1.0

            enc_txt = (
                traj.encoder_text_hidden_state[b, :t_valid].detach().to("cpu", dtype=torch.float16)
                if traj.encoder_text_hidden_state is not None
                else torch.zeros((t_valid, traj.layer_hidden_states.shape[-1]), dtype=torch.float16)
            )

            cache.append(
                SemanticCachedTrajectory(
                    layer_logits=traj.layer_logits[b, :, :, :t_valid].detach().to("cpu", dtype=torch.float16),
                    layer_boxes=traj.layer_boxes[b].detach().to("cpu", dtype=torch.float16),
                    layer_hidden_states=traj.layer_hidden_states[b].detach().to("cpu", dtype=torch.float16),
                    init_reference_points=traj.init_reference_points[b].detach().to("cpu", dtype=torch.float16),
                    encoder_text_hidden_state=enc_txt,
                    text_token_mask=mask_b[:t_valid].detach().to("cpu"),
                    eval_token_mask=eval_tok_mask,
                    gt_boxes=samples[b].boxes_cxcywh.detach().to("cpu", dtype=torch.float32),
                    gt_token_masks=gt_tok_masks,
                )
            )
    return cache


def collate_semantic_cache(
    batch: list[SemanticCachedTrajectory],
    device: str,
) -> tuple[DecoderTrajectory, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Collate cached semantic trajectories into a batched DecoderTrajectory on target device."""
    max_t = max(int(item.layer_logits.shape[-1]) for item in batch)
    bsz = len(batch)
    num_layers, num_queries, _ = batch[0].layer_boxes.shape
    d_model = batch[0].layer_hidden_states.shape[-1]

    logits = torch.full((bsz, num_layers, num_queries, max_t), -1e4, dtype=torch.float32)
    masks = torch.zeros((bsz, max_t), dtype=torch.bool)
    enc_text = torch.zeros((bsz, max_t, d_model), dtype=torch.float32)
    boxes = torch.empty((bsz, num_layers, num_queries, 4), dtype=torch.float32)
    hidden = torch.empty((bsz, num_layers, num_queries, d_model), dtype=torch.float32)
    init_ref = torch.empty((bsz, num_queries, 4), dtype=torch.float32)

    gt_boxes_list: list[torch.Tensor] = []
    gt_tok_list: list[torch.Tensor] = []
    eval_tok_list: list[torch.Tensor] = []

    for i, item in enumerate(batch):
        t_len = item.layer_logits.shape[-1]
        logits[i, :, :, :t_len] = item.layer_logits.float()
        masks[i, :t_len] = item.text_token_mask
        enc_text[i, :t_len] = item.encoder_text_hidden_state.float()
        boxes[i] = item.layer_boxes.float()
        hidden[i] = item.layer_hidden_states.float()
        init_ref[i] = item.init_reference_points.float()

        gt_boxes_list.append(item.gt_boxes.to(device))
        padded_gt_tok = torch.zeros((item.gt_token_masks.shape[0], max_t), dtype=torch.float32, device=device)
        padded_gt_tok[:, :t_len] = item.gt_token_masks.to(device)
        gt_tok_list.append(padded_gt_tok)

        padded_eval_tok = torch.zeros((max_t,), dtype=torch.bool, device=device)
        padded_eval_tok[:t_len] = item.eval_token_mask.to(device)
        eval_tok_list.append(padded_eval_tok)

    traj = DecoderTrajectory(
        layer_logits=logits.to(device),
        layer_boxes=boxes.to(device),
        layer_hidden_states=hidden.to(device),
        init_reference_points=init_ref.to(device),
        text_token_mask=masks.to(device),
        encoder_text_hidden_state=enc_text.to(device),
    )
    return traj, gt_boxes_list, gt_tok_list, eval_tok_list


def collect_detections_for_image(
    boxes_xyxy_norm: torch.Tensor,
    class_scores: torch.Tensor,
    image_idx: int,
    dest: dict[int, list[DetEntry]],
    min_score: float = 0.005,
    nms_iou: float = 0.65,
    max_per_image: int = 100,
) -> None:
    """Collect per-class detections matching COCOeval maxDets=100 protocol."""
    num_classes = class_scores.shape[1]
    img_candidates: list[tuple[int, float, np.ndarray]] = []

    for c in range(num_classes):
        sc = class_scores[:, c]
        keep = torch.where(sc >= min_score)[0]
        if keep.numel() == 0:
            continue
        b_c = boxes_xyxy_norm[keep]
        s_c = sc[keep]
        if b_c.shape[0] > 1:
            nms_keep = nms(b_c, s_c, nms_iou)
            b_c = b_c[nms_keep]
            s_c = s_c[nms_keep]

        b_np = b_c.cpu().numpy()
        s_np = s_c.cpu().numpy()
        for k in range(len(s_np)):
            img_candidates.append((c, float(s_np[k]), b_np[k]))

    img_candidates.sort(key=lambda x: x[1], reverse=True)
    for c, score_val, box_np in img_candidates[:max_per_image]:
        dest.setdefault(c, []).append(DetEntry(image_idx=image_idx, score=score_val, box_xyxy=box_np))


def compute_detailed_coco_metrics(
    dets_by_cls: dict[int, list[DetEntry]],
    gts_by_cls: dict[int, dict[int, list[GTEntry]]],
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall box AP (mAP@50:95), mAP@50, scale APs, and per-class AP breakdown."""
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    ap50_list: list[float] = []
    ap50_95_list: list[float] = []
    aps_list: list[float] = []
    apml_list: list[float] = []
    per_class: dict[str, dict[str, float | None]] = {}

    for c, cname in enumerate(class_names):
        c_dets = dets_by_cls.get(c, [])
        c_gts = gts_by_cls.get(c, {})
        ap50 = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.0, 10.0))
        if ap50 is not None:
            ap50_list.append(ap50)
            ap_thrs = [
                compute_coco_ap_for_class(c_dets, c_gts, iou_thr=t, area_range=(0.0, 10.0)) or 0.0
                for t in iou_thresholds
            ]
            c_ap50_95 = float(np.mean(ap_thrs))
            ap50_95_list.append(c_ap50_95)
            per_class[cname] = {
                "AP50_95": round(100.0 * c_ap50_95, 2),
                "AP50": round(100.0 * ap50, 2),
            }
        else:
            per_class[cname] = {"AP50_95": None, "AP50": None}

        ap_s = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.0, 0.01))
        if ap_s is not None:
            aps_list.append(ap_s)

        ap_ml = compute_coco_ap_for_class(c_dets, c_gts, iou_thr=0.50, area_range=(0.01, 10.0))
        if ap_ml is not None:
            apml_list.append(ap_ml)

    return {
        "box_AP_mAP50_95": round(100.0 * float(np.mean(ap50_95_list)) if ap50_95_list else 0.0, 2),
        "mAP50": round(100.0 * float(np.mean(ap50_list)) if ap50_list else 0.0, 2),
        "AP_Small_50": round(100.0 * float(np.mean(aps_list)) if aps_list else 0.0, 2),
        "AP_MedLarge_50": round(100.0 * float(np.mean(apml_list)) if apml_list else 0.0, 2),
        "per_class": per_class,
    }


def train_lightweight_amc_on_cache(
    amc_decoder: AMCDecoder,
    train_cache: list[SemanticCachedTrajectory],
    monitor_cache: list[SemanticCachedTrajectory],
    cfg: dict[str, Any],
    epochs: int,
    lr: float,
    device: str,
    save_path: Path,
) -> float:
    """Train <0.15M-param AMC-Decoder in ~10s using cached train trajectories + held-out train monitor."""
    amc_cfg = cfg["amc_decoder"]
    criterion = AMCDecoderLoss(
        ponder_lambda_prior=float(amc_cfg["ponder_lambda_prior"]),
        ponder_beta=float(amc_cfg["ponder_beta"]),
        cls_loss_weight=2.0,
        iou_match_threshold=float(cfg["training"]["iou_match_threshold"]),
    )
    optimizer = torch.optim.AdamW(
        amc_decoder.parameters(),
        lr=lr,
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_monitor_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in amc_decoder.state_dict().items()}
    batch_size = 12
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        amc_decoder.train()
        indices = list(range(len(train_cache)))
        random.shuffle(indices)
        tr_loss = 0.0
        tr_steps = 0

        for start in range(0, len(indices), batch_size):
            batch_items = [train_cache[i] for i in indices[start : start + batch_size]]
            traj, gt_b, gt_tok, eval_tok = collate_semantic_cache(batch_items, device=device)
            optimizer.zero_grad(set_to_none=True)
            out = amc_decoder(traj)
            losses = criterion(out, traj, gt_b, gt_token_masks_list=gt_tok, eval_token_mask_list=eval_tok)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(amc_decoder.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += float(losses["total_loss"].detach().item())
            tr_steps += 1

        scheduler.step()

        # Evaluate on held-out slice of train split (zero leakage from valid split)
        amc_decoder.eval()
        mon_loss = 0.0
        mon_steps = 0
        with torch.no_grad():
            for start in range(0, len(monitor_cache), 16):
                batch_items = monitor_cache[start : start + 16]
                traj, gt_b, gt_tok, eval_tok = collate_semantic_cache(batch_items, device=device)
                out = amc_decoder(traj)
                losses = criterion(out, traj, gt_b, gt_token_masks_list=gt_tok, eval_token_mask_list=eval_tok)
                mon_loss += float(losses["total_loss"].item())
                mon_steps += 1

        avg_tr = tr_loss / max(tr_steps, 1)
        avg_mon = mon_loss / max(mon_steps, 1)
        if avg_mon < best_monitor_loss:
            best_monitor_loss = avg_mon
            best_state = {k: v.detach().cpu().clone() for k, v in amc_decoder.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [AMC Epoch {epoch:02d}/{epochs:02d}] train_loss={avg_tr:.4f} | heldout_monitor_loss={avg_mon:.4f}",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    amc_decoder.load_state_dict(best_state)
    amc_decoder.eval()
    torch.save({"amc_decoder_state_dict": best_state, "best_monitor_loss": best_monitor_loss}, save_path)
    return train_sec


def evaluate_single_backbone(
    tag: str,
    cfg: dict[str, Any],
    train_subset: Subset,
    monitor_subset: Subset,
    val_ds: CocoDetectionDataset,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Run training + full 1,766-image valid evaluation for one frozen backbone."""
    spec = BACKBONE_REGISTRY[tag]
    label = spec["label"]
    use_fp16 = args.device.startswith("cuda")
    class_names = val_ds.class_names

    print(f"\n======================================================================", flush=True)
    print(f"[Backbone: {label}] Loading frozen checkpoint: {spec['checkpoint']}", flush=True)
    print(f"======================================================================", flush=True)

    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"],
        fallback_checkpoint=spec["fallback"],
        freeze=True,
        device=args.device,
    )
    frozen_params = sum(p.numel() for p in extractor.parameters())

    amc_cfg = cfg["amc_decoder"]
    amc_decoder = AMCDecoder(
        d_model=int(cfg["model"]["d_model"]),
        hidden_dim=int(amc_cfg["hidden_dim"]),
        absorption_threshold=float(amc_cfg["absorption_threshold"]),
        enable_transient_refiner=True,
        refiner_hidden_dim=int(amc_cfg["refiner_hidden_dim"]),
        enable_semantic_calibrator=True,
    ).to(args.device)
    trainable_params = sum(p.numel() for p in amc_decoder.parameters() if p.requires_grad)
    param_pct = 100.0 * trainable_params / max(frozen_params, 1)

    print(
        f"[{label}] Frozen params: {frozen_params:,} | Trainable AMC params: {trainable_params:,} ({param_pct:.3f}%)",
        flush=True,
    )

    # 1. Cache compact FP16 trajectories on train subset + held-out train monitor
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_detection_samples)
    monitor_loader = DataLoader(monitor_subset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_detection_samples)

    t_cache0 = time.perf_counter()
    train_cache = extract_semantic_cache(
        extractor, train_loader, class_names, device=args.device, use_fp16=use_fp16, desc=f"[{label}] Caching train ({len(train_subset)} imgs)"
    )
    monitor_cache = extract_semantic_cache(
        extractor, monitor_loader, class_names, device=args.device, use_fp16=use_fp16, desc=f"[{label}] Caching monitor ({len(monitor_subset)} imgs)"
    )
    cache_sec = time.perf_counter() - t_cache0

    # 2. Fast 15-epoch AMC training (~10s on T4)
    ckpt_save_path = out_dir / f"best_amc_hardhat_{tag}.pt"
    train_sec = train_lightweight_amc_on_cache(
        amc_decoder=amc_decoder,
        train_cache=train_cache,
        monitor_cache=monitor_cache,
        cfg=cfg,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        save_path=ckpt_save_path,
    )
    print(f"[{label}] AMC training finished in {train_sec:.1f}s (feature cache: {cache_sec:.1f}s).", flush=True)

    # Immediately free CPU RAM used by cached trajectories before full valid evaluation
    del train_cache, monitor_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Optional cross-domain zero-shot AMC checkpoint from construction-ppe Phase 1
    cross_amc: AMCDecoder | None = None
    cross_ckpt_path = Path(args.cross_domain_amc_checkpoint) if args.cross_domain_amc_checkpoint else None
    if tag == "llmdet_tiny" and cross_ckpt_path is not None and cross_ckpt_path.is_file():
        try:
            cross_state = torch.load(cross_ckpt_path, map_location=args.device)
            cross_amc = AMCDecoder(
                d_model=int(cfg["model"]["d_model"]),
                hidden_dim=int(amc_cfg["hidden_dim"]),
                absorption_threshold=float(amc_cfg["absorption_threshold"]),
                enable_transient_refiner=bool(amc_cfg["enable_transient_refiner"]),
                refiner_hidden_dim=int(amc_cfg["refiner_hidden_dim"]),
                enable_semantic_calibrator=False,
            ).to(args.device)
            cross_amc.load_state_dict(cross_state["amc_decoder_state_dict"], strict=True)
            cross_amc.eval()
            print(f"[{label}] Also evaluating cross-domain zero-shot AMC checkpoint: {cross_ckpt_path}", flush=True)
        except Exception as exc:
            print(f"[{label}] Skipping cross-domain checkpoint ({exc})", flush=True)
            cross_amc = None

    # 3. Single-pass full valid split evaluation (1,766 official ODinW35 valid images)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_detection_samples)
    gts_by_cls: dict[int, dict[int, list[GTEntry]]] = {}
    dets_frozen: dict[int, list[DetEntry]] = {}
    dets_v_rescore: dict[int, list[DetEntry]] = {}
    dets_full_amc: dict[int, list[DetEntry]] = {}
    dets_cross_amc: dict[int, list[DetEntry]] | None = {} if cross_amc is not None else None

    tokenizer = getattr(extractor.processor, "tokenizer", None)
    gamma = float(args.markov_gamma)
    global_img_idx = 0

    with torch.no_grad():
        for samples in tqdm(val_loader, desc=f"[{label}] Evaluating HardHatWorkers valid ({len(val_ds)} imgs)"):
            images = [s.image for s in samples]
            labels_batch = [class_names for _ in samples]
            inputs = extractor.prepare_inputs(images, labels_batch, device=args.device)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                traj = extractor(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    token_type_ids=inputs.get("token_type_ids"),
                    attention_mask=inputs.get("attention_mask"),
                    pixel_mask=inputs.get("pixel_mask"),
                )
            amc_out = amc_decoder(traj)
            cross_out = cross_amc(traj) if cross_amc is not None else None

            bsz = len(samples)
            for b in range(bsz):
                img_idx = global_img_idx
                global_img_idx += 1

                sample = samples[b]
                gt_xyxy = box_cxcywh_to_xyxy(sample.boxes_cxcywh).numpy()
                gt_areas = (sample.boxes_cxcywh[:, 2] * sample.boxes_cxcywh[:, 3]).numpy()
                for k, cid in enumerate(sample.class_ids.tolist()):
                    gts_by_cls.setdefault(cid, {}).setdefault(img_idx, []).append(
                        GTEntry(box_xyxy=gt_xyxy[k], area=float(gt_areas[k]))
                    )

                ids_b = inputs["input_ids"][b : b + 1]

                # (a) Frozen Zero-Shot Baseline (Layer 6)
                raw_boxes = box_cxcywh_to_xyxy(traj.layer_boxes[b, -1]).clamp(0.0, 1.0)
                raw_scores = extractor.aggregate_phrase_scores(
                    traj.layer_logits[b, -1], ids_b, tokenizer=tokenizer, text_labels=class_names
                )
                collect_detections_for_image(raw_boxes, raw_scores, img_idx, dets_frozen)

                # (b) Route 3 Markov Observability V_i Re-scoring Only (rank-equivalent multiplicative gating)
                alpha = gamma / max(1.0 - gamma, 1e-3)
                v_gate = amc_out.observability[b].unsqueeze(-1).clamp(1e-4, 1.0) ** alpha
                v_rescored = raw_scores.clamp(0.0, 1.0) * v_gate
                collect_detections_for_image(raw_boxes, v_rescored, img_idx, dets_v_rescore)

                # (c) Route 3 Full AMC-Decoder (Halting + Box Refiner + Open-Vocab Semantic Calibrator + V_i)
                amc_boxes = box_cxcywh_to_xyxy(amc_out.final_boxes[b]).clamp(0.0, 1.0)
                amc_scores = extractor.aggregate_phrase_scores(
                    amc_out.final_logits[b], ids_b, tokenizer=tokenizer, text_labels=class_names
                )
                full_scores = amc_scores.clamp(0.0, 1.0) * v_gate
                collect_detections_for_image(amc_boxes, full_scores, img_idx, dets_full_amc)

                # (d) Optional Cross-Domain Zero-Shot AMC-Decoder (from construction-ppe)
                if cross_out is not None and dets_cross_amc is not None:
                    cv_gate = cross_out.observability[b].unsqueeze(-1).clamp(1e-4, 1.0) ** alpha
                    c_boxes = box_cxcywh_to_xyxy(cross_out.final_boxes[b]).clamp(0.0, 1.0)
                    c_scores = extractor.aggregate_phrase_scores(
                        cross_out.final_logits[b], ids_b, tokenizer=tokenizer, text_labels=class_names
                    )
                    c_rescored = c_scores.clamp(0.0, 1.0) * cv_gate
                    collect_detections_for_image(c_boxes, c_rescored, img_idx, dets_cross_amc)

    rows: dict[str, Any] = {
        f"{label} (Frozen Zero-Shot Baseline)": {
            "trainable_params": 0,
            "trainable_pct": 0.0,
            **compute_detailed_coco_metrics(dets_frozen, gts_by_cls, class_names),
        },
    }
    if dets_cross_amc is not None:
        rows[f"{label} + Cross-Domain Zero-Shot AMC (ppe->HardHat)"] = {
            "trainable_params": 0,
            "trainable_pct": 0.0,
            **compute_detailed_coco_metrics(dets_cross_amc, gts_by_cls, class_names),
        }
    rows[f"{label} + Route 3 (Markov V_i Re-score)"] = {
        "trainable_params": trainable_params,
        "trainable_pct": round(param_pct, 3),
        **compute_detailed_coco_metrics(dets_v_rescore, gts_by_cls, class_names),
    }
    rows[f"{label} + Route 3 Full AMC-Decoder (Ours)"] = {
        "trainable_params": trainable_params,
        "trainable_pct": round(param_pct, 3),
        "amc_train_time_sec": round(train_sec, 2),
        "cache_time_sec": round(cache_sec, 2),
        **compute_detailed_coco_metrics(dets_full_amc, gts_by_cls, class_names),
    }

    del extractor, amc_decoder, cross_amc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return rows


def save_comparison_plot(results: dict[str, Any], out_png: Path) -> None:
    """Render 2-panel comparison chart: Overall box AP vs Paper Table 14 + Per-Class AP breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    # Panel 1: Overall HardHatWorkers box AP (mAP@50:95)
    labels_p1: list[str] = []
    values_p1: list[float] = []
    colors_p1: list[str] = []

    for name, val in PAPER_TABLE14_BASELINES.items():
        labels_p1.append(name.replace("[Paper Table 14] ", "Paper: "))
        values_p1.append(float(val))
        colors_p1.append("#9aa0a6")

    for name, m in results["evaluated_models"].items():
        labels_p1.append(name)
        values_p1.append(float(m["box_AP_mAP50_95"]))
        if "Full AMC-Decoder" in name:
            colors_p1.append("#d62728" if "LLMDet" in name else "#ff7f0e")
        elif "Zero-Shot Baseline" in name:
            colors_p1.append("#4c78a8")
        else:
            colors_p1.append("#59a14f")

    y_pos = np.arange(len(labels_p1))
    bars = axes[0].barh(y_pos, values_p1, color=colors_p1, height=0.68)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels_p1, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("COCO box AP (mAP@50:95, %)")
    axes[0].set_title("ODinW35 HardHatWorkers: Head-to-Head vs. Paper Table 14")
    axes[0].grid(True, axis="x", alpha=0.3)
    max_v = max(values_p1) if values_p1 else 20.0
    axes[0].set_xlim(0, max_v * 1.18)
    for bar, val in zip(bars, values_p1):
        axes[0].text(val + max_v * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=8.5)

    # Panel 2: Per-class AP@50:95 breakdown (head [unhelmeted] vs helmet vs person)
    eval_items = [
        (name, m)
        for name, m in results["evaluated_models"].items()
        if "Zero-Shot Baseline" in name or "Full AMC-Decoder" in name
    ]
    active_classes = [
        c
        for c in HARDHAT_CLASSES
        if any(m["per_class"].get(c, {}).get("AP50_95") is not None for _, m in eval_items)
    ]
    x = np.arange(len(active_classes))
    width = 0.8 / max(len(eval_items), 1)

    for idx, (name, m) in enumerate(eval_items):
        vals = [float(m["per_class"].get(c, {}).get("AP50_95") or 0.0) for c in active_classes]
        offset = (idx - (len(eval_items) - 1) / 2.0) * width
        axes[1].bar(x + offset, vals, width=width * 0.92, label=name)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c}\n({'bare head' if c == 'head' else c})" for c in active_classes])
    axes[1].set_ylabel("Per-Class AP@50:95 (%)")
    axes[1].set_title("Per-Class Breakdown (Resolving Paper Sec. B.2 'helmet' vs 'head' Confusion)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def print_comparison_table(results: dict[str, Any]) -> None:
    print("\n==================== ODinW35 HardHatWorkers vs. PAPER TABLE 14 ====================", flush=True)
    header = f"{'Method':<48} | {'box AP (50:95)':>14} | {'mAP@50':>7} | {'head AP':>7} | {'helmet AP':>9} | {'Train Params':>12}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for name, ap in PAPER_TABLE14_BASELINES.items():
        print(f"{name:<48} | {ap:>14.2f} | {'-':>7} | {'-':>7} | {'-':>9} | {'172M (Pretr)':>12}", flush=True)

    print("-" * len(header), flush=True)
    for name, m in results["evaluated_models"].items():
        head_ap = m["per_class"].get("head", {}).get("AP50_95")
        helm_ap = m["per_class"].get("helmet", {}).get("AP50_95")
        head_s = f"{head_ap:.2f}" if head_ap is not None else "N/A"
        helm_s = f"{helm_ap:.2f}" if helm_ap is not None else "N/A"
        p_cnt = int(m.get("trainable_params", 0))
        p_str = "0 (Frozen)" if p_cnt == 0 else f"{p_cnt/1e6:.2f}M ({m['trainable_pct']:.2f}%)"
        print(
            f"{name:<48} | {m['box_AP_mAP50_95']:>14.2f} | {m['mAP50']:>7.2f} | {head_s:>7} | {helm_s:>9} | {p_str:>12}",
            flush=True,
        )
    print("===================================================================================", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Markov-Grounding-DINO on ODinW35 HardHatWorkers vs Paper Table 14.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-dir", type=str, default="/content/data/odinw_hardhatworkers")
    parser.add_argument(
        "--backbones",
        type=str,
        default="mm_gdino_c3,llmdet_tiny",
        help="Comma-separated backbones from {mm_gdino_c3, llmdet_tiny}.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max-train-samples", type=int, default=600, help="Train subset cached in CPU RAM (<2.2GB).")
    parser.add_argument("--monitor-samples", type=int, default=150, help="Held-out train monitor subset for best epoch.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="None evaluates all 1,766 official valid images.")
    parser.add_argument("--markov-gamma", type=float, default=0.30)
    parser.add_argument("--cross-domain-amc-checkpoint", type=str, default="outputs/amc_checkpoints/best_amc_decoder.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/odinw_hardhatworkers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(int(cfg["training"].get("seed", 42)))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ann, val_ann = ensure_hardhatworkers_dataset(args.dataset_dir)

    full_train_ds = CocoDetectionDataset(
        train_ann,
        max_samples=args.max_train_samples + args.monitor_samples,
        shuffle_seed=42,
        class_names_override=HARDHAT_CLASSES,
    )
    val_ds = CocoDetectionDataset(
        val_ann,
        max_samples=args.max_val_samples,
        class_names_override=HARDHAT_CLASSES,
    )

    n_total_sub = len(full_train_ds)
    n_mon = min(args.monitor_samples, max(1, n_total_sub // 5))
    n_tr = max(1, n_total_sub - n_mon)
    train_subset = Subset(full_train_ds, list(range(0, n_tr)))
    monitor_subset = Subset(full_train_ds, list(range(n_tr, n_tr + n_mon)))

    # Count GT boxes per class in valid split for transparent diagnostic logging
    val_gt_counts = {c: 0 for c in val_ds.class_names}
    for im in val_ds.images_info:
        for ann in val_ds.anns_by_img.get(int(im["id"]), []):
            cid = val_ds.cat_id_to_idx[int(ann["category_id"])]
            val_gt_counts[val_ds.class_names[cid]] += 1

    print(
        f"[Dataset Ready] HardHatWorkers classes={val_ds.class_names} | "
        f"train_subset={len(train_subset)} (+{len(monitor_subset)} held-out train monitor) | "
        f"official valid images={len(val_ds)} | valid GT counts={val_gt_counts}",
        flush=True,
    )

    requested_tags = [t.strip() for t in args.backbones.split(",") if t.strip()]
    for t in requested_tags:
        if t not in BACKBONE_REGISTRY:
            raise ValueError(f"Unknown backbone tag '{t}'. Valid options: {list(BACKBONE_REGISTRY)}")

    results: dict[str, Any] = {
        "benchmark": "ODinW35 / HardHatWorkers",
        "protocol": "valid/annotations_without_background.json (COCO 101-point mAP@50:95 = box AP)",
        "num_valid_images": len(val_ds),
        "valid_gt_instance_counts": val_gt_counts,
        "paper_table14_reference_box_AP": PAPER_TABLE14_BASELINES,
        "evaluated_models": {},
    }

    out_json = out_dir / "hardhatworkers_comparison.json"
    out_png = out_dir / "hardhatworkers_vs_paper_table14.png"

    for tag in requested_tags:
        backbone_rows = evaluate_single_backbone(
            tag=tag,
            cfg=cfg,
            train_subset=train_subset,
            monitor_subset=monitor_subset,
            val_ds=val_ds,
            args=args,
            out_dir=out_dir,
        )
        results["evaluated_models"].update(backbone_rows)

        # Flush JSON and chart immediately after each backbone finishes
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        save_comparison_plot(results, out_png)

    print_comparison_table(results)
    print(f"\n[Saved] JSON summary -> {out_json}", flush=True)
    print(f"[Saved] Comparison chart -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
