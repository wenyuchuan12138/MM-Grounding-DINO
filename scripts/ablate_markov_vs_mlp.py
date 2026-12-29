"""Controlled Scientific Ablation: Neural-HMM (42,960) vs. Parameter-Matched 3-Class MLPs (~42.9K).

Directly tests two fundamental scientific questions under strict ceteris paribus conditions:
  Q1 (Markov Recursion vs. Plain MLP):
      Given the EXACT same 9-D kinematics + 256-D decoder features, ~42.9K parameter budget,
      disjoint 2,000-image COCO-80 training cache, 1-to-1 Hungarian 3-state assignment,
      Pairwise AP Ranking Loss, and learnable bounded ``cal_beta``, does the explicit Markov
      transition matrix ``A_theta`` + Forward-Backward smoother outperform:
        - ``Memoryless-MLP`` (42,948 params: identical per-layer network minus 12 Markov params & FB)
        - ``Concat-6L-MLP``  (42,887 params: 6-layer concatenated dense 3-class MLP, 0 Markov structure)
  Q2 (3-State Separation & Downstream s1-POMDP Coupling):
      Does ``Neural-HMM`` separate ``(s0=BG, s1=Ambiguous/Duplicate, s2=Converged)`` more cleanly,
      suppress sudden Layer-6 hallucination spikes better, and drive downstream ``s1``-POMDP + ``s2``-WBF
      more effectively than ``Concat-6L-MLP``?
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
import torch.nn as nn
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
from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.hmm_decoder import (
    MemorylessLayerMLPDecoder,
    NeuralHMMLoss,
    NeuralHMMPOMDPDetector,
    NeuralLatentHMMDecoder,
    PlainConcatMLPDecoder,
)
from src.hmm_decoder.neural_hmm import _sanitize_logits
from src.utils.datasets import CocoDetectionDataset
from src.utils.geometry import box_cxcywh_to_xyxy, pairwise_iou_xyxy


def train_controlled_3state_model(
    label: str,
    model: nn.Module,
    train_cache: list[NeuralHMMCacheItem],
    val_cache: list[NeuralHMMCacheItem],
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: str,
    save_path: Path,
) -> list[dict[str, float]]:
    """Train HMM or MLP under identical seed, batch order, optimizer, and predictive val selection."""
    set_seed(seed)
    criterion = NeuralHMMLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_pred = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        idxs = list(range(len(train_cache)))
        random.shuffle(idxs)
        tr_pred = tr_ce = tr_rank = 0.0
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
            ce_v = float(losses["loss_hmm_state"].item())
            rk_v = float(losses["loss_ranking"].item())
            tr_ce += ce_v
            tr_rank += rk_v
            tr_pred += ce_v + criterion.ranking_weight * rk_v
            steps += 1
        scheduler.step()

        model.eval()
        val_pred = val_ce = val_rank = 0.0
        vsteps = 0
        with torch.no_grad():
            for s in range(0, len(val_cache), batch_size):
                batch = val_cache[s : s + batch_size]
                traj, gt_b, gt_t, ev_t = collate_neural_hmm(batch, device=device)
                out = model(traj)
                losses = criterion(model, out, traj, gt_b, gt_t, ev_t)
                ce_v = float(losses["loss_hmm_state"].item())
                rk_v = float(losses["loss_ranking"].item())
                val_ce += ce_v
                val_rank += rk_v
                val_pred += ce_v + criterion.ranking_weight * rk_v
                vsteps += 1

        cur_beta = float(model.get_cal_beta().item())  # type: ignore[operator]
        row = {
            "epoch": ep,
            "train_pred": round(tr_pred / max(steps, 1), 4),
            "train_ce": round(tr_ce / max(steps, 1), 4),
            "train_rank": round(tr_rank / max(steps, 1), 4),
            "val_pred": round(val_pred / max(vsteps, 1), 4),
            "val_ce": round(val_ce / max(vsteps, 1), 4),
            "val_rank": round(val_rank / max(vsteps, 1), 4),
            "cal_beta": round(cur_beta, 4),
        }
        history.append(row)
        print(
            f"[{label} Ep {ep:02d}/{epochs}] tr={row['train_pred']:.4f} (ce={row['train_ce']:.4f}, rk={row['train_rank']:.4f}) "
            f"| val={row['val_pred']:.4f} (ce={row['val_ce']:.4f}, rk={row['val_rank']:.4f}) | beta={cur_beta:.4f}",
            flush=True,
        )
        if row["val_pred"] < best_val_pred:
            best_val_pred = row["val_pred"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_label": label, "state_dict": best_state, "best_val_pred": best_val_pred, "history": history}, save_path)
    return history


def _new_diag_accumulator() -> dict[str, Any]:
    return {
        "gt_s2_sum": np.zeros(3, dtype=np.float64),
        "gt_s2_cnt": 0,
        "gt_s1_sum": np.zeros(3, dtype=np.float64),
        "gt_s1_cnt": 0,
        "gt_s0_sum": np.zeros(3, dtype=np.float64),
        "gt_s0_cnt": 0,
        "late_spike_s2_sum": 0.0,
        "late_spike_cnt": 0,
    }


def _merge_diag(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k in ("gt_s2_sum", "gt_s1_sum", "gt_s0_sum"):
        dst[k] = dst[k] + src[k]
    for k in ("gt_s2_cnt", "gt_s1_cnt", "gt_s0_cnt", "late_spike_s2_sum", "late_spike_cnt"):
        dst[k] = dst[k] + src[k]


def _summarize_diag(acc: dict[str, Any]) -> dict[str, Any]:
    s2_vec = acc["gt_s2_sum"] / max(acc["gt_s2_cnt"], 1)
    s1_vec = acc["gt_s1_sum"] / max(acc["gt_s1_cnt"], 1)
    s0_vec = acc["gt_s0_sum"] / max(acc["gt_s0_cnt"], 1)
    obj_s2 = float(s2_vec[2])
    bg_s2 = float(s0_vec[2])
    snr = obj_s2 / max(bg_s2, 1e-6)
    late_fp_s2 = float(acc["late_spike_s2_sum"] / max(acc["late_spike_cnt"], 1))
    return {
        "gt_s2_posterior": [round(float(x), 4) for x in s2_vec],
        "gt_s1_posterior": [round(float(x), 4) for x in s1_vec],
        "gt_s0_posterior": [round(float(x), 4) for x in s0_vec],
        "object_s2": round(obj_s2, 4),
        "ambiguous_s1": round(float(s1_vec[1]), 4),
        "background_s2": round(bg_s2, 4),
        "obj_bg_s2_snr": round(snr, 2),
        "late_spike_fp_s2": round(late_fp_s2, 4),
        "late_spike_fp_count": int(acc["late_spike_cnt"]),
    }


@torch.no_grad()
def eval_benchmark_markov_vs_mlp(
    domain_name: str,
    dataset: Dataset,
    class_names: list[str],
    extractor: LLMDetBackboneExtractor,
    mem_mlp: MemorylessLayerMLPDecoder,
    cat_mlp: PlainConcatMLPDecoder,
    neural_hmm: NeuralLatentHMMDecoder,
    cat_pomdp: NeuralHMMPOMDPDetector,
    hmm_pomdp: NeuralHMMPOMDPDetector,
    device: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    use_fp16 = device.startswith("cuda")
    tokenizer = getattr(extractor.processor, "tokenizer", None)
    mem_mlp.eval()
    cat_mlp.eval()
    neural_hmm.eval()

    gts: dict[int, dict[int, list[GTEntry]]] = {}
    dets_p6: dict[int, list[DetEntry]] = {}
    dets_mem_1x: dict[int, list[DetEntry]] = {}
    dets_cat_1x: dict[int, list[DetEntry]] = {}
    dets_hmm_1x: dict[int, list[DetEntry]] = {}
    dets_cat_pomdp: dict[int, list[DetEntry]] = {}
    dets_hmm_pomdp: dict[int, list[DetEntry]] = {}

    views_cat = 0
    views_hmm = 0
    same_roi_decisions = 0

    diag_models = {
        "memoryless_mlp": _new_diag_accumulator(),
        "concat_6l_mlp": _new_diag_accumulator(),
        "neural_hmm": _new_diag_accumulator(),
    }

    for img_idx in tqdm(range(len(dataset)), desc=f"[Markov vs MLP] {domain_name} ({len(dataset)} imgs)"):
        sample = dataset[img_idx]
        gt_cxcywh = sample.boxes_cxcywh.float()
        gt_xyxy_np = box_cxcywh_to_xyxy(gt_cxcywh).numpy()
        gt_areas = (gt_cxcywh[:, 2] * gt_cxcywh[:, 3]).numpy()
        cids_list = sample.class_ids.tolist()
        for k, cid in enumerate(cids_list):
            gts.setdefault(cid, {}).setdefault(img_idx, []).append(
                GTEntry(box_xyxy=gt_xyxy_np[k], area=float(gt_areas[k]))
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

        raw_boxes_xyxy = box_cxcywh_to_xyxy(g_traj.layer_boxes[0, -1].float()).clamp(0.0, 1.0)
        raw_probs = extractor.aggregate_phrase_scores(
            g_traj.layer_logits[0, -1].float(), g_in["input_ids"], tokenizer=tokenizer, text_labels=class_names
        )

        # 1. Paper Layer-6 (1x)
        _collect_dets(raw_boxes_xyxy, raw_probs, img_idx, dets_p6)

        # 2. Memoryless-MLP (1x)
        out_mem = mem_mlp(g_traj)
        beta_mem = float(mem_mlp.get_cal_beta().item())
        boxes_mem = box_cxcywh_to_xyxy(out_mem.stabilized_boxes[0].float()).clamp(0.0, 1.0)
        probs_mem = mem_mlp.calibrate_phrase_probs(raw_probs, out_mem.converged_belief[0], beta=beta_mem)
        _collect_dets(boxes_mem, probs_mem, img_idx, dets_mem_1x)

        # 3. Concat-6L-MLP (1x)
        out_cat = cat_mlp(g_traj)
        beta_cat = cat_pomdp._effective_beta()
        boxes_cat = box_cxcywh_to_xyxy(out_cat.stabilized_boxes[0].float()).clamp(0.0, 1.0)
        probs_cat = cat_mlp.calibrate_phrase_probs(raw_probs, out_cat.converged_belief[0], beta=beta_cat)
        _collect_dets(boxes_cat, probs_cat, img_idx, dets_cat_1x)

        # 4. Neural-HMM (1x)
        out_hmm = neural_hmm(g_traj)
        beta_hmm = hmm_pomdp._effective_beta()
        boxes_hmm = box_cxcywh_to_xyxy(out_hmm.stabilized_boxes[0].float()).clamp(0.0, 1.0)
        probs_hmm = neural_hmm.calibrate_phrase_probs(raw_probs, out_hmm.converged_belief[0], beta=beta_hmm)
        _collect_dets(boxes_hmm, probs_hmm, img_idx, dets_hmm_1x)

        # 5 & 6. Downstream s1-POMDP + s2-WBF (sharing identical backbone views via per-image cache!)
        shared_view_cache: dict[tuple[str, tuple[int, int, int, int]], tuple[DecoderTrajectory, torch.Tensor]] = {}

        res_cat = cat_pomdp.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            global_hmm_posteriors=out_cat.state_posteriors[0],
            global_stabilized_boxes=out_cat.stabilized_boxes[0],
            max_per_image=100,
            precomputed_view_cache=shared_view_cache,
        )
        views_cat += res_cat.num_views_run
        for k in range(len(res_cat.scores)):
            cid = int(res_cat.class_ids[k])
            dets_cat_pomdp.setdefault(cid, []).append(
                DetEntry(image_idx=img_idx, score=float(res_cat.scores[k]), box_xyxy=res_cat.boxes_xyxy_norm[k])
            )

        res_hmm = hmm_pomdp.detect(
            image=sample.image,
            text_labels=class_names,
            global_traj=g_traj,
            global_input_ids=g_in["input_ids"],
            global_hmm_posteriors=out_hmm.state_posteriors[0],
            global_stabilized_boxes=out_hmm.stabilized_boxes[0],
            max_per_image=100,
            precomputed_view_cache=shared_view_cache,
        )
        views_hmm += res_hmm.num_views_run
        for k in range(len(res_hmm.scores)):
            cid = int(res_hmm.class_ids[k])
            dets_hmm_pomdp.setdefault(cid, []).append(
                DetEntry(image_idx=img_idx, score=float(res_hmm.scores[k]), box_xyxy=res_hmm.boxes_xyxy_norm[k])
            )

        rois_c_round = [tuple(round(v, 3) for v in r) for r in res_cat.macro_rois]
        rois_h_round = [tuple(round(v, 3) for v in r) for r in res_hmm.macro_rois]
        if rois_c_round == rois_h_round:
            same_roi_decisions += 1

        # Ground-truth 3-state separation & sudden Layer-6 hallucination spike audit
        if gt_cxcywh.numel() > 0:
            gt_dev = box_cxcywh_to_xyxy(gt_cxcywh.to(device))
            iou_mat = pairwise_iou_xyxy(raw_boxes_xyxy, gt_dev)
            max_iou = iou_mat.max(dim=-1).values.detach().cpu().numpy()

            valid_cids = [c if 0 <= c < raw_probs.shape[1] else 0 for c in cids_list]
            gt_prob_mat = raw_probs[:, valid_cids]
            cost_np = (-iou_mat - 0.5 * gt_prob_mat).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            q_cnt = raw_boxes_xyxy.shape[0]
            gt_state = np.full((q_cnt,), -1, dtype=np.int64)
            gt_state[max_iou < 0.10] = 0
            gt_state[(max_iou >= 0.18) & (max_iou < 0.75)] = 1
            for r, c in zip(row_ind, col_ind):
                iou_rc = float(iou_mat[r, c].item())
                if iou_rc >= 0.40:
                    gt_state[r] = 2
                elif iou_rc >= 0.18:
                    gt_state[r] = 1

            # Sudden Layer-6 false-positive spikes: quiet in Layers 1..4 (<0.10), spikes at Layer 6 (>=0.16), GT IoU < 0.10
            spans = extractor.match_label_token_spans(g_in["input_ids"], tokenizer, class_names)
            t_len = g_traj.layer_logits.shape[-1]
            ev_mask = torch.zeros((t_len,), dtype=torch.bool, device=device)
            for sp in spans:
                for tok_i in sp:
                    if tok_i < t_len:
                        ev_mask[tok_i] = True
            clean_l = _sanitize_logits(g_traj.layer_logits, g_traj.text_token_mask)[0]
            p_all = torch.sigmoid(clean_l)
            if ev_mask.any():
                p_all = p_all[:, :, ev_mask]
            layer_peaks = p_all.max(dim=-1).values.detach().cpu().numpy()  # (L, Q)
            if layer_peaks.shape[0] >= 6:
                late_spike_mask = (max_iou < 0.10) & (layer_peaks[:4].max(axis=0) < 0.10) & (layer_peaks[5] >= 0.16)
            else:
                late_spike_mask = np.zeros((q_cnt,), dtype=bool)

            m2_mask = gt_state == 2
            m1_mask = gt_state == 1
            m0_mask = gt_state == 0
            for m_key, m_out in (
                ("memoryless_mlp", out_mem),
                ("concat_6l_mlp", out_cat),
                ("neural_hmm", out_hmm),
            ):
                p_last = m_out.state_posteriors[0, -1].detach().cpu().numpy()  # (Q, 3)
                acc = diag_models[m_key]
                if m2_mask.any():
                    acc["gt_s2_sum"] += p_last[m2_mask].sum(axis=0)
                    acc["gt_s2_cnt"] += int(m2_mask.sum())
                if m1_mask.any():
                    acc["gt_s1_sum"] += p_last[m1_mask].sum(axis=0)
                    acc["gt_s1_cnt"] += int(m1_mask.sum())
                if m0_mask.any():
                    acc["gt_s0_sum"] += p_last[m0_mask].sum(axis=0)
                    acc["gt_s0_cnt"] += int(m0_mask.sum())
                if late_spike_mask.any():
                    acc["late_spike_s2_sum"] += float(p_last[late_spike_mask, 2].sum())
                    acc["late_spike_cnt"] += int(late_spike_mask.sum())

    n_imgs = max(len(dataset), 1)
    metrics = {
        "paper_layer6": _compute_ap_suite(dets_p6, gts, len(class_names)),
        "memoryless_mlp_1x": _compute_ap_suite(dets_mem_1x, gts, len(class_names)),
        "concat_6l_mlp_1x": _compute_ap_suite(dets_cat_1x, gts, len(class_names)),
        "neural_hmm_1x": _compute_ap_suite(dets_hmm_1x, gts, len(class_names)),
        "concat_6l_mlp_pomdp": _compute_ap_suite(dets_cat_pomdp, gts, len(class_names)),
        "neural_hmm_pomdp": _compute_ap_suite(dets_hmm_pomdp, gts, len(class_names)),
        "avg_views_concat_mlp": round(views_cat / n_imgs, 2),
        "avg_views_neural_hmm": round(views_hmm / n_imgs, 2),
        "identical_roi_rate": round(same_roi_decisions / n_imgs, 4),
    }
    return metrics, diag_models


def save_markov_vs_mlp_figure(summary: dict[str, Any], out_png: Path) -> None:
    benchmarks = summary["benchmarks"]
    domains = list(benchmarks.keys())
    short = [d.split(" ")[0] for d in domains]
    x = np.arange(len(short))

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))

    # Panel 1: Same-Compute 1x mAP@50:95
    w1 = 0.20
    p6 = [benchmarks[d]["paper_layer6"]["mAP50_95"] for d in domains]
    mm = [benchmarks[d]["memoryless_mlp_1x"]["mAP50_95"] for d in domains]
    cm = [benchmarks[d]["concat_6l_mlp_1x"]["mAP50_95"] for d in domains]
    hm = [benchmarks[d]["neural_hmm_1x"]["mAP50_95"] for d in domains]

    bars1 = [
        axes[0].bar(x - 1.5 * w1, p6, width=w1, color="#94a3b8", label="Paper L6 (0 params)"),
        axes[0].bar(x - 0.5 * w1, mm, width=w1, color="#f59e0b", label="Memoryless-MLP (42.9K)"),
        axes[0].bar(x + 0.5 * w1, cm, width=w1, color="#6366f1", label="Concat-6L-MLP (42.9K)"),
        axes[0].bar(x + 1.5 * w1, hm, width=w1, color="#10b981", label="Neural-HMM (43.0K, Ours)"),
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=10, ha="right")
    axes[0].set_ylabel("mAP@50:95 (%)")
    axes[0].set_title("Q1: Same-Compute 1x Calibration (Markov vs. MLPs)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8)
    for bgroup in bars1:
        for bar in bgroup:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)

    # Panel 2: Downstream s1-POMDP + s2-WBF Coupling
    w2 = 0.25
    cp = [benchmarks[d]["concat_6l_mlp_pomdp"]["mAP50_95"] for d in domains]
    hp = [benchmarks[d]["neural_hmm_pomdp"]["mAP50_95"] for d in domains]
    bars2 = [
        axes[1].bar(x - w2, p6, width=w2, color="#94a3b8", label="Paper L6 (1x)"),
        axes[1].bar(x, cp, width=w2, color="#6366f1", label="Concat-6L-MLP + s1-POMDP"),
        axes[1].bar(x + w2, hp, width=w2, color="#10b981", label="Neural-HMM + s1-POMDP (Ours)"),
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=10, ha="right")
    axes[1].set_ylabel("mAP@50:95 (%)")
    axes[1].set_title("Q2: Downstream 3-State Coupled s1-POMDP + s2-WBF")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.8)
    for bgroup in bars2:
        for bar in bgroup:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    # Panel 3: Ground-Truth 3-State Separation & Late-Spike Hallucination Audit
    diag = summary["three_state_diagnostics"]
    cat_labels = ["GT Object\nP(s2) ↑", "GT Ambig/Dup\nP(s1) ↑", "GT Background\nP(s2) ↓", "Late-Spike FP\nP(s2) ↓"]
    xd = np.arange(len(cat_labels))
    wd = 0.25
    vals_mm = [
        diag["memoryless_mlp"]["object_s2"],
        diag["memoryless_mlp"]["ambiguous_s1"],
        diag["memoryless_mlp"]["background_s2"],
        diag["memoryless_mlp"]["late_spike_fp_s2"],
    ]
    vals_cm = [
        diag["concat_6l_mlp"]["object_s2"],
        diag["concat_6l_mlp"]["ambiguous_s1"],
        diag["concat_6l_mlp"]["background_s2"],
        diag["concat_6l_mlp"]["late_spike_fp_s2"],
    ]
    vals_hm = [
        diag["neural_hmm"]["object_s2"],
        diag["neural_hmm"]["ambiguous_s1"],
        diag["neural_hmm"]["background_s2"],
        diag["neural_hmm"]["late_spike_fp_s2"],
    ]
    bars3 = [
        axes[2].bar(xd - wd, vals_mm, width=wd, color="#f59e0b", label="Memoryless-MLP"),
        axes[2].bar(xd, vals_cm, width=wd, color="#6366f1", label="Concat-6L-MLP"),
        axes[2].bar(xd + wd, vals_hm, width=wd, color="#10b981", label="Neural-HMM (Ours)"),
    ]
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels(cat_labels, fontsize=8.5)
    axes[2].set_ylim(0.0, max(max(vals_mm), max(vals_cm), max(vals_hm), 0.5) * 1.18)
    axes[2].set_ylabel("Mean Predicted State Probability")
    axes[2].set_title("Held-Out GT 3-State Separation & Spike Rejection")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.8)
    for bgroup in bars3:
        for bar in bgroup:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8)

    fig.suptitle("Controlled Markov Existence Ablation: ~43K Neural-HMM vs. ~43K Non-Markov 3-Class MLPs", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled ablation: ~43K Neural-HMM vs. ~43K 3-Class MLPs.")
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
    p.add_argument("--max-macro-rois", type=int, default=2)
    p.add_argument("--force-retrain", action="store_true", help="Force re-caching and retraining even if checkpoints exist.")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=str, default="outputs/markov_vs_mlp_ablation")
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
    print(f"[Markov vs. MLP Ablation] Loading frozen backbone ({spec['label']}): {spec['checkpoint']}", flush=True)
    extractor = LLMDetBackboneExtractor.from_pretrained(
        checkpoint=spec["checkpoint"], fallback_checkpoint=spec["fallback"], freeze=True, device=args.device
    )

    coco_ann, coco_img_dir = ensure_coco_val2017(data_root)
    eval_start = 750
    eval_end = 750 + args.coco_eval_samples
    needed = max(eval_end + args.coco_train_samples, 1150 + args.coco_train_samples)
    full_coco = CocoDetectionDataset(coco_ann, img_dir=coco_img_dir, max_samples=min(5000, needed), shuffle_seed=2026)

    disjoint_pool = list(range(0, min(eval_start, len(full_coco)))) + list(range(min(eval_end, len(full_coco)), len(full_coco)))
    disjoint_pool = disjoint_pool[: args.coco_train_samples]
    n_val = max(120, int(0.10 * len(disjoint_pool)))
    tr_indices = disjoint_pool[:-n_val]
    va_indices = disjoint_pool[-n_val:]

    set_seed(args.seed)
    mem_mlp = MemorylessLayerMLPDecoder(d_model=256, hidden_dim=64).to(args.device)
    set_seed(args.seed)
    cat_mlp = PlainConcatMLPDecoder(d_model=256, proj_dim=36, mlp_hidden=46, num_layers=6).to(args.device)
    set_seed(args.seed)
    neural_hmm = NeuralLatentHMMDecoder(d_model=256, hidden_dim=64).to(args.device)

    p_mem = int(sum(p.numel() for p in mem_mlp.parameters() if p.requires_grad))
    p_cat = int(sum(p.numel() for p in cat_mlp.parameters() if p.requires_grad))
    p_hmm = int(sum(p.numel() for p in neural_hmm.parameters() if p.requires_grad))
    print(
        f"\n[Parameter Parity Check]\n"
        f"  1. Memoryless-MLP (per-layer, 0 Markov) : {p_mem:,} params\n"
        f"  2. Concat-6L-MLP  (6-layer flat MLP)    : {p_cat:,} params\n"
        f"  3. Neural-HMM     (A_theta + Fwd-Bwd)   : {p_hmm:,} params\n",
        flush=True,
    )

    ckpt_mem = out_dir / "best_memoryless_mlp.pt"
    ckpt_cat = out_dir / "best_concat_6l_mlp.pt"
    ckpt_hmm = out_dir / "best_neural_hmm.pt"

    if (not args.force_retrain) and ckpt_mem.exists() and ckpt_cat.exists() and ckpt_hmm.exists():
        print("[Resume] Found existing trained checkpoints for all 3 models — loading directly to skip 2000-img re-caching!", flush=True)
        c_m = torch.load(ckpt_mem, map_location=args.device)
        c_c = torch.load(ckpt_cat, map_location=args.device)
        c_h = torch.load(ckpt_hmm, map_location=args.device)
        mem_mlp.load_state_dict(c_m["state_dict"])
        cat_mlp.load_state_dict(c_c["state_dict"])
        neural_hmm.load_state_dict(c_h["state_dict"])
        hist_mem = c_m.get("history", [])
        hist_cat = c_c.get("history", [])
        hist_hmm = c_h.get("history", [])
    else:
        print(f"[Cache] Disjoint COCO-80 pool: train={len(tr_indices)}, val={len(va_indices)}, heldout_eval={eval_start}..{eval_end}", flush=True)
        train_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, tr_indices), full_coco.class_names, args.top_k_queries, 2, args.device)
        val_cache = cache_neural_hmm_coco(extractor, Subset(full_coco, va_indices), full_coco.class_names, args.top_k_queries, 2, args.device)

        hist_mem = train_controlled_3state_model(
            "Memoryless-MLP", mem_mlp, train_cache, val_cache,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
            device=args.device, save_path=ckpt_mem,
        )
        hist_cat = train_controlled_3state_model(
            "Concat-6L-MLP", cat_mlp, train_cache, val_cache,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
            device=args.device, save_path=ckpt_cat,
        )
        hist_hmm = train_controlled_3state_model(
            "Neural-HMM", neural_hmm, train_cache, val_cache,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
            device=args.device, save_path=ckpt_hmm,
        )

        del train_cache, val_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    beta_mem = float(mem_mlp.get_cal_beta().item())
    beta_cat = float(cat_mlp.get_cal_beta().item())
    beta_hmm = float(neural_hmm.get_cal_beta().item())

    cat_pomdp = NeuralHMMPOMDPDetector(
        extractor=extractor,
        neural_hmm=cat_mlp,  # type: ignore[arg-type]
        device=args.device,
        enable_hflip=True,
        max_macro_rois=args.max_macro_rois,
        roi_frac=0.54,
        min_cluster_energy=0.45,
        belief_beta=beta_cat,
        adaptive_scale=True,
    )
    hmm_pomdp = NeuralHMMPOMDPDetector(
        extractor=extractor,
        neural_hmm=neural_hmm,
        device=args.device,
        enable_hflip=True,
        max_macro_rois=args.max_macro_rois,
        roi_frac=0.54,
        min_cluster_energy=0.45,
        belief_beta=beta_hmm,
        adaptive_scale=True,
    )

    benchmarks: dict[str, Any] = {}
    global_diag = {
        "memoryless_mlp": _new_diag_accumulator(),
        "concat_6l_mlp": _new_diag_accumulator(),
        "neural_hmm": _new_diag_accumulator(),
    }

    eval_suites: list[tuple[str, str, Dataset, list[str]]] = []
    coco_eval = Subset(full_coco, list(range(750, min(len(full_coco), 750 + args.coco_eval_samples))))
    eval_suites.append(("COCO-80", "COCO-80 (Paper Table 3)", coco_eval, full_coco.class_names))

    voc_ann = ensure_odinw_zip_dataset(data_root, "PascalVOC", PASCALVOC_ZIP_URL)
    voc_ds = CocoDetectionDataset(voc_ann, max_samples=args.voc_samples)
    eval_suites.append(("ODinW35 PascalVOC", "ODinW-PascalVOC (Paper Tab.14)", voc_ds, voc_ds.class_names))

    aq_ann = ensure_odinw_zip_dataset(data_root, "Aquarium", AQUARIUM_ZIP_URL)
    aq_ds = CocoDetectionDataset(aq_ann)
    eval_suites.append(("ODinW35 Aquarium", "ODinW-Aquarium (Paper Tab.14)", aq_ds, aq_ds.class_names))

    _, hh_val_ann = ensure_hardhatworkers_dataset(data_root / "odinw_hardhatworkers")
    hh_ds = CocoDetectionDataset(hh_val_ann, max_samples=args.hardhat_samples, class_names_override=HARDHAT_CLASSES)
    eval_suites.append(("ODinW35 HardHatWorkers", "ODinW-HardHat (Paper Tab.14)", hh_ds, HARDHAT_CLASSES))

    for short_tag, key_name, ds_obj, cnames in eval_suites:
        m, d_acc = eval_benchmark_markov_vs_mlp(
            short_tag, ds_obj, cnames, extractor, mem_mlp, cat_mlp, neural_hmm, cat_pomdp, hmm_pomdp, args.device
        )
        benchmarks[key_name] = m
        for mk in global_diag:
            _merge_diag(global_diag[mk], d_acc[mk])

    learned_A = torch.softmax(neural_hmm.log_A_raw.detach().cpu(), dim=-1).numpy()
    diag_summary = {mk: _summarize_diag(global_diag[mk]) for mk in global_diag}

    summary = {
        "experiment": "Controlled Markov Existence Ablation: ~43K Neural-HMM vs. ~43K Non-Markov 3-Class MLPs",
        "backbone": spec["checkpoint"],
        "coco_train_pool_size": len(disjoint_pool),
        "seed": args.seed,
        "models": {
            "memoryless_mlp": {"trainable_params": p_mem, "learned_cal_beta": round(beta_mem, 4), "history": hist_mem},
            "concat_6l_mlp": {"trainable_params": p_cat, "learned_cal_beta": round(beta_cat, 4), "history": hist_cat},
            "neural_hmm": {
                "trainable_params": p_hmm,
                "learned_cal_beta": round(beta_hmm, 4),
                "learned_transition_matrix": np.round(learned_A, 4).tolist(),
                "history": hist_hmm,
            },
        },
        "three_state_diagnostics": diag_summary,
        "benchmarks": benchmarks,
        "paper_mmg_c3_reference": PAPER_MMG_C3_REFERENCE,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }

    out_json = out_dir / "markov_vs_mlp_summary.json"
    out_png = out_dir / "markov_vs_mlp_ablation.png"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_markov_vs_mlp_figure(summary, out_png)

    print("\n================ TABLE 1: SAME-COMPUTE (1x) MARKOV vs. MATCHED 3-CLASS MLPs ================", flush=True)
    print(
        f"Params -> Memoryless-MLP: {p_mem:,} (beta={beta_mem:.3f}) | "
        f"Concat-6L-MLP: {p_cat:,} (beta={beta_cat:.3f}) | Neural-HMM: {p_hmm:,} (beta={beta_hmm:.3f})",
        flush=True,
    )
    print(f"{'Benchmark':<31} | {'Paper L6':>8} | {'Mem-MLP 1x':>13} | {'Concat-MLP 1x':>15} | {'Neural-HMM 1x':>15} | {'HMM - MLP':>9}", flush=True)
    print("-" * 108, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper_layer6"]["mAP50_95"]
        mm = res["memoryless_mlp_1x"]["mAP50_95"]
        cm = res["concat_6l_mlp_1x"]["mAP50_95"]
        hm = res["neural_hmm_1x"]["mAP50_95"]
        print(
            f"{dname:<31} | {p6:>8.2f} | {mm:>6.2f}({mm - p6:+.2f}) | "
            f"{cm:>7.2f} ({cm - p6:+.2f}) | {hm:>7.2f} ({hm - p6:+.2f}) | {hm - cm:>+9.2f}",
            flush=True,
        )

    print("\n================ TABLE 2: DOWNSTREAM 3-STATE COUPLED s1-POMDP + s2-WBF =====================", flush=True)
    print(f"{'Benchmark':<31} | {'Concat-MLP+POMDP':>17} | {'Neural-HMM+POMDP':>17} | {'AP_S@50 (MLP->HMM)':>19} | {'Views (M/H)':>11}", flush=True)
    print("-" * 108, flush=True)
    for dname, res in benchmarks.items():
        p6 = res["paper_layer6"]["mAP50_95"]
        cp = res["concat_6l_mlp_pomdp"]
        hp = res["neural_hmm_pomdp"]
        print(
            f"{dname:<31} | {cp['mAP50_95']:>8.2f} ({cp['mAP50_95'] - p6:+.2f}) | "
            f"{hp['mAP50_95']:>8.2f} ({hp['mAP50_95'] - p6:+.2f}) | "
            f"{cp['AP_Small_50']:>7.2f} -> {hp['AP_Small_50']:>7.2f}  | "
            f"{res['avg_views_concat_mlp']:>4.2f}/{res['avg_views_neural_hmm']:<4.2f}",
            flush=True,
        )

    print("\n================ TABLE 3: HELD-OUT GT 3-STATE SEPARATION & SPIKE REJECTION =================", flush=True)
    print(f"{'Model (~43K params)':<22} | {'GT-Obj P(s2)↑':>13} | {'GT-Amb P(s1)↑':>13} | {'GT-BG P(s2)↓':>12} | {'Obj/BG SNR↑':>11} | {'Late-Spike FP P(s2)↓':>20}", flush=True)
    print("-" * 108, flush=True)
    for m_label, m_key in (
        ("Memoryless-MLP", "memoryless_mlp"),
        ("Concat-6L-MLP", "concat_6l_mlp"),
        ("Neural-HMM (Ours)", "neural_hmm"),
    ):
        d = diag_summary[m_key]
        print(
            f"{m_label:<22} | {d['object_s2']:>13.4f} | {d['ambiguous_s1']:>13.4f} | "
            f"{d['background_s2']:>12.4f} | {d['obj_bg_s2_snr']:>10.2f}x | "
            f"{d['late_spike_fp_s2']:>13.4f} (n={d['late_spike_fp_count']})",
            flush=True,
        )
    print("=" * 108, flush=True)
    print("Learned Neural-HMM Transition Matrix A_theta:", np.round(learned_A, 3).tolist(), flush=True)
    print(f"[Saved] {out_json} & {out_png}", flush=True)


if __name__ == "__main__":
    main()
