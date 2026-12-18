"""Phase 2: Evaluate Route 3 + Route 2 (AMC-Decoder + HMM + POMDP) on Construction Videos.

Runs frame-by-frame inference across the 5 challenging construction videos and measures:
    - Temporal label flicker rate (Baseline single-frame vs. Visibility-Conditioned HMM)
    - Unobservable abstention rate under heavy occlusion
    - Active Zoom-in trigger rate (vs. brute-force 25-tile slicing)
    - VLM verification trigger rate
    - Mean latency per frame (ms)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.backbone.llmdet_extractor import LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder
from src.markov_temporal.visibility_hmm import MultiTrackHMMManager, VisibilityConditionedHMM
from src.pipeline import MarkovGroundingPipeline
from src.pomdp_router.router import POMDPActiveRouter
from src.utils.datasets import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Video HMM + POMDP evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--videos-dir", type=str, default=None)
    parser.add_argument("--amc-checkpoint", type=str, default=None, help="Optional Phase 1 AMC-Decoder checkpoint.")
    parser.add_argument("--frame-stride", type=int, default=5, help="Sample every N frames.")
    parser.add_argument("--max-frames-per-video", type=int, default=60)
    parser.add_argument("--output-dir", type=str, default="outputs/video_eval")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def compute_flicker_rate(label_sequences: list[list[str]]) -> float:
    flips = 0
    transitions = 0
    for seq in label_sequences:
        if len(seq) < 2:
            continue
        for a, b in zip(seq[:-1], seq[1:]):
            transitions += 1
            if a != b:
                flips += 1
    return float(flips / max(transitions, 1))


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    videos_dir = Path(args.videos_dir or cfg["data"]["videos_dir"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    if args.amc_checkpoint is not None and Path(args.amc_checkpoint).exists():
        ckpt = torch.load(args.amc_checkpoint, map_location=args.device)
        amc_decoder.load_state_dict(ckpt["amc_decoder_state_dict"])
        print(f"[Phase 2] Loaded trained AMC-Decoder weights from {args.amc_checkpoint}", flush=True)
    else:
        print(
            f"[Phase 2 WARNING] Checkpoint '{args.amc_checkpoint}' not found! "
            f"Running with untrained AMC-Decoder weights (run Phase 1 first for calibrated V_t).",
            flush=True,
        )

    t_cfg = cfg["markov_temporal"]
    hmm = VisibilityConditionedHMM(
        eps_10=float(t_cfg["eps_10"]),
        eps_01=float(t_cfg["eps_01"]),
        init_present_prior=float(t_cfg["init_present_prior"]),
        min_observability=float(t_cfg["min_observability"]),
        max_observability=float(t_cfg["max_observability"]),
        unobservable_entropy_threshold=float(t_cfg["unobservable_entropy_threshold"]),
    )
    hmm_manager = MultiTrackHMMManager(
        hmm=hmm,
        iou_threshold=float(t_cfg["track_iou_threshold"]),
        max_track_age=int(t_cfg["max_track_age"]),
    )

    p_cfg = cfg["pomdp_router"]
    router = POMDPActiveRouter(
        cost_accept=float(p_cfg["cost_accept"]),
        cost_zoom_in=float(p_cfg["cost_zoom_in"]),
        cost_vlm_verify=float(p_cfg["cost_vlm_verify"]),
        eig_weight=float(p_cfg["eig_weight"]),
        zoom_expected_observability=float(p_cfg["zoom_expected_observability"]),
        vlm_expected_observability=float(p_cfg["vlm_expected_observability"]),
        small_area_threshold=float(p_cfg["small_area_threshold"]),
        zoom_crop_scale=float(p_cfg["zoom_crop_scale"]),
        zoom_min_size_px=int(p_cfg["zoom_min_size_px"]),
    )

    pipeline = MarkovGroundingPipeline(
        extractor=extractor,
        amc_decoder=amc_decoder,
        hmm_manager=hmm_manager,
        router=router,
        device=args.device,
        score_threshold=0.22,
        focal_center_threshold=float(t_cfg.get("focal_center_threshold", 0.30)),
        focal_temperature=float(t_cfg.get("focal_temperature", 0.35)),
    )

    prompts = cfg["data"]["default_prompts"]
    video_paths = sorted(videos_dir.glob("*.mp4"))
    if not video_paths:
        raise FileNotFoundError(f"No .mp4 videos found in {videos_dir}")

    results: dict[str, dict[str, float | int]] = {}
    for vpath in video_paths:
        pipeline.reset_temporal_state()
        cap = cv2.VideoCapture(str(vpath))
        frame_idx = 0
        processed = 0
        latencies_ms: list[float] = []
        total_zoom = 0
        total_vlm = 0
        total_track_steps = 0
        unobs_steps = 0

        raw_sequences: dict[int, list[str]] = {}
        hmm_committed_sequences: dict[int, list[str]] = {}
        hmm_tristate_sequences: dict[int, list[str]] = {}

        pbar = tqdm(total=args.max_frames_per_video, desc=f"Evaluating {vpath.name}")
        while cap.isOpened() and processed < args.max_frames_per_video:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % args.frame_stride != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            t0 = time.perf_counter()
            res = pipeline.process_video_frame(pil_img, prompts, enable_active_zoom=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            total_zoom += res.zoom_triggers
            total_vlm += res.vlm_triggers
            for tr in res.tracks:
                total_track_steps += 1
                if tr.state_label == "Unobservable":
                    unobs_steps += 1
                else:
                    hmm_committed_sequences.setdefault(tr.track_id, []).append(tr.state_label)

                # Only record raw single-frame observation when track was actually observed this frame
                if tr.age_since_seen == 0:
                    raw_label = "Present" if tr.last_observation >= 0.5 else "Absent"
                    raw_sequences.setdefault(tr.track_id, []).append(raw_label)
                else:
                    # Single-frame baseline without temporal tracking drops unobserved occluded frames to Absent
                    raw_sequences.setdefault(tr.track_id, []).append("Absent")

                hmm_tristate_sequences.setdefault(tr.track_id, []).append(tr.state_label)

            processed += 1
            frame_idx += 1
            pbar.update(1)
        pbar.close()

        cap.release()
        raw_flicker = compute_flicker_rate(list(raw_sequences.values()))
        hmm_committed_flicker = compute_flicker_rate(list(hmm_committed_sequences.values()))
        hmm_tristate_flicker = compute_flicker_rate(list(hmm_tristate_sequences.values()))

        results[vpath.name] = {
            "frames_processed": processed,
            "avg_tracks_per_frame": round(float(total_track_steps / max(processed, 1)), 2),
            "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 1),
            "raw_flicker_rate": round(raw_flicker, 4),
            "hmm_committed_flicker_rate": round(hmm_committed_flicker, 4),
            "hmm_tristate_flicker_rate": round(hmm_tristate_flicker, 4),
            "unobservable_rate": round(float(unobs_steps / max(total_track_steps, 1)), 4),
            "zoom_trigger_rate": round(float(total_zoom / max(total_track_steps, 1)), 4),
            "vlm_trigger_rate": round(float(total_vlm / max(total_track_steps, 1)), 4),
            "total_track_steps": total_track_steps,
        }
        print(f"[Phase 2] {vpath.name}: {results[vpath.name]}")

    out_path = out_dir / "video_eval_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Phase 2] Saved video evaluation summary to {out_path}")


if __name__ == "__main__":
    main()
