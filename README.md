# Markov-Grounding-DINO (Hierarchical Markov Grounding)

A two-level Markov open-vocabulary detection & video perception framework built on frozen **LLMDet-Tiny** (compatible with **MM-Grounding-DINO Swin-T** via HuggingFace `transformers`).

## Architecture Overview

1. **Frozen Backbone (`src/backbone/llmdet_extractor.py`)**:
   - Wraps `iSEE-Laboratory/llmdet_tiny` (fallback: `openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det`).
   - Exposes all 6 decoder stages `(layer_boxes, layer_logits, layer_hidden_states, init_reference_points)`.

2. **Layer 1 — Route 3: Absorbing Markov Chain Decoder (`src/markov_decoder/`)**:
   - Models the 6 decoder layers per query as a 6-step absorbing Markov chain.
   - Extracts per-layer dynamics: box geometric jitter $\Delta b_i^{(l)} = 1 - \text{GIoU}(b_i^{(l)}, b_i^{(l-1)})$, semantic shift $D_{\mathrm{KL}}(p_i^{(l)} \| p_i^{(l-1)})$, entropy $H(p_i^{(l)})$, and log-area.
   - `MarkovAbsorptionGate` outputs per-layer absorption probability $a_i^{(l)}$ and principled **Markov Convergence Observability**:
     $$V_i = 1 - \prod_{l=1}^{6}(1 - a_i^{(l)}) \in (0, 1)$$
   - Trained with `AMCDecoderLoss` (PonderNet expected loss + geometric prior KL + observability calibration BCE) with **< 0.5M trainable parameters**.

3. **Layer 2 — Route 2: Visibility-Conditioned HMM + POMDP Active Router (`src/markov_temporal/`, `src/pomdp_router/`)**:
   - `VisibilityConditionedHMM` modulates observation likelihoods directly by $V_t$:
     $$P(O_t \mid S_t, V_t) = V_t \cdot P_{\text{det}}(O_t \mid S_t) + (1 - V_t) \cdot \frac{1}{2}$$
     smoothing through occlusions and explicitly outputting `"Unobservable"` when belief entropy $H(b_t)$ exceeds threshold.
   - `POMDPActiveRouter` chooses $a_t^* \in \{\text{Accept}, \text{Active Zoom-in}, \text{VLM Verify}\}$ maximizing $\lambda \cdot \text{EIG}(b_t, a; V_t, \text{area}_t) - c(a)$.

## Project Structure

```text
d:\MM-Grounding-DINO/
├── configs/
│   └── default.yaml
├── src/
│   ├── backbone/             # Frozen LLMDet-Tiny 6-layer trajectory extractor
│   ├── markov_decoder/       # Route 3: AMC-Decoder + PonderNet loss
│   ├── markov_temporal/      # Route 2: Visibility-Conditioned HMM + multi-track manager
│   ├── pomdp_router/         # Route 2: POMDP EIG active zoom-in & VLM router
│   ├── utils/                # Geometry, KL/entropy, YOLO dataset loader
│   └── pipeline.py           # Unified MarkovGroundingPipeline
├── scripts/
│   ├── step0_prevalidate_markov_dynamics.py
│   ├── phase1_train_amc_decoder.py
│   └── phase2_eval_video_hmm_pomdp.py
├── notebooks/
│   └── colab_t4_markov_grounding.ipynb
└── tests/
    └── test_markov_grounding.py
```

## Quickstart

```bash
# Run unit & end-to-end verification tests
pytest -v tests/test_markov_grounding.py

# Step 0: Zero-training 6-layer Markov dynamics pre-validation
python scripts/step0_prevalidate_markov_dynamics.py --config configs/default.yaml

# Phase 1: Train Route 3 AMC-Decoder on Colab T4
python scripts/phase1_train_amc_decoder.py --config configs/default.yaml

# Phase 2: Evaluate Route 2 HMM + POMDP on construction videos
python scripts/phase2_eval_video_hmm_pomdp.py --config configs/default.yaml
```
