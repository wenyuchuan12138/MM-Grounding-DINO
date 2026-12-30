"""Unit & integration tests for Scheme 2: 0-Parameter Geometry-Gated Visual Prototype Adaptation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_geometry_gated_prototype import eval_benchmark_gg_tda, save_gg_tda_figure
from src.backbone.llmdet_extractor import DecoderTrajectory
from src.prototype_adapt import GGTDAConfig, GeometryGatedPrototypeAdapter


def test_class_consistent_duplicate_suppression_preserves_cooccurring_classes() -> None:
    """Overlapping boxes of DIFFERENT classes (e.g. person + handbag at IoU=0.88) must suffer 0 duplicate penalty."""
    adapter = GeometryGatedPrototypeAdapter(num_classes=2)
    L, Q, D = 6, 12, 256
    boxes = torch.full((L, Q, 4), 0.15)
    boxes[..., 2:] = 0.08
    hidden = torch.randn(1, Q, D).repeat(L, 1, 1)  # perfectly converged across layers
    probs = torch.full((Q, 2), 0.01)

    # Query 0: strong Class 0 ('person', 0.80) at (0.50, 0.50, 0.20, 0.20)
    # Query 1: Class 1 ('handbag', 0.42) at the EXACT SAME location -> IoU = 1.0, different class!
    # Query 2: duplicate Class 0 ('person', 0.35) at the EXACT SAME location -> IoU = 1.0, same class!
    for q in (0, 1, 2):
        boxes[:, q] = torch.tensor([0.50, 0.50, 0.20, 0.20])
    probs[0] = torch.tensor([0.80, 0.01])
    probs[1] = torch.tensor([0.01, 0.42])
    probs[2] = torch.tensor([0.35, 0.01])

    _, G, _ = adapter.compute_physical_gate(boxes, hidden, probs)
    assert float(G[0, 0].item()) > 0.99, "Winner must have full 1.0 gate"
    assert float(G[1, 1].item()) > 0.99, f"Co-occurring different class must NOT be suppressed, got {G[1, 1]:.4f}"
    assert float(G[2, 0].item()) < 0.65, f"Same-class duplicate must be suppressed, got {G[2, 0]:.4f}"


def test_geometric_gate_blocks_false_positive_cache_poisoning_and_rescues_missed_instance() -> None:
    """Unstable high-score background spike must be blocked from cache, while converged dim instance is positively rescued."""
    cfg = GGTDAConfig()
    adapter = GeometryGatedPrototypeAdapter(num_classes=2, config=cfg)
    L, Q, D = 6, 30, 256
    torch.manual_seed(123)

    bg_bias = torch.randn(D) * 5.0
    fish_dir = F.normalize(torch.randn(D), dim=-1) * 10.0
    fp_dir = F.normalize(torch.randn(D), dim=-1) * 10.0

    boxes = torch.rand(L, Q, 4) * 0.7 + 0.15
    boxes[..., 2:] = 0.08
    hidden = bg_bias + torch.randn(L, Q, D) * 1.5
    probs = torch.full((Q, 2), 0.01)

    # Query 0: Clean converged anchor of Class 0 (score 0.58, fixed box & hidden across L4..6)
    boxes[:, 0] = torch.tensor([0.25, 0.30, 0.10, 0.10])
    hidden[:, 0] = bg_bias + fish_dir
    probs[0] = torch.tensor([0.58, 0.02])

    # Query 1: Dim domain-shifted true instance of Class 0 at separate location (score 0.14, converged box & fish_dir!)
    boxes[:, 1] = torch.tensor([0.75, 0.70, 0.10, 0.10])
    hidden[:, 1] = bg_bias + 0.92 * fish_dir + torch.randn(D) * 0.4
    probs[1] = torch.tensor([0.14, 0.02])

    # Query 2: Wildly jumping Layer-6 false-positive hallucination on Class 1 (score 0.52, huge box & hidden jump!)
    boxes[:5, 2] = torch.tensor([0.15, 0.80, 0.08, 0.08])
    boxes[5, 2] = torch.tensor([0.85, 0.15, 0.22, 0.22])
    hidden[5, 2] = bg_bias + fp_dir
    probs[2] = torch.tensor([0.02, 0.52])

    cal_probs, diag = adapter.adapt_single_image(boxes, hidden, probs, mode="gg_proto_stream")
    assert len(adapter.pos_cache[0]) == 1, "Clean anchor (Query 0) must enter Class 0 cache"
    assert len(adapter.pos_cache[1]) == 0, "Jumping false-positive (Query 2) must be blocked from Class 1 cache!"
    assert diag.anchors_blocked_by_geometry == 1

    # Positive rescue: dim converged fish (Query 1) must INCREASE above raw 0.14!
    assert float(cal_probs[1, 0].item()) > float(probs[1, 0].item()) + 0.04, (
        f"Expected positive prototype rescue > 0.18, got {cal_probs[1, 0]:.4f} vs raw {probs[1, 0]:.4f}"
    )
    # Jumping false-positive (Query 2) must DECREASE below raw 0.52!
    assert float(cal_probs[2, 1].item()) < float(probs[2, 1].item()) - 0.05


def test_end_to_end_benchmark_runner_and_figure_generation() -> None:
    class _DummyExtractor:
        def __init__(self) -> None:
            self.processor = SimpleNamespace(tokenizer=None)

        def prepare_inputs(self, images, labels, device="cpu"):
            n = len(images) if isinstance(images, list) else 1
            return {"pixel_values": torch.zeros(n, 3, 64, 64), "input_ids": torch.ones(n, 10, dtype=torch.long)}

        def __call__(self, pixel_values, input_ids, **kwargs):
            n = pixel_values.shape[0]
            lg = torch.randn(n, 6, 20, 10)
            lg[:, :, :, 8:] = float("-inf")
            mk = torch.ones(n, 10, dtype=torch.bool)
            mk[:, 8:] = False
            bx = torch.rand(n, 6, 20, 4).clamp(0.15, 0.85)
            hd = torch.randn(n, 6, 20, 256)
            return DecoderTrajectory(lg, bx, hd, bx[:, 0], mk)

        def aggregate_phrase_scores(self, layer_logits, input_ids, tokenizer, text_labels):
            return torch.sigmoid(torch.nan_to_num(layer_logits[:, : len(text_labels)], neginf=-20.0))

    dummy_ds = [
        SimpleNamespace(
            image=Image.new("RGB", (100, 100), (120, 120, 120)),
            boxes_cxcywh=torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32),
            class_ids=torch.tensor([0], dtype=torch.long),
        ),
        SimpleNamespace(
            image=Image.new("RGB", (100, 100), (80, 110, 140)),
            boxes_cxcywh=torch.tensor([[0.3, 0.4, 0.15, 0.15]], dtype=torch.float32),
            class_ids=torch.tensor([1], dtype=torch.long),
        ),
    ]
    metrics, d = eval_benchmark_gg_tda("Dummy", dummy_ds, ["cat", "dog"], _DummyExtractor(), GGTDAConfig(), "cpu")  # type: ignore[arg-type]
    assert set(metrics.keys()) == {"paper", "vanilla_tda", "geo_gate_only", "gg_proto_single", "gg_proto_stream"}
    assert d["ggtda_overhead_ms_per_img"] >= 0.0
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "gg_tda.png"
        save_gg_tda_figure({"benchmarks": {"Dummy (Test)": metrics}}, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000
