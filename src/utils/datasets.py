"""YOLO-format dataset loader for construction-ppe and far_ppe_4class datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DetectionSample:
    image_path: Path
    image: Image.Image
    boxes_cxcywh: torch.Tensor  # (N, 4) normalized in [0, 1]
    class_ids: torch.Tensor     # (N,) int64
    class_names: list[str]
    image_size: tuple[int, int]  # (width, height)


DEFAULT_CONSTRUCTION_PPE_NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "person",
    "no helmet",
    "no goggle",
    "no gloves",
    "no boots",
    "forklift",
    "no vest",
]


class YoloDetectionDataset(Dataset):
    """Loads YOLO-format detection datasets (e.g., construction-ppe, far_ppe_4class)."""

    def __init__(
        self,
        dataset_root: str | Path,
        split: str = "val",
        yaml_name: str | None = None,
        max_samples: int | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.root = Path(dataset_root)
        self.split = split

        # Locate dataset yaml (optional if class_names provided or default construction-ppe)
        if yaml_name is not None:
            yaml_path = self.root / yaml_name
        else:
            candidates = [
                self.root / "data.yaml",
                self.root / "construction-ppe.yaml",
                self.root / "far_ppe.yaml",
            ]
            yaml_path = next((p for p in candidates if p.exists()), None)

        if yaml_path is not None and yaml_path.exists():
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            names_raw = cfg.get("names", {})
            if isinstance(names_raw, dict):
                self.id_to_name = {int(k): str(v) for k, v in names_raw.items()}
            elif isinstance(names_raw, list):
                self.id_to_name = {i: str(v) for i, v in enumerate(names_raw)}
            else:
                raise ValueError(f"Unsupported names format in {yaml_path}")
            self.class_names = [self.id_to_name[i] for i in sorted(self.id_to_name.keys())]
        else:
            fallback_names = class_names if class_names is not None else DEFAULT_CONSTRUCTION_PPE_NAMES
            self.id_to_name = {i: str(v) for i, v in enumerate(fallback_names)}
            self.class_names = list(fallback_names)

        img_dir = self.root / "images" / split
        lbl_dir = self.root / "labels" / split
        if not img_dir.exists():
            raise FileNotFoundError(f"Split image directory not found: {img_dir}")

        image_paths = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_samples is not None:
            image_paths = image_paths[:max_samples]

        self.image_paths = image_paths
        self.lbl_dir = lbl_dir

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> DetectionSample:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        boxes: list[list[float]] = []
        class_ids: list[int] = []
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    boxes.append([cx, cy, bw, bh])
                    class_ids.append(cid)

        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        cls_t = torch.tensor(class_ids, dtype=torch.long) if class_ids else torch.zeros((0,), dtype=torch.long)

        return DetectionSample(
            image_path=img_path,
            image=image,
            boxes_cxcywh=boxes_t,
            class_ids=cls_t,
            class_names=self.class_names,
            image_size=(w, h),
        )


def collate_detection_samples(batch: list[DetectionSample]) -> list[DetectionSample]:
    """Identity collate returning list of DetectionSample for variable-size PIL images."""
    return batch


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
