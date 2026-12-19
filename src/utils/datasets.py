"""YOLO and COCO/ODinW dataset loaders for construction-ppe and HardHatWorkers benchmarks."""

from __future__ import annotations

import json
import random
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


def resolve_odinw_split_annotation(dataset_root: str | Path, split: str = "valid") -> Path:
    """Locate ODinW COCO annotation JSON (preferring annotations_without_background.json)."""
    root = Path(dataset_root)
    split_aliases = [split]
    if split == "val":
        split_aliases.append("valid")
    elif split == "valid":
        split_aliases.append("val")

    preferred_names = [
        "annotations_without_background.json",
        "_annotations.coco.json",
        "annotations.json",
    ]
    for sp in split_aliases:
        for fname in preferred_names:
            direct_candidates = [
                root / sp / fname,
                root / "raw" / sp / fname,
                root / "HardHatWorkers" / "raw" / sp / fname,
                root / "HardHatWorkers" / sp / fname,
            ]
            for cand in direct_candidates:
                if cand.is_file():
                    return cand
            matches = sorted(p for p in root.rglob(fname) if p.parent.name == sp)
            if matches:
                return matches[0]

    raise FileNotFoundError(
        f"Could not find ODinW COCO annotation JSON for split='{split}' under {root}"
    )


class CocoDetectionDataset(Dataset):
    """Loads COCO / ODinW35 JSON detection datasets (e.g. HardHatWorkers)."""

    IGNORED_SUPERCATEGORIES = {"workers", "background", "none_bg"}

    def __init__(
        self,
        ann_file: str | Path,
        img_dir: str | Path | None = None,
        max_samples: int | None = None,
        shuffle_seed: int | None = None,
        class_names_override: list[str] | None = None,
    ) -> None:
        self.ann_path = Path(ann_file)
        if not self.ann_path.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {self.ann_path}")
        self.img_dir = Path(img_dir) if img_dir is not None else self.ann_path.parent

        with open(self.ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        raw_cats = coco.get("categories", [])
        # Strip Roboflow dummy root super-category (id=0, name='workers') if present
        filtered_cats = [
            c
            for c in raw_cats
            if not (int(c.get("id", -1)) == 0 and str(c.get("name", "")).lower() in self.IGNORED_SUPERCATEGORIES)
            and str(c.get("name", "")).lower() != "background"
        ]
        if not filtered_cats:
            filtered_cats = raw_cats

        if class_names_override is not None:
            name_to_idx = {name.lower(): idx for idx, name in enumerate(class_names_override)}
            self.class_names = list(class_names_override)
            self.cat_id_to_idx: dict[int, int] = {}
            for c in filtered_cats:
                cname = str(c["name"]).strip().lower()
                if cname in name_to_idx:
                    self.cat_id_to_idx[int(c["id"])] = name_to_idx[cname]
        else:
            filtered_cats = sorted(filtered_cats, key=lambda c: int(c["id"]))
            self.class_names = [str(c["name"]).strip() for c in filtered_cats]
            self.cat_id_to_idx = {int(c["id"]): idx for idx, c in enumerate(filtered_cats)}

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if int(ann.get("iscrowd", 0)) == 1:
                continue
            cid = int(ann["category_id"])
            if cid not in self.cat_id_to_idx:
                continue
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        images_info = sorted(coco.get("images", []), key=lambda im: int(im["id"]))
        if shuffle_seed is not None and max_samples is not None and len(images_info) > max_samples:
            rng = random.Random(shuffle_seed)
            images_info = list(images_info)
            rng.shuffle(images_info)
            images_info = images_info[:max_samples]
        elif max_samples is not None:
            images_info = images_info[:max_samples]

        self.images_info = images_info
        self.anns_by_img = anns_by_img

    def __len__(self) -> int:
        return len(self.images_info)

    def _resolve_image_path(self, file_name: str) -> Path:
        candidates = [
            self.img_dir / file_name,
            self.ann_path.parent / file_name,
            self.img_dir / Path(file_name).name,
            self.ann_path.parent.parent / file_name,
        ]
        for p in candidates:
            if p.is_file():
                return p
        raise FileNotFoundError(f"Image '{file_name}' not found near {self.img_dir}")

    def __getitem__(self, idx: int) -> DetectionSample:
        im = self.images_info[idx]
        img_id = int(im["id"])
        img_path = self._resolve_image_path(str(im["file_name"]))
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        boxes: list[list[float]] = []
        class_ids: list[int] = []
        for ann in self.anns_by_img.get(img_id, []):
            bx, by, bw, bh = map(float, ann["bbox"])
            x1 = max(0.0, min(bx, float(w)))
            y1 = max(0.0, min(by, float(h)))
            x2 = max(x1, min(bx + bw, float(w)))
            y2 = max(y1, min(by + bh, float(h)))
            if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
                continue
            cx = 0.5 * (x1 + x2) / float(w)
            cy = 0.5 * (y1 + y2) / float(h)
            nw = (x2 - x1) / float(w)
            nh = (y2 - y1) / float(h)
            boxes.append([cx, cy, nw, nh])
            class_ids.append(self.cat_id_to_idx[int(ann["category_id"])])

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


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
