"""
Industrial Dataset Converter: Supervisely Polygon Annotations to YOLO Format.
Converts Humans in the Loop automotive parts and damages annotations into
standardized YOLO detection format with deterministic train/val/test partitioning.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DatasetConverter")


@dataclass
class ConversionStats:
    """Statistics recorded during dataset conversion."""
    total_images_scanned: int = 0
    total_annotations_converted: int = 0
    train_count: int = 0
    val_count: int = 0
    test_count: int = 0
    total_objects_converted: int = 0
    skipped_degenerate_boxes: int = 0
    per_class_counts: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class SuperviselyToYOLOConverter:
    """
    Transforms Supervisely polygon annotations to YOLO bounding box format.
    Preserves original images untouched, generating a clean output hierarchy:
      output_dir/
        images/train/
        images/val/
        images/test/
        labels/train/
        labels/val/
        labels/test/
        dataset.yaml
    """

    def __init__(
        self,
        class_mapping: List[str],
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):
        self.class_mapping = class_mapping
        self.class_to_id = {cls_name: idx for idx, cls_name in enumerate(class_mapping)}
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-4, "Split ratios must sum to 1.0"

    @staticmethod
    def polygon_to_bbox(
        exterior_points: List[List[float]],
        image_width: int,
        image_height: int,
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Convert polygon exterior points [[x, y], ...] to normalized YOLO box [x_center, y_center, w, h].
        Returns None if polygon is degenerate or outside image boundary.
        """
        if len(exterior_points) < 3:
            return None

        xs = [pt[0] for pt in exterior_points]
        ys = [pt[1] for pt in exterior_points]

        x_min = max(0.0, min(xs))
        x_max = min(float(image_width), max(xs))
        y_min = max(0.0, min(ys))
        y_max = min(float(image_height), max(ys))

        box_w = x_max - x_min
        box_h = y_max - y_min

        # Filter boxes smaller than 1 pixel
        if box_w <= 1.0 or box_h <= 1.0:
            return None

        # Normalized center coordinates and dimensions
        x_center = (x_min + box_w / 2.0) / image_width
        y_center = (y_min + box_h / 2.0) / image_height
        norm_w = box_w / image_width
        norm_h = box_h / image_height

        # Clamp to [0.0, 1.0] for numerical safety
        x_center = min(max(0.0, x_center), 1.0)
        y_center = min(max(0.0, y_center), 1.0)
        norm_w = min(max(1e-4, norm_w), 1.0)
        norm_h = min(max(1e-4, norm_h), 1.0)

        return (x_center, y_center, norm_w, norm_h)

    def convert_dataset(
        self,
        raw_source_dir: str | Path,
        output_dir: str | Path,
        dataset_name: str = "car_dataset",
    ) -> ConversionStats:
        """
        Process raw Supervisely source folder (containing File1/img and File1/ann)
        and write structured YOLO dataset to output_dir.
        """
        source_path = Path(raw_source_dir).resolve()
        out_path = Path(output_dir).resolve()

        file1_dir = source_path / "File1" if (source_path / "File1").exists() else source_path
        img_dir = file1_dir / "img"
        ann_dir = file1_dir / "ann"

        if not img_dir.exists() or not ann_dir.exists():
            raise FileNotFoundError(f"Missing required 'img' or 'ann' folder in {file1_dir}")

        stats = ConversionStats()
        stats.per_class_counts = {c: 0 for c in self.class_mapping}

        # 1. Gather all paired image/annotation samples
        all_ann_files = sorted(list(ann_dir.glob("*.json")))
        valid_samples: List[Tuple[Path, Path]] = []

        for ann_file in all_ann_files:
            # Annotation filename is e.g. 'Car damages 100.png.json'
            # Corresponding image is 'Car damages 100.png'
            img_stem = ann_file.name[:-5]  # remove '.json'
            img_path = img_dir / img_stem
            if not img_path.exists():
                stats.errors.append(f"Missing image for annotation: {ann_file.name}")
                continue
            valid_samples.append((img_path, ann_file))

        stats.total_images_scanned = len(valid_samples)
        logger.info(f"Discovered {len(valid_samples)} paired image-annotation samples in {source_path.name}")

        # 2. Deterministic Train / Val / Test Partitioning
        rng = np.random.RandomState(self.random_seed)
        shuffled_indices = rng.permutation(len(valid_samples))

        n_total = len(valid_samples)
        n_train = int(round(n_total * self.train_ratio))
        n_val = int(round(n_total * self.val_ratio))
        # Ensure exact count for test
        n_test = n_total - n_train - n_val

        train_indices = set(shuffled_indices[:n_train])
        val_indices = set(shuffled_indices[n_train : n_train + n_val])
        test_indices = set(shuffled_indices[n_train + n_val :])

        stats.train_count = len(train_indices)
        stats.val_count = len(val_indices)
        stats.test_count = len(test_indices)

        # 3. Create target directory structure
        splits = ["train", "val", "test"]
        for s in splits:
            (out_path / "images" / s).mkdir(parents=True, exist_ok=True)
            (out_path / "labels" / s).mkdir(parents=True, exist_ok=True)

        # 4. Convert and copy samples
        logger.info(f"Generating YOLO dataset in {out_path} (Train: {stats.train_count}, Val: {stats.val_count}, Test: {stats.test_count})...")

        for idx, (img_path, ann_path) in enumerate(valid_samples):
            if idx in train_indices:
                split = "train"
            elif idx in val_indices:
                split = "val"
            else:
                split = "test"

            # Parse Supervisely JSON
            with open(ann_path, "r", encoding="utf-8") as f:
                ann_data = json.load(f)

            img_w = ann_data["size"]["width"]
            img_h = ann_data["size"]["height"]

            yolo_lines: List[str] = []

            for obj in ann_data.get("objects", []):
                cls_title = obj.get("classTitle")
                if cls_title not in self.class_to_id:
                    continue

                cls_id = self.class_to_id[cls_title]
                exterior = obj.get("points", {}).get("exterior", [])
                bbox = self.polygon_to_bbox(exterior, img_w, img_h)

                if bbox is None:
                    stats.skipped_degenerate_boxes += 1
                    continue

                xc, yc, bw, bh = bbox
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                stats.per_class_counts[cls_title] += 1
                stats.total_objects_converted += 1

            # Destination paths
            dest_img = out_path / "images" / split / img_path.name
            dest_lbl = out_path / "labels" / split / f"{img_path.stem}.txt"

            # Copy image file without modifying source
            if not dest_img.exists():
                shutil.copy2(img_path, dest_img)

            # Write YOLO label file
            with open(dest_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n" if yolo_lines else "")

            stats.total_annotations_converted += 1

        # 5. Write dataset.yaml configuration file
        yaml_content = self._generate_yaml_content(out_path, dataset_name)
        yaml_path = out_path / "dataset.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

        logger.info(f"Dataset conversion complete. Saved to: {out_path}")
        logger.info(f"dataset.yaml generated at: {yaml_path}")
        return stats

    def _generate_yaml_content(self, out_path: Path, dataset_name: str) -> str:
        """Construct YOLO dataset YAML specification."""
        names_dict = {idx: name for idx, name in enumerate(self.class_mapping)}
        names_yaml_lines = [f"  {idx}: \"{name}\"" for idx, name in names_dict.items()]

        content = f"""# YOLO Dataset Specification: {dataset_name}
# Generated deterministically by SuperviselyToYOLOConverter (Seed: {self.random_seed})

path: "{out_path.as_posix()}"
train: images/train
val: images/val
test: images/test

names:
{chr(10).join(names_yaml_lines)}
"""
        return content
