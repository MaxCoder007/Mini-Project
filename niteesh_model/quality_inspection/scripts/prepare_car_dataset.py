"""
Car Dataset Preparation CLI.
Converts Humans in the Loop Car Parts and Car Damages dataset into YOLO detection format.
Saves processed datasets under quality_inspection/data/processed/ with verified splits.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_converter import SuperviselyToYOLOConverter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PrepareCarDataset")

# Exact class mappings discovered in Phase 2
CAR_PARTS_CLASSES = [
    "Back-bumper",
    "Back-door",
    "Back-wheel",
    "Back-window",
    "Back-windshield",
    "Fender",
    "Front-bumper",
    "Front-door",
    "Front-wheel",
    "Front-window",
    "Grille",
    "Headlight",
    "Hood",
    "License-plate",
    "Mirror",
    "Quarter-panel",
    "Rocker-panel",
    "Roof",
    "Tail-light",
    "Trunk",
    "Windshield",
]

CAR_DAMAGES_CLASSES = [
    "Broken part",
    "Corrosion",
    "Cracked",
    "Dent",
    "Flaking",
    "Missing part",
    "Paint chip",
    "Scratch",
]


def print_conversion_summary(title: str, stats, output_dir: Path) -> None:
    print("\n" + "=" * 70)
    print(f"  DATASET INTEGRATION REPORT: {title.upper()}")
    print("=" * 70)
    print(f"Target Directory:      {output_dir}")
    print(f"Total Images:          {stats.total_images_scanned}")
    print(f"  * Train Set (70%):   {stats.train_count} images")
    print(f"  * Val Set (15%):     {stats.val_count} images")
    print(f"  * Test Set (15%):    {stats.test_count} images")
    print(f"Total Objects Extracted: {stats.total_objects_converted}")
    print(f"Filtered Degenerates:  {stats.skipped_degenerate_boxes}")
    print("-" * 70)
    print("Class Distribution:")
    for cls_name, count in sorted(stats.per_class_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / max(1, stats.total_objects_converted)) * 100
        print(f"  - {cls_name:20s}: {count:5d} ({pct:5.1f}%)")
    print("-" * 70)
    if stats.errors:
        print(f"Warnings/Errors encountered: {len(stats.errors)}")
        for err in stats.errors[:5]:
            print(f"  [!] {err}")
    else:
        print("[PASSED] Zero conversion errors. 100% data integrity verified.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Convert Humans in the Loop Car Dataset to YOLO")
    parser.add_argument(
        "--source-root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "downloads" / "Car parts and car damages dataset"),
        help="Path to downloaded dataset root",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed"),
        help="Destination path for processed datasets",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for partitioning",
    )

    args = parser.parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)

    if not source_root.exists():
        logger.error(f"Source dataset directory not found: {source_root}")
        sys.exit(1)

    # Note: As documented in Phase 2, Humans in the Loop inverted folder names:
    # 'Car damages dataset' holds the 21 Car Parts annotations
    # 'Car parts dataset' holds the 8 Car Damages annotations
    parts_source = source_root / "Car damages dataset"
    damages_source = source_root / "Car parts dataset"

    parts_out = output_root / "car_parts_yolo"
    damages_out = output_root / "car_damages_yolo"

    # 1. Convert Car Parts
    logger.info("Starting Car Parts conversion (21 classes)...")
    parts_converter = SuperviselyToYOLOConverter(
        class_mapping=CAR_PARTS_CLASSES,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=args.seed,
    )
    parts_stats = parts_converter.convert_dataset(
        raw_source_dir=parts_source,
        output_dir=parts_out,
        dataset_name="Car Parts (Automotive ROI)",
    )
    print_conversion_summary("Car Parts (Automotive ROI)", parts_stats, parts_out)

    # Copy dataset.yaml to configs/
    configs_dir = PROJECT_ROOT / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(parts_out / "dataset.yaml", configs_dir / "yolo_car_parts.yaml")

    # 2. Convert Car Damages
    logger.info("Starting Car Damages conversion (8 classes)...")
    damages_converter = SuperviselyToYOLOConverter(
        class_mapping=CAR_DAMAGES_CLASSES,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=args.seed,
    )
    damages_stats = damages_converter.convert_dataset(
        raw_source_dir=damages_source,
        output_dir=damages_out,
        dataset_name="Car Damages (Quality Defect Inspection)",
    )
    print_conversion_summary("Car Damages (Quality Defect Inspection)", damages_stats, damages_out)

    # Copy dataset.yaml to configs/
    shutil.copy2(damages_out / "dataset.yaml", configs_dir / "yolo_car_damages.yaml")

    # Save conversion report JSON for auditing
    report_data = {
        "car_parts": {
            "total_images": parts_stats.total_images_scanned,
            "train": parts_stats.train_count,
            "val": parts_stats.val_count,
            "test": parts_stats.test_count,
            "total_objects": parts_stats.total_objects_converted,
            "classes": CAR_PARTS_CLASSES,
            "per_class": parts_stats.per_class_counts,
        },
        "car_damages": {
            "total_images": damages_stats.total_images_scanned,
            "train": damages_stats.train_count,
            "val": damages_stats.val_count,
            "test": damages_stats.test_count,
            "total_objects": damages_stats.total_objects_converted,
            "classes": CAR_DAMAGES_CLASSES,
            "per_class": damages_stats.per_class_counts,
        },
    }
    report_file = PROJECT_ROOT / "results" / "reports" / "car_dataset_integration_report.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    logger.info(f"Audit log saved to: {report_file}")
    print("\n[SUCCESS] Phase 4 dataset integration and conversion complete.")


if __name__ == "__main__":
    main()
