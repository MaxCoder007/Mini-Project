"""Convert the downloaded CarDD COCO annotations into Ultralytics YOLO format."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = (
    PROJECT_ROOT
    / "new dataset"
    / "cardd"
    / "CarDD_release"
    / "CarDD_release"
    / "CarDD_COCO"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "cardd_yolo"
SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true", help="Continue conversion in an existing partial output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing converted output directory")
    args = parser.parse_args()

    if args.output.exists():
        if args.overwrite:
            shutil.rmtree(args.output)
        elif not args.resume:
            parser.error(f"Output already exists: {args.output}; pass --resume or --overwrite")

    names_by_id: dict[int, str] = {}
    for split, source_split in SPLITS.items():
        annotation_path = args.source / "annotations" / f"instances_{source_split}.json"
        image_root = args.source / source_split
        if not annotation_path.exists() or not image_root.exists():
            parser.error(f"Missing CarDD split files for {split}: {annotation_path} / {image_root}")

        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        categories = sorted(coco["categories"], key=lambda category: category["id"])
        current_names = {int(category["id"]): str(category["name"]).replace(" ", "_") for category in categories}
        if not names_by_id:
            names_by_id = current_names
        elif current_names != names_by_id:
            parser.error(f"CarDD category IDs differ in {split} annotations")

        annotations_by_image: dict[int, list[dict]] = {}
        for annotation in coco["annotations"]:
            if annotation.get("iscrowd", 0):
                continue
            annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

        image_dir = args.output / "images" / split
        label_dir = args.output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        class_id_by_coco_id = {category_id: index for index, category_id in enumerate(names_by_id)}
        counts: Counter[str] = Counter()

        for image_info in coco["images"]:
            filename = Path(image_info["file_name"]).name
            source_image = image_root / filename
            if not source_image.exists():
                parser.error(f"Image referenced in annotations is missing: {source_image}")
            link_or_copy(source_image, image_dir / filename)

            width = float(image_info["width"])
            height = float(image_info["height"])
            lines = []
            for annotation in annotations_by_image.get(int(image_info["id"]), []):
                category_id = int(annotation["category_id"])
                x, y, box_width, box_height = map(float, annotation["bbox"])
                x1 = max(0.0, min(x, width))
                y1 = max(0.0, min(y, height))
                x2 = max(x1, min(x + box_width, width))
                y2 = max(y1, min(y + box_height, height))
                if x2 <= x1 or y2 <= y1:
                    continue
                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height
                normalized_width = (x2 - x1) / width
                normalized_height = (y2 - y1) / height
                class_index = class_id_by_coco_id[category_id]
                lines.append(
                    f"{class_index} {center_x:.6f} {center_y:.6f} "
                    f"{normalized_width:.6f} {normalized_height:.6f}"
                )
                counts[names_by_id[category_id]] += 1
            (label_dir / f"{Path(filename).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        print(f"{split}: {len(coco['images'])} images, {sum(counts.values())} boxes, {dict(counts)}")

    dataset_yaml = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": [names_by_id[category_id] for category_id in names_by_id],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    print(f"Wrote YOLO dataset config: {args.output / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
