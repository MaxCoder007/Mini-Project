"""Choose a YOLO damage confidence threshold using the validation split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolo" / "yolo_cardd_damage.pt",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "yolo_cardd_damages.yaml",
    )
    parser.add_argument("--thresholds", default="0.20,0.30,0.40,0.50,0.60")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "metrics" / "yolo_cardd_confidence_calibration.json",
    )
    args = parser.parse_args()

    if not args.weights.exists():
        parser.error(f"Model weights not found: {args.weights}")
    if not args.data.exists():
        parser.error(f"Dataset YAML not found: {args.data}")

    thresholds = [float(value) for value in args.thresholds.split(",")]
    if not thresholds or any(value <= 0 or value >= 1 for value in thresholds):
        parser.error("Confidence thresholds must be between 0 and 1")

    model = YOLO(str(args.weights))
    rows = []
    for threshold in thresholds:
        metrics = model.val(
            data=str(args.data.resolve()),
            split="val",
            imgsz=args.imgsz,
            device=args.device,
            workers=0,
            conf=threshold,
            plots=False,
            save=False,
            verbose=False,
        )
        row = {
            "confidence_threshold": threshold,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }
        rows.append(row)
        print(
            f"conf={threshold:.2f} precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} mAP50={row['map50']:.4f}"
        )

    # Favor precision while retaining meaningful validation recall; if no option
    # reaches 0.30 recall, select the most precise measured operating point.
    viable = [row for row in rows if row["recall"] >= 0.30]
    candidates = viable or rows
    selected = max(candidates, key=lambda row: (row["precision"], row["recall"]))
    report = {
        "weights": str(args.weights.resolve()),
        "dataset_yaml": str(args.data.resolve()),
        "split": "val",
        "image_size": args.imgsz,
        "selection_rule": "highest precision among thresholds with recall >= 0.30; otherwise highest precision",
        "recommended_confidence_threshold": selected["confidence_threshold"],
        "recommended_metrics": selected,
        "thresholds": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Recommended confidence threshold: {selected['confidence_threshold']:.2f}")
    print(f"Calibration report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
