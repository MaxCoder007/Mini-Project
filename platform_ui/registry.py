"""
Dynamic Model Registry for the Multi-Role Smart Factory Agentic UI.
Manages built-in specialist models, catalog models (e.g., water_bottle),
and custom user-registered .pt checkpoints.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ultralytics import YOLO

logger = logging.getLogger("platform_ui.registry")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelSpec:
    model_id: str
    name: str
    role: str
    kind: str  # "yolo" | "patchcore"
    model_path: str
    description: str
    classes: List[str] = field(default_factory=list)
    negative_classes: List[str] = field(default_factory=list)
    class_filter: List[str] = field(default_factory=list)  # empty = all classes
    conf_threshold: float = 0.25
    imgsz: int = 640
    in_workspace: bool = False
    enabled: bool = True
    is_custom: bool = False
    counting_enabled: bool = False
    line_orientation: str = "auto"  # "auto" | "horizontal" | "vertical"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["exists"] = Path(self.model_path).exists()
        return d


class ModelRegistry:
    """Thread-safe catalog + active workspace manager with lazy model loading."""

    def __init__(self):
        self._lock = threading.Lock()
        self._catalog: Dict[str, ModelSpec] = {}
        self._loaded_models: Dict[str, Any] = {}
        self._model_locks: Dict[str, threading.Lock] = {}
        self._register_builtin_models()

    def get_model_lock(self, model_id: str) -> threading.Lock:
        with self._lock:
            if model_id not in self._model_locks:
                self._model_locks[model_id] = threading.Lock()
            return self._model_locks[model_id]

    def _register_builtin_models(self) -> None:
        builtins = [
            ModelSpec(
                model_id="ppe_safety",
                name="PPE Safety Compliance",
                role="Safety Officer",
                kind="yolo",
                model_path=str(WORKSPACE_ROOT / "Dhanush_model" / "model" / "best.pt"),
                description="Detects workers and PPE compliance (helmet, vest, gloves, goggles, boots) and flags missing PPE.",
                classes=[
                    "helmet", "gloves", "vest", "boots", "goggles",
                    "none", "Person", "no_helmet", "no_goggle", "no_gloves", "no_boots",
                ],
                negative_classes=["no_helmet", "no_goggle", "no_gloves", "no_boots"],
                conf_threshold=0.25,
                imgsz=640,
                in_workspace=True,
                enabled=True,
            ),
            ModelSpec(
                model_id="fire_smoke",
                name="Fire & Smoke Hazard",
                role="Safety Officer",
                kind="yolo",
                model_path=str(WORKSPACE_ROOT / "factory-fire-smoke-detection" / "models" / "best.pt"),
                description="Detects industrial flames and smoke plumes in factory camera feeds.",
                classes=["smoke", "fire"],
                negative_classes=["fire", "smoke"],
                conf_threshold=0.25,
                imgsz=640,
                in_workspace=True,
                enabled=True,
            ),
            ModelSpec(
                model_id="water_bottle",
                name="Water Bottle Cap Inspector",
                role="Quality Inspector",
                kind="yolo",
                model_path=str(WORKSPACE_ROOT / "water_bottle" / "bottle_cap_best.pt"),
                description="Inspects water bottles on packaging lines for Capped vs UnCapped bottle defects.",
                classes=["Capped bottle", "UnCapped bottle"],
                negative_classes=["UnCapped bottle"],
                conf_threshold=0.25,
                imgsz=640,
                in_workspace=False,
                enabled=True,
                counting_enabled=True,
                line_orientation="auto",
            ),
            ModelSpec(
                model_id="quality_bracket",
                name="Bracket Surface Anomaly",
                role="Quality Inspector",
                kind="patchcore",
                model_path=str(
                    WORKSPACE_ROOT
                    / "niteesh_model"
                    / "quality_inspection"
                    / "models"
                    / "patchcore"
                    / "patchcore_checkpoint.pt"
                ),
                description="Unsupervised PatchCore visual anomaly detection (PASS / REVIEW / FAIL) for stamped metal brackets.",
                classes=["PASS", "REVIEW", "FAIL"],
                negative_classes=["REVIEW", "FAIL"],
                conf_threshold=0.25,
                imgsz=256,
                in_workspace=False,
                enabled=True,
                extra={
                    "calibration_path": str(
                        WORKSPACE_ROOT
                        / "niteesh_model"
                        / "quality_inspection"
                        / "results"
                        / "reports"
                        / "decision_calibration.json"
                    )
                },
            ),
            ModelSpec(
                model_id="production_parts",
                name="Automotive Line Counter",
                role="Production Manager",
                kind="yolo",
                model_path=str(
                    WORKSPACE_ROOT
                    / "satish_model"
                    / "runs"
                    / "detect"
                    / "models"
                    / "production_7class_car_v1-2"
                    / "weights"
                    / "best.pt"
                ),
                description="Detects 7 automotive manufacturing parts (brake_pad, bearing, spark_plug, gear, car_door, car_bonnet, car).",
                classes=["brake_pad", "bearing", "spark_plug", "gear", "car_door", "car_bonnet", "car"],
                negative_classes=[],
                conf_threshold=0.20,
                imgsz=512,
                in_workspace=False,
                enabled=True,
                counting_enabled=True,
                line_orientation="auto",
            ),
            ModelSpec(
                model_id="coco_objects",
                name="General Factory Object Watcher",
                role="Custom Watcher",
                kind="yolo",
                model_path=str(WORKSPACE_ROOT / "water_bottle" / "yolo26n.pt"),
                description="General 80-class COCO detector (e.g. bottle, cell phone, backpack, person) for custom zone rules.",
                classes=["person", "bottle", "cup", "cell phone", "backpack", "laptop", "scissors", "knife"],
                negative_classes=["bottle", "cell phone"],
                class_filter=["person", "bottle", "cup", "cell phone", "backpack", "laptop"],
                conf_threshold=0.25,
                imgsz=640,
                in_workspace=False,
                enabled=True,
                counting_enabled=True,
                line_orientation="auto",
            ),
        ]
        for spec in builtins:
            self._catalog[spec.model_id] = spec

    def list_catalog(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [m.to_dict() for m in self._catalog.values()]

    def list_workspace(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [m.to_dict() for m in self._catalog.values() if m.in_workspace]

    def get_active_specs(self) -> List[ModelSpec]:
        with self._lock:
            return [m for m in self._catalog.values() if m.in_workspace and m.enabled]

    def get_spec(self, model_id: str) -> Optional[ModelSpec]:
        with self._lock:
            return self._catalog.get(model_id)

    def add_to_workspace(self, model_id: str) -> ModelSpec:
        with self._lock:
            spec = self._catalog.get(model_id)
            if not spec:
                raise KeyError(f"Model '{model_id}' not found in catalog")
            spec.in_workspace = True
            spec.enabled = True
            return spec

    def remove_from_workspace(self, model_id: str) -> ModelSpec:
        with self._lock:
            spec = self._catalog.get(model_id)
            if not spec:
                raise KeyError(f"Model '{model_id}' not found in catalog")
            spec.in_workspace = False
            return spec

    def update_model(
        self,
        model_id: str,
        enabled: Optional[bool] = None,
        conf_threshold: Optional[float] = None,
        negative_classes: Optional[List[str]] = None,
        class_filter: Optional[List[str]] = None,
        counting_enabled: Optional[bool] = None,
        line_orientation: Optional[str] = None,
    ) -> ModelSpec:
        with self._lock:
            spec = self._catalog.get(model_id)
            if not spec:
                raise KeyError(f"Model '{model_id}' not found in catalog")
            if enabled is not None:
                spec.enabled = bool(enabled)
            if conf_threshold is not None:
                spec.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))
            if negative_classes is not None:
                spec.negative_classes = list(negative_classes)
            if class_filter is not None:
                spec.class_filter = list(class_filter)
            if counting_enabled is not None:
                spec.counting_enabled = bool(counting_enabled)
            if line_orientation in ("auto", "horizontal", "vertical"):
                spec.line_orientation = line_orientation
            return spec

    def inspect_pt_file(self, model_path: str) -> Dict[str, Any]:
        p = Path(model_path)
        if not p.is_absolute():
            p = WORKSPACE_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Model file not found: {p}")
        m = YOLO(str(p))
        names = [m.names[k] for k in sorted(m.names)] if isinstance(m.names, dict) else list(m.names)
        return {"path": str(p), "task": getattr(m, "task", "detect"), "classes": names}

    def register_custom_model(
        self,
        name: str,
        model_path: str,
        role: str = "Custom Inspector",
        description: str = "",
        negative_classes: Optional[List[str]] = None,
        class_filter: Optional[List[str]] = None,
        conf_threshold: float = 0.25,
        add_immediately: bool = True,
    ) -> ModelSpec:
        info = self.inspect_pt_file(model_path)
        slug = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_") or "custom_model"
        with self._lock:
            base_slug = slug
            suffix = 1
            while slug in self._catalog:
                suffix += 1
                slug = f"{base_slug}_{suffix}"

            classes = info["classes"]
            neg = list(negative_classes) if negative_classes is not None else [
                c for c in classes if any(k in c.lower() for k in ("no_", "uncap", "fail", "defect", "fire", "smoke", "broken", "missing"))
            ]

            spec = ModelSpec(
                model_id=slug,
                name=name,
                role=role,
                kind="yolo",
                model_path=info["path"],
                description=description or f"Custom YOLO model ({len(classes)} classes)",
                classes=classes,
                negative_classes=neg,
                class_filter=list(class_filter or []),
                conf_threshold=float(conf_threshold),
                imgsz=640,
                in_workspace=add_immediately,
                enabled=True,
                is_custom=True,
            )
            self._catalog[slug] = spec
            return spec

    def get_loaded_model(self, spec: ModelSpec) -> Any:
        """Lazily load and cache the underlying YOLO or PatchCore runtime."""
        with self._lock:
            if spec.model_id in self._loaded_models:
                return self._loaded_models[spec.model_id]

        if not Path(spec.model_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {spec.model_path}")

        if spec.kind == "patchcore":
            qi_dir = str(WORKSPACE_ROOT / "niteesh_model" / "quality_inspection")
            if qi_dir not in sys.path:
                sys.path.insert(0, qi_dir)
            from src.inference.inferencer import PatchCoreInferencer
            from src.postprocessing.decision_engine import DecisionEngine
            from src.postprocessing.localizer import DefectLocalizer

            inferencer = PatchCoreInferencer(spec.model_path, device="cpu")
            cal_path = spec.extra.get("calibration_path")
            if cal_path and Path(cal_path).exists():
                decision_engine = DecisionEngine.load_calibration(cal_path)
            else:
                decision_engine = DecisionEngine()
                decision_engine.set_thresholds(pass_threshold=1.0, fail_threshold=2.0, method="default")
            localizer = DefectLocalizer()
            bundle = {
                "inferencer": inferencer,
                "decision_engine": decision_engine,
                "localizer": localizer,
            }
        else:
            bundle = YOLO(spec.model_path)

        with self._lock:
            self._loaded_models[spec.model_id] = bundle
        return bundle
