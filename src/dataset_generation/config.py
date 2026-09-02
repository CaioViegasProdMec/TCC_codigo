from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SplitConfig:
    train: float
    val: float
    test: float
    seed: int
    group_size: int


@dataclass(frozen=True)
class ProcessingConfig:
    min_visible_pixels: int
    color_tolerance: int
    reject_border_objects: bool
    allow_empty_labels: bool
    preview_count: int


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    epochs: int
    imgsz: int
    batch: int
    seed: int
    project: str
    name: str


@dataclass(frozen=True)
class DatasetConfig:
    raw_dir: Path
    output_dir: Path
    classes: dict[int, str]
    split: SplitConfig
    processing: ProcessingConfig
    training: TrainingConfig


def _required(mapping: dict[str, Any], key: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Campo obrigatorio ausente na configuracao: {key}")
    return mapping[key]


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_config(config_file: str | Path) -> DatasetConfig:
    import yaml

    config_path = Path(config_file).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    paths = _required(raw, "paths")
    split_raw = _required(raw, "split")
    processing_raw = _required(raw, "processing")
    training_raw = _required(raw, "training")

    classes = {int(class_id): str(name) for class_id, name in _required(raw, "classes").items()}
    if not classes:
        raise ValueError("A configuracao precisa conter pelo menos uma classe.")
    if sorted(classes) != list(range(len(classes))):
        raise ValueError("Os IDs das classes devem ser consecutivos e comecar em zero.")

    split = SplitConfig(
        train=float(_required(split_raw, "train")),
        val=float(_required(split_raw, "val")),
        test=float(_required(split_raw, "test")),
        seed=int(split_raw.get("seed", 2609)),
        group_size=max(1, int(split_raw.get("group_size", 10))),
    )
    if abs(split.train + split.val + split.test - 1.0) > 1e-6:
        raise ValueError("As proporcoes de train, val e test devem somar 1.0.")
    if min(split.train, split.val, split.test) < 0:
        raise ValueError("As proporcoes de split nao podem ser negativas.")

    processing = ProcessingConfig(
        min_visible_pixels=max(1, int(processing_raw.get("min_visible_pixels", 20))),
        color_tolerance=max(0, min(255, int(processing_raw.get("color_tolerance", 24)))),
        reject_border_objects=bool(processing_raw.get("reject_border_objects", False)),
        allow_empty_labels=bool(processing_raw.get("allow_empty_labels", True)),
        preview_count=max(0, int(processing_raw.get("preview_count", 40))),
    )

    training = TrainingConfig(
        model=str(training_raw.get("model", "yolo26n.pt")),
        epochs=max(1, int(training_raw.get("epochs", 100))),
        imgsz=max(32, int(training_raw.get("imgsz", 640))),
        batch=int(training_raw.get("batch", 16)),
        seed=int(training_raw.get("seed", split.seed)),
        project=str(training_raw.get("project", "outputs/training")),
        name=str(training_raw.get("name", "yolo26n_synthetic_v001")),
    )

    return DatasetConfig(
        raw_dir=_resolve_path(str(_required(paths, "raw_dir")), config_path),
        output_dir=_resolve_path(str(_required(paths, "output_dir")), config_path),
        classes=classes,
        split=split,
        processing=processing,
        training=training,
    )
