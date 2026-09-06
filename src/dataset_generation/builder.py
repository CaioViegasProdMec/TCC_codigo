from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import DatasetConfig


@dataclass
class ObjectLabel:
    class_id: int
    class_name: str
    instance_id: int
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    pixel_count: int
    touches_border: bool

    def to_yolo(self, image_width: int, image_height: int) -> str:
        box_width = self.x_max - self.x_min + 1
        box_height = self.y_max - self.y_min + 1
        x_center = (self.x_min + self.x_max + 1) / (2.0 * image_width)
        y_center = (self.y_min + self.y_max + 1) / (2.0 * image_height)
        return (
            f"{self.class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width / image_width:.6f} {box_height / image_height:.6f}"
        )


@dataclass
class FrameRecord:
    frame_id: str
    run_id: str
    camera_name: str
    frame_index: int
    image_path: Path
    mask_path: Path
    metadata_path: Path
    labels: list[ObjectLabel]
    skipped_objects: list[dict[str, Any]]
    negative_frame: bool
    split: str = ""


@dataclass(frozen=True)
class BuildResult:
    output_dir: Path
    preview_dir: Path
    preview_count: int
    total_frames: int
    split_counts: dict[str, int]
    class_counts: dict[int, int]
    skipped_frames: int


def _safe_prepare_output(raw_dir: Path, output_dir: Path, overwrite: bool) -> None:
    raw_resolved = raw_dir.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved == raw_resolved or output_resolved in raw_resolved.parents:
        raise ValueError("A pasta de saida nao pode ser igual ou superior a pasta raw.")
    if len(output_resolved.parts) < 4:
        raise ValueError(f"Pasta de saida excessivamente ampla: {output_resolved}")

    if output_resolved.exists() and any(output_resolved.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"A pasta de saida nao esta vazia: {output_resolved}. Use --overwrite conscientemente."
            )
        shutil.rmtree(output_resolved)
    output_resolved.mkdir(parents=True, exist_ok=True)


def _metadata_files(raw_dir: Path) -> list[Path]:
    files = []
    for path in raw_dir.rglob("*.json"):
        if path.name.lower() == "session.json":
            continue
        files.append(path)
    return sorted(files)


def _file_from_metadata(metadata_path: Path, metadata: dict[str, Any], key: str) -> Path:
    file_value = metadata.get("files", {}).get(key)
    if not file_value:
        raise ValueError(f"Metadado sem files.{key}: {metadata_path}")
    candidate = Path(file_value)
    if not candidate.is_absolute():
        candidate = metadata_path.parent.parent / candidate
    return candidate.resolve()


def _mask_for_color(mask_rgb: np.ndarray, color: dict[str, Any], tolerance: int) -> np.ndarray:
    expected_rgb = np.array(
        [int(color["r"]), int(color["g"]), int(color["b"])], dtype=np.int16
    )
    normalized = expected_rgb.astype(np.float32) / 255.0
    linear = np.where(
        normalized <= 0.04045,
        normalized / 12.92,
        ((normalized + 0.055) / 1.055) ** 2.4,
    )
    expected_colors = np.stack(
        (expected_rgb, np.rint(linear * 255.0).astype(np.int16))
    )
    difference = np.abs(mask_rgb.astype(np.int16)[:, :, None, :] - expected_colors)
    return np.min(np.max(difference, axis=3), axis=2) <= tolerance


def _extract_label(
    binary_mask: np.ndarray,
    class_id: int,
    class_name: str,
    instance_id: int,
    min_visible_pixels: int,
) -> ObjectLabel | None:
    y_values, x_values = np.where(binary_mask)
    if x_values.size < min_visible_pixels:
        return None

    image_height, image_width = binary_mask.shape
    x_min = int(x_values.min())
    x_max = int(x_values.max())
    y_min = int(y_values.min())
    y_max = int(y_values.max())
    touches_border = x_min == 0 or y_min == 0 or x_max == image_width - 1 or y_max == image_height - 1
    return ObjectLabel(
        class_id=class_id,
        class_name=class_name,
        instance_id=instance_id,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        pixel_count=int(x_values.size),
        touches_border=touches_border,
    )


def _process_metadata(metadata_path: Path, config: DatasetConfig) -> FrameRecord:
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if int(metadata.get("schema_version", 0)) != 1:
        raise ValueError(f"schema_version nao suportada em {metadata_path}")

    image_path = _file_from_metadata(metadata_path, metadata, "rgb")
    mask_path = _file_from_metadata(metadata_path, metadata, "mask")
    image = _read_rgb_array(image_path)
    mask = _read_rgb_array(mask_path)
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"RGB e mascara com dimensoes diferentes: {metadata_path}")

    labels: list[ObjectLabel] = []
    skipped_objects: list[dict[str, Any]] = []
    for obj in metadata.get("objects", []):
        if not bool(obj.get("visible_in_rgb", True)):
            continue

        class_id = int(obj["class_id"])
        if class_id not in config.classes:
            raise ValueError(f"Classe {class_id} nao existe na configuracao: {metadata_path}")

        binary = _mask_for_color(mask, obj["mask_color"], config.processing.color_tolerance)
        label = _extract_label(
            binary_mask=binary,
            class_id=class_id,
            class_name=config.classes[class_id],
            instance_id=int(obj["instance_id"]),
            min_visible_pixels=config.processing.min_visible_pixels,
        )
        if label is None:
            skipped_objects.append(
                {
                    "instance_id": int(obj["instance_id"]),
                    "class_id": class_id,
                    "reason": "visible_pixels_below_minimum",
                    "pixels": int(np.count_nonzero(binary)),
                }
            )
            continue
        if label.touches_border and config.processing.reject_border_objects:
            skipped_objects.append(
                {
                    "instance_id": label.instance_id,
                    "class_id": class_id,
                    "reason": "touches_image_border",
                    "pixels": label.pixel_count,
                }
            )
            continue
        labels.append(label)

    frame_id = str(metadata["frame_id"])
    return FrameRecord(
        frame_id=frame_id,
        run_id=str(metadata.get("run_id", "run_unknown")),
        camera_name=str(metadata.get("camera", {}).get("name", "camera_unknown")),
        frame_index=int(metadata.get("frame_index", 0)),
        image_path=image_path,
        mask_path=mask_path,
        metadata_path=metadata_path,
        labels=labels,
        skipped_objects=skipped_objects,
        negative_frame=bool(metadata.get("negative_frame", False)),
    )


def _assign_splits(records: list[FrameRecord], config: DatasetConfig) -> dict[str, int]:
    groups: dict[str, list[FrameRecord]] = {}
    for record in records:
        group_number = record.frame_index // config.split.group_size
        key = f"{record.run_id}:{group_number:06d}"
        groups.setdefault(key, []).append(record)

    group_items = list(groups.items())
    random.Random(config.split.seed).shuffle(group_items)
    ratios = {"train": config.split.train, "val": config.split.val, "test": config.split.test}
    targets = {name: len(records) * ratio for name, ratio in ratios.items()}
    counts = {"train": 0, "val": 0, "test": 0}

    for _, group_records in group_items:
        eligible = [name for name, ratio in ratios.items() if ratio > 0]
        split_name = max(eligible, key=lambda name: targets[name] - counts[name])
        for record in group_records:
            record.split = split_name
        counts[split_name] += len(group_records)
    return counts


def _write_preview(record: FrameRecord, destination: Path) -> None:
    image = Image.open(record.image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for label in record.labels:
        draw.rectangle(
            (label.x_min, label.y_min, label.x_max, label.y_max),
            outline=(255, 190, 0),
            width=2,
        )
        caption = f"{label.class_name} i{label.instance_id}"
        text_y = max(18, label.y_min - 6)
        draw.text((label.x_min, text_y), caption, fill=(255, 190, 0))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    image.close()


def _select_preview_records(records: list[FrameRecord], preview_count: int) -> list[FrameRecord]:
    """Select deterministic, evenly spaced previews with split coverage."""
    if preview_count <= 0 or not records:
        return []

    records_by_split = {
        split_name: [record for record in records if record.split == split_name]
        for split_name in ("train", "val", "test")
    }
    non_empty_splits = [
        split_name for split_name, split_records in records_by_split.items() if split_records
    ]
    target_count = min(preview_count, len(records))
    selected_counts = {split_name: 0 for split_name in non_empty_splits}

    # Reserve one preview for every populated split whenever possible.
    for split_name in non_empty_splits[:target_count]:
        selected_counts[split_name] = 1

    remaining = target_count - sum(selected_counts.values())
    while remaining:
        candidates = [
            split_name
            for split_name in non_empty_splits
            if selected_counts[split_name] < len(records_by_split[split_name])
        ]
        if not candidates:
            break
        split_name = max(
            candidates,
            key=lambda name: len(records_by_split[name]) - selected_counts[name],
        )
        selected_counts[split_name] += 1
        remaining -= 1

    selected: list[FrameRecord] = []
    for split_name in non_empty_splits:
        split_records = records_by_split[split_name]
        count = selected_counts[split_name]
        if count == 1:
            indexes = [0]
        else:
            indexes = np.linspace(0, len(split_records) - 1, count, dtype=int).tolist()
        selected.extend(split_records[index] for index in indexes)
    return selected


def _write_dataset_files(
    records: list[FrameRecord], config: DatasetConfig
) -> tuple[dict[int, int], int, int]:
    output_dir = config.output_dir
    for split_name in ("train", "val", "test"):
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    class_counts: Counter[int] = Counter()
    skipped_frames = 0
    manifest_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []
    preview_records: list[FrameRecord] = []

    for record in records:
        if not record.labels and not config.processing.allow_empty_labels and not record.negative_frame:
            skipped_frames += 1
            rejection_rows.append({"frame_id": record.frame_id, "reason": "empty_non_negative_frame"})
            continue

        extension = record.image_path.suffix.lower() or ".png"
        image_name = f"{record.frame_id}{extension}"
        label_name = f"{record.frame_id}.txt"
        shutil.copy2(record.image_path, output_dir / "images" / record.split / image_name)
        image_size = _image_size(record.image_path)
        label_lines = [label.to_yolo(*image_size) for label in record.labels]
        (output_dir / "labels" / record.split / label_name).write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="ascii"
        )

        for label in record.labels:
            class_counts[label.class_id] += 1
        for skipped in record.skipped_objects:
            rejection_rows.append({"frame_id": record.frame_id, **skipped})

        manifest_rows.append(
            {
                "frame_id": record.frame_id,
                "run_id": record.run_id,
                "camera_name": record.camera_name,
                "frame_index": record.frame_index,
                "split": record.split,
                "objects": len(record.labels),
                "negative_frame": int(record.negative_frame),
                "source_rgb": str(record.image_path),
                "source_mask": str(record.mask_path),
                "source_metadata": str(record.metadata_path),
            }
        )

        preview_records.append(record)

    preview_dir = output_dir / "quality_control" / "previews"
    selected_previews = _select_preview_records(
        preview_records, config.processing.preview_count
    )
    for record in selected_previews:
        extension = record.image_path.suffix.lower() or ".png"
        image_name = f"{record.frame_id}{extension}"
        _write_preview(record, preview_dir / image_name)

    _write_csv(output_dir / "manifest.csv", manifest_rows)
    _write_csv(output_dir / "quality_control" / "rejected_objects.csv", rejection_rows)
    return dict(sorted(class_counts.items())), skipped_frames, len(selected_previews)


def _image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def _read_rgb_array(image_path: Path) -> np.ndarray:
    try:
        with Image.open(image_path) as image:
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Imagem nao pode ser lida: {image_path}") from exc


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_yaml_and_report(
    config: DatasetConfig,
    result_counts: dict[str, int],
    class_counts: dict[int, int],
    total_frames: int,
    skipped_frames: int,
) -> None:
    class_lines = "\n".join(
        f"  {class_id}: {json.dumps(name, ensure_ascii=False)}"
        for class_id, name in config.classes.items()
    )
    data_yaml = (
        f"path: {json.dumps(config.output_dir.as_posix(), ensure_ascii=False)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{class_lines}\n"
    )
    (config.output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")
    (config.output_dir / "classes.yaml").write_text(
        f"names:\n{class_lines}\n", encoding="utf-8"
    )

    report = {
        "total_frames": total_frames,
        "split_counts": result_counts,
        "class_counts": {str(key): value for key, value in class_counts.items()},
        "class_names": {str(key): value for key, value in config.classes.items()},
        "skipped_frames": skipped_frames,
        "model_planned": config.training.model,
    }
    (config.output_dir / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_dataset(config: DatasetConfig, overwrite: bool = False) -> BuildResult:
    if not config.raw_dir.exists():
        raise FileNotFoundError(f"Pasta raw nao encontrada: {config.raw_dir}")
    _safe_prepare_output(config.raw_dir, config.output_dir, overwrite)

    records: list[FrameRecord] = []
    errors: list[dict[str, str]] = []
    for metadata_path in _metadata_files(config.raw_dir):
        try:
            records.append(_process_metadata(metadata_path, config))
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            errors.append({"metadata": str(metadata_path), "error": str(exc)})

    if errors:
        error_path = config.output_dir / "quality_control" / "invalid_frames.json"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")
    if not records:
        raise ValueError("Nenhum trio RGB, mascara e metadado valido foi encontrado.")

    split_counts = _assign_splits(records, config)
    class_counts, skipped_frames, preview_count = _write_dataset_files(records, config)
    _write_yaml_and_report(config, split_counts, class_counts, len(records), skipped_frames)
    return BuildResult(
        output_dir=config.output_dir,
        preview_dir=config.output_dir / "quality_control" / "previews",
        preview_count=preview_count,
        total_frames=len(records),
        split_counts=split_counts,
        class_counts=class_counts,
        skipped_frames=skipped_frames,
    )
