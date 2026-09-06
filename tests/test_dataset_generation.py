from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.dataset_generation.builder import build_dataset
from src.dataset_generation.config import (
    DatasetConfig,
    ProcessingConfig,
    SplitConfig,
    TrainingConfig,
)


class DatasetBuilderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.raw_dir = root / "raw"
        self.output_dir = root / "yolo_v001"
        self.session_dir = self.raw_dir / "session_test"
        for name in ("rgb", "masks", "metadata"):
            (self.session_dir / name).mkdir(parents=True)

        self.config = DatasetConfig(
            raw_dir=self.raw_dir,
            output_dir=self.output_dir,
            classes={0: "unidade_fluxo"},
            split=SplitConfig(train=0.8, val=0.1, test=0.1, seed=123, group_size=2),
            processing=ProcessingConfig(
                min_visible_pixels=4,
                color_tolerance=2,
                reject_border_objects=False,
                allow_empty_labels=True,
                preview_count=2,
            ),
            training=TrainingConfig(
                model="yolo26n.pt",
                epochs=1,
                imgsz=640,
                batch=1,
                seed=123,
                project="outputs/training",
                name="test",
            ),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _create_frame(self, index: int, negative: bool = False) -> None:
        frame_id = f"test_{index:06d}"
        rgb = np.full((80, 100, 3), 40, dtype=np.uint8)
        mask = np.zeros((80, 100, 3), dtype=np.uint8)
        if not negative:
            rgb[20:60, 10:50] = (20, 30, 180)
            mask[20:60, 10:50] = (30, 20, 250)  # BGR

        Image.fromarray(rgb[:, :, ::-1], mode="RGB").save(
            self.session_dir / "rgb" / f"{frame_id}.png"
        )
        Image.fromarray(mask[:, :, ::-1], mode="RGB").save(
            self.session_dir / "masks" / f"{frame_id}.png"
        )
        metadata = {
            "schema_version": 1,
            "frame_id": frame_id,
            "run_id": "test",
            "frame_index": index,
            "negative_frame": negative,
            "files": {
                "rgb": f"rgb/{frame_id}.png",
                "mask": f"masks/{frame_id}.png",
            },
            "objects": [
                {
                    "class_id": 0,
                    "class_name": "unidade_fluxo",
                    "instance_id": 1,
                    "visible_in_rgb": not negative,
                    "mask_color": {"r": 250, "g": 20, "b": 30},
                }
            ],
        }
        (self.session_dir / "metadata" / f"{frame_id}.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    def test_builds_yolo_box_from_visible_mask(self) -> None:
        for index in range(20):
            self._create_frame(index, negative=index == 19)

        result = build_dataset(self.config)

        self.assertEqual(result.total_frames, 20)
        self.assertEqual(result.class_counts, {0: 19})
        self.assertTrue((self.output_dir / "data.yaml").exists())
        self.assertTrue((self.output_dir / "manifest.csv").exists())

        label_files = list((self.output_dir / "labels").rglob("*.txt"))
        self.assertEqual(len(label_files), 20)
        non_empty = [path for path in label_files if path.read_text(encoding="ascii").strip()]
        self.assertEqual(len(non_empty), 19)
        self.assertEqual(
            non_empty[0].read_text(encoding="ascii").strip(),
            "0 0.300000 0.500000 0.400000 0.500000",
        )

    def test_refuses_to_replace_existing_output_without_flag(self) -> None:
        self._create_frame(0)
        self.output_dir.mkdir(parents=True)
        (self.output_dir / "keep.txt").write_text("nao apagar", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            build_dataset(self.config)

    def test_writes_distributed_preview_images(self) -> None:
        self.config = DatasetConfig(
            raw_dir=self.config.raw_dir,
            output_dir=self.config.output_dir,
            classes=self.config.classes,
            split=self.config.split,
            processing=ProcessingConfig(
                min_visible_pixels=4,
                color_tolerance=2,
                reject_border_objects=False,
                allow_empty_labels=True,
                preview_count=6,
            ),
            training=self.config.training,
        )
        for index in range(30):
            self._create_frame(index)

        result = build_dataset(self.config)

        preview_dir = self.output_dir / "quality_control" / "previews"
        previews = sorted(preview_dir.glob("*.png"))
        self.assertEqual(result.preview_count, 6)
        self.assertEqual(len(previews), 6)
        self.assertEqual(result.preview_dir, preview_dir)
        self.assertTrue(all(path.stat().st_size > 0 for path in previews))
        preview_name = previews[0].name
        original = np.asarray(Image.open(self.session_dir / "rgb" / preview_name))
        preview = np.asarray(Image.open(preview_dir / preview_name))
        self.assertFalse(np.array_equal(original, preview))
        for split_name, split_count in result.split_counts.items():
            if split_count:
                split_frame_ids = {
                    path.stem for path in (self.output_dir / "images" / split_name).glob("*.png")
                }
                self.assertTrue(
                    any(path.stem in split_frame_ids for path in previews),
                    msg=f"Nenhuma preview para o split {split_name}",
                )


if __name__ == "__main__":
    unittest.main()
