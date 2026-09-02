from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from .config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treina YOLO26n no dataset sintetico.")
    parser.add_argument("--config", default="configs/synthetic_dataset.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_yaml = config.output_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset nao construido: {data_yaml}. Execute build_yolo_dataset primeiro."
        )

    project = Path(config.training.project)
    if not project.is_absolute():
        project = Path.cwd() / project

    model = YOLO(config.training.model)
    model.train(
        data=str(data_yaml),
        epochs=config.training.epochs,
        imgsz=config.training.imgsz,
        batch=config.training.batch,
        seed=config.training.seed,
        project=str(project.resolve()),
        name=config.training.name,
    )


if __name__ == "__main__":
    main()
