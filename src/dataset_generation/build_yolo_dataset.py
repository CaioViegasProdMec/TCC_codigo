from __future__ import annotations

import argparse
import sys

from .builder import build_dataset
from .config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Converte capturas RGB + mascara do Unity em um dataset YOLO Detect."
    )
    parser.add_argument(
        "--config",
        default="configs/synthetic_dataset.yaml",
        help="Arquivo YAML de configuracao.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recria somente a pasta output_dir configurada.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        result = build_dataset(config, overwrite=args.overwrite)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    print(f"Dataset criado em: {result.output_dir}")
    print(f"Frames validos: {result.total_frames}")
    print(f"Splits: {result.split_counts}")
    print(f"Instancias por classe: {result.class_counts}")
    print(f"Frames ignorados: {result.skipped_frames}")
    print(f"Previews ({result.preview_count}) salvas em: {result.preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
