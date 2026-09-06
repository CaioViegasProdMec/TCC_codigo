import argparse
from datetime import datetime
from pathlib import Path

from .data import DEFAULT_OUTPUT_DIR, PROJECT_ROOT, find_latest_csv, read_csv_rows
from .report import write_dashboard


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Gera um dashboard HTML com metricas de erro para os CSVs da Cena 5 "
            "com homografia."
        )
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        help=(
            "Caminho do CSV a analisar. Se omitido, usa automaticamente o CSV "
            "mais recente em outputs/cena5_homografia."
        ),
    )
    parser.add_argument(
        "--output",
        help="Caminho do HTML de saida. Se omitido, salva em outputs/dashboards.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=900,
        help="Quantidade maxima de pontos desenhados em cada grafico SVG.",
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=1.0,
        help="Limite de erro XZ usado para marcar outliers principais.",
    )
    return parser.parse_args()


def resolve_csv_path(csv_path_arg):
    csv_path = Path(csv_path_arg) if csv_path_arg else find_latest_csv()
    if not csv_path.is_absolute():
        csv_path = (PROJECT_ROOT / csv_path).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")
    return csv_path


def resolve_output_path(output_arg):
    if output_arg:
        output_path = Path(output_arg)
        if not output_path.is_absolute():
            output_path = (PROJECT_ROOT / output_path).resolve()
        return output_path

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_DIR / f"cena5_homography_dashboard_{timestamp}.html"


def main():
    args = parse_args()
    csv_path = resolve_csv_path(args.csv_path)
    output_path = resolve_output_path(args.output)
    rows = read_csv_rows(csv_path)

    if not rows:
        raise RuntimeError(f"O CSV esta vazio: {csv_path}")

    write_dashboard(
        csv_path=csv_path,
        rows=rows,
        output_path=output_path,
        max_points=args.max_points,
        outlier_threshold=args.outlier_threshold,
    )

    print("[Dashboard] CSV analisado:", csv_path)
    print("[Dashboard] HTML gerado:", output_path)

