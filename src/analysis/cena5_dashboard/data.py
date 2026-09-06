import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "outputs" / "cena5_homografia"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dashboards"
DEFAULT_PATTERN = "cena5_homography_position_error_*.csv"


NUMERIC_COLUMNS = {
    "sample_index",
    "unity_time",
    "realtime_since_startup",
    "real_x",
    "real_y",
    "real_z",
    "shadow_x",
    "shadow_y",
    "shadow_z",
    "error_x",
    "error_y",
    "error_z",
    "error_xz",
    "error_3d",
    "last_detection_frame",
    "last_detection_video_time",
    "last_detection_receive_unity_time",
    "detection_age_unity_s",
    "last_detection_confidence",
    "last_raw_count",
    "capture_sequence",
    "unity_capture_frame",
    "frame_capture_unity_time",
    "frame_capture_realtime_since_startup",
    "total_pipeline_latency_unity_s",
    "python_receive_time",
    "python_process_time_s",
    "route_index",
    "route_waypoint_index",
    "current_route_speed",
    "route_change_count",
    "last_route_change_unity_time",
    "seconds_since_route_change",
    "is_route_change_window",
    "movement_finished",
    "is_waiting_to_start",
}


def find_latest_csv():
    files = sorted(
        DEFAULT_INPUT_DIR.glob(DEFAULT_PATTERN),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        raise FileNotFoundError(
            f"Nenhum arquivo {DEFAULT_PATTERN} encontrado em {DEFAULT_INPUT_DIR}"
        )
    return files[0]


def parse_float(value):
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def read_csv_rows(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = []

        for raw_row in reader:
            row = {}
            for key, value in raw_row.items():
                clean_key = key.strip() if key is not None else ""
                clean_value = value.strip() if isinstance(value, str) else value
                if clean_key in NUMERIC_COLUMNS:
                    row[clean_key] = parse_float(clean_value)
                else:
                    row[clean_key] = clean_value
            rows.append(row)

    return rows
