import math
import statistics
from collections import Counter, defaultdict


def values(rows, column):
    return [
        row[column]
        for row in rows
        if column in row
        and isinstance(row[column], (int, float))
        and not math.isnan(row[column])
    ]


def stat_summary(numbers):
    numbers = [
        number
        for number in numbers
        if number is not None and not math.isnan(number)
    ]
    if not numbers:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std": None,
            "rmse": None,
            "mae": None,
        }

    return {
        "n": len(numbers),
        "mean": statistics.mean(numbers),
        "median": statistics.median(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "std": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
        "rmse": math.sqrt(statistics.mean([number * number for number in numbers])),
        "mae": statistics.mean([abs(number) for number in numbers]),
    }


def build_segments(rows, number_of_segments=5):
    if not rows:
        return []

    segment_size = max(1, len(rows) // number_of_segments)
    segments = []

    for index in range(number_of_segments):
        start = index * segment_size
        end = (index + 1) * segment_size if index < number_of_segments - 1 else len(rows)
        segment_rows = rows[start:end]
        if not segment_rows:
            continue

        segments.append(
            {
                "label": f"Trecho {index + 1}",
                "n": len(segment_rows),
                "time_start": segment_rows[0].get("unity_time"),
                "time_end": segment_rows[-1].get("unity_time"),
                "error_x_mean": stat_summary(values(segment_rows, "error_x"))["mean"],
                "error_z_mean": stat_summary(values(segment_rows, "error_z"))["mean"],
                "error_xz_mean": stat_summary(values(segment_rows, "error_xz"))["mean"],
                "error_xz_max": stat_summary(values(segment_rows, "error_xz"))["max"],
            }
        )

    return segments


def int_value(row, column, default=0):
    value = row.get(column)
    if isinstance(value, (int, float)) and not math.isnan(value):
        return int(value)
    return default


def route_change_window_rows(rows, expected_value):
    return [
        row
        for row in rows
        if int_value(row, "is_route_change_window", default=0) == expected_value
    ]


def build_context_summary(label, rows):
    return {
        "label": label,
        "total_rows": len(rows),
        "error_xz": stat_summary(values(rows, "error_xz")),
        "error_x": stat_summary(values(rows, "error_x")),
        "error_z": stat_summary(values(rows, "error_z")),
        "latency_total": stat_summary(values(rows, "total_pipeline_latency_unity_s")),
        "detection_age": stat_summary(values(rows, "detection_age_unity_s")),
        "confidence": stat_summary(values(rows, "last_detection_confidence")),
        "raw_counter": Counter(int(value) for value in values(rows, "last_raw_count")),
    }


def build_route_summaries(rows):
    grouped_rows = defaultdict(list)
    for row in rows:
        route_name = str(row.get("route_name") or "").strip()
        if not route_name:
            route_name = "(sem rota)"
        grouped_rows[route_name].append(row)

    summaries = []
    for route_name, route_rows in grouped_rows.items():
        route_indexes = sorted(set(int_value(row, "route_index", default=-1) for row in route_rows))
        change_counts = sorted(set(int_value(row, "route_change_count", default=-1) for row in route_rows))
        summaries.append(
            {
                "route_name": route_name,
                "route_indexes": route_indexes,
                "route_change_counts": change_counts,
                "total_rows": len(route_rows),
                "time_start": route_rows[0].get("unity_time"),
                "time_end": route_rows[-1].get("unity_time"),
                "error_xz": stat_summary(values(route_rows, "error_xz")),
                "latency_total": stat_summary(values(route_rows, "total_pipeline_latency_unity_s")),
                "raw_counter": Counter(int(value) for value in values(route_rows, "last_raw_count")),
            }
        )

    return sorted(summaries, key=lambda item: item["route_indexes"][0] if item["route_indexes"] else 999999)


def build_analysis(rows, outlier_threshold):
    unity_times = values(rows, "unity_time")
    error_xz = values(rows, "error_xz")
    raw_counts = [int(value) for value in values(rows, "last_raw_count")]
    raw_counter = Counter(raw_counts)
    normal_rows = route_change_window_rows(rows, 0)
    route_change_rows = route_change_window_rows(rows, 1)

    return {
        "total_rows": len(rows),
        "duration": max(unity_times) - min(unity_times) if unity_times else None,
        "error_x": stat_summary(values(rows, "error_x")),
        "error_y": stat_summary(values(rows, "error_y")),
        "error_z": stat_summary(values(rows, "error_z")),
        "error_xz": stat_summary(error_xz),
        "error_3d": stat_summary(values(rows, "error_3d")),
        "detection_age": stat_summary(values(rows, "detection_age_unity_s")),
        "confidence": stat_summary(values(rows, "last_detection_confidence")),
        "raw_counter": raw_counter,
        "missing_count": raw_counter.get(0, 0),
        "outlier_count": sum(value > outlier_threshold for value in error_xz),
        "normal_movement": build_context_summary("Movimento normal", normal_rows),
        "route_change_window": build_context_summary("Janela apos troca/reset", route_change_rows),
        "route_summaries": build_route_summaries(rows),
        "segments": build_segments(rows),
        "worst_rows": sorted(
            rows,
            key=lambda row: row.get("error_xz") if row.get("error_xz") is not None else -1,
            reverse=True,
        )[:10],
    }
