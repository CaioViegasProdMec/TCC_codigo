import html
import math


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if math.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


def downsample(points, max_points):
    if len(points) <= max_points:
        return points
    step = math.ceil(len(points) / max_points)
    return points[::step]


def normalize(value, min_value, max_value, output_min, output_max):
    if max_value == min_value:
        return (output_min + output_max) / 2
    return output_min + (value - min_value) * (output_max - output_min) / (max_value - min_value)


def svg_line_chart(series, width=980, height=280, max_points=900, title=""):
    valid_series = []
    all_x = []
    all_y = []

    for label, color, points in series:
        clean_points = [
            (x, y)
            for x, y in points
            if x is not None and y is not None and not math.isnan(x) and not math.isnan(y)
        ]
        clean_points = downsample(clean_points, max_points)
        if clean_points:
            valid_series.append((label, color, clean_points))
            all_x.extend([point[0] for point in clean_points])
            all_y.extend([point[1] for point in clean_points])

    if not valid_series:
        return "<p class='empty-chart'>Sem dados suficientes para gerar o grafico.</p>"

    margin_left = 62
    margin_right = 20
    margin_top = 28
    margin_bottom = 42
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    y_padding = (max_y - min_y) * 0.08 if max_y != min_y else 1.0
    min_y -= y_padding
    max_y += y_padding

    grid = []
    for index in range(5):
        ratio = index / 4
        y = margin_top + ratio * plot_height
        value = max_y - ratio * (max_y - min_y)
        grid.append(
            f"<line x1='{margin_left}' y1='{y:.1f}' x2='{width - margin_right}' y2='{y:.1f}' class='grid' />"
        )
        grid.append(
            f"<text x='{margin_left - 10}' y='{y + 4:.1f}' class='axis-label' text-anchor='end'>{fmt(value, 2)}</text>"
        )

    x_labels = []
    for index in range(5):
        ratio = index / 4
        x = margin_left + ratio * plot_width
        value = min_x + ratio * (max_x - min_x)
        x_labels.append(
            f"<text x='{x:.1f}' y='{height - 12}' class='axis-label' text-anchor='middle'>{fmt(value, 1)}</text>"
        )

    paths = []
    legend = []
    for legend_index, (label, color, points) in enumerate(valid_series):
        path_points = []
        for x_value, y_value in points:
            x = normalize(x_value, min_x, max_x, margin_left, width - margin_right)
            y = normalize(y_value, min_y, max_y, height - margin_bottom, margin_top)
            path_points.append(f"{x:.1f},{y:.1f}")

        paths.append(
            f"<polyline points='{' '.join(path_points)}' fill='none' stroke='{color}' "
            f"stroke-width='2.2' stroke-linejoin='round' stroke-linecap='round' />"
        )
        legend_x = margin_left + legend_index * 190
        legend.append(
            f"<rect x='{legend_x}' y='8' width='12' height='12' fill='{color}' rx='2' />"
            f"<text x='{legend_x + 18}' y='18' class='legend'>{html.escape(label)}</text>"
        )

    return (
        f"<svg viewBox='0 0 {width} {height}' class='chart' role='img' "
        f"aria-label='{html.escape(title)}'>"
        f"<rect x='0' y='0' width='{width}' height='{height}' class='chart-bg' />"
        f"{''.join(grid)}"
        f"<line x1='{margin_left}' y1='{height - margin_bottom}' x2='{width - margin_right}' y2='{height - margin_bottom}' class='axis' />"
        f"<line x1='{margin_left}' y1='{margin_top}' x2='{margin_left}' y2='{height - margin_bottom}' class='axis' />"
        f"{''.join(paths)}"
        f"{''.join(legend)}"
        f"{''.join(x_labels)}"
        f"</svg>"
    )


def svg_xy_chart(rows, width=620, height=520, max_points=900):
    real_points = [
        (row.get("real_x"), row.get("real_z"))
        for row in rows
        if row.get("real_x") is not None and row.get("real_z") is not None
    ]
    shadow_points = [
        (row.get("shadow_x"), row.get("shadow_z"))
        for row in rows
        if row.get("shadow_x") is not None and row.get("shadow_z") is not None
    ]

    real_points = downsample(real_points, max_points)
    shadow_points = downsample(shadow_points, max_points)
    all_points = real_points + shadow_points
    if not all_points:
        return "<p class='empty-chart'>Sem dados suficientes para gerar a trajetoria XZ.</p>"

    margin = 54
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_z = min(point[1] for point in all_points)
    max_z = max(point[1] for point in all_points)
    pad_x = (max_x - min_x) * 0.08 if max_x != min_x else 1.0
    pad_z = (max_z - min_z) * 0.08 if max_z != min_z else 1.0
    min_x -= pad_x
    max_x += pad_x
    min_z -= pad_z
    max_z += pad_z

    def project(point):
        x_value, z_value = point
        x = normalize(x_value, min_x, max_x, margin, width - margin)
        y = normalize(z_value, min_z, max_z, height - margin, margin)
        return x, y

    def polyline(points, color):
        svg_points = [f"{project(point)[0]:.1f},{project(point)[1]:.1f}" for point in points]
        return (
            f"<polyline points='{' '.join(svg_points)}' fill='none' stroke='{color}' "
            f"stroke-width='2.2' stroke-linejoin='round' stroke-linecap='round' />"
        )

    return (
        f"<svg viewBox='0 0 {width} {height}' class='chart xy-chart' role='img' aria-label='Trajetoria XZ'>"
        f"<rect x='0' y='0' width='{width}' height='{height}' class='chart-bg' />"
        f"<line x1='{margin}' y1='{height - margin}' x2='{width - margin}' y2='{height - margin}' class='axis' />"
        f"<line x1='{margin}' y1='{margin}' x2='{margin}' y2='{height - margin}' class='axis' />"
        f"<text x='{width / 2}' y='{height - 12}' class='axis-label' text-anchor='middle'>X no Unity</text>"
        f"<text x='18' y='{height / 2}' class='axis-label vertical-label' text-anchor='middle'>Z no Unity</text>"
        f"{polyline(real_points, '#ef4444')}"
        f"{polyline(shadow_points, '#2563eb')}"
        f"<rect x='{margin}' y='16' width='12' height='12' fill='#ef4444' rx='2' />"
        f"<text x='{margin + 18}' y='26' class='legend'>Real</text>"
        f"<rect x='{margin + 95}' y='16' width='12' height='12' fill='#2563eb' rx='2' />"
        f"<text x='{margin + 113}' y='26' class='legend'>Shadow</text>"
        f"</svg>"
    )

