import html
from datetime import datetime

from .charts import fmt, svg_line_chart, svg_xy_chart
from .metrics import build_analysis


def pct(value, total):
    if total <= 0:
        return "0.0%"
    return f"{100.0 * value / total:.1f}%"


def table(headers, rows, numeric_columns=None):
    numeric_columns = numeric_columns or set()
    head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_rows = []

    for row in rows:
        cells = []
        for index, value in enumerate(row):
            class_name = " class='num'" if index in numeric_columns else ""
            cells.append(f"<td{class_name}>{html.escape(str(value))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def build_metric_rows(analysis):
    return [
        ["X", fmt(analysis["error_x"]["mean"]), fmt(analysis["error_x"]["mae"]), fmt(analysis["error_x"]["rmse"]), fmt(analysis["error_x"]["median"]), fmt(analysis["error_x"]["min"]), fmt(analysis["error_x"]["max"]), fmt(analysis["error_x"]["std"])],
        ["Y", fmt(analysis["error_y"]["mean"]), fmt(analysis["error_y"]["mae"]), fmt(analysis["error_y"]["rmse"]), fmt(analysis["error_y"]["median"]), fmt(analysis["error_y"]["min"]), fmt(analysis["error_y"]["max"]), fmt(analysis["error_y"]["std"])],
        ["Z", fmt(analysis["error_z"]["mean"]), fmt(analysis["error_z"]["mae"]), fmt(analysis["error_z"]["rmse"]), fmt(analysis["error_z"]["median"]), fmt(analysis["error_z"]["min"]), fmt(analysis["error_z"]["max"]), fmt(analysis["error_z"]["std"])],
        ["XZ", fmt(analysis["error_xz"]["mean"]), fmt(analysis["error_xz"]["mae"]), fmt(analysis["error_xz"]["rmse"]), fmt(analysis["error_xz"]["median"]), fmt(analysis["error_xz"]["min"]), fmt(analysis["error_xz"]["max"]), fmt(analysis["error_xz"]["std"])],
        ["3D", fmt(analysis["error_3d"]["mean"]), fmt(analysis["error_3d"]["mae"]), fmt(analysis["error_3d"]["rmse"]), fmt(analysis["error_3d"]["median"]), fmt(analysis["error_3d"]["min"]), fmt(analysis["error_3d"]["max"]), fmt(analysis["error_3d"]["std"])],
    ]


def build_segment_rows(analysis):
    return [
        [
            segment["label"],
            segment["n"],
            f"{fmt(segment['time_start'])} a {fmt(segment['time_end'])}",
            fmt(segment["error_x_mean"]),
            fmt(segment["error_z_mean"]),
            fmt(segment["error_xz_mean"]),
            fmt(segment["error_xz_max"]),
        ]
        for segment in analysis["segments"]
    ]


def build_context_comparison_rows(analysis):
    rows = []
    for key in ("normal_movement", "route_change_window"):
        context = analysis[key]
        rows.append(
            [
                context["label"],
                context["total_rows"],
                pct(context["total_rows"], analysis["total_rows"]),
                fmt(context["error_xz"]["mean"]),
                fmt(context["error_xz"]["median"]),
                fmt(context["error_xz"]["max"]),
                fmt(context["error_xz"]["rmse"]),
                fmt(context["latency_total"]["mean"]),
                fmt(context["latency_total"]["median"]),
            ]
        )
    return rows


def build_route_rows(analysis):
    rows = []
    for route in analysis["route_summaries"]:
        route_indexes = ", ".join(str(value) for value in route["route_indexes"])
        change_counts = ", ".join(str(value) for value in route["route_change_counts"])
        rows.append(
            [
                route["route_name"],
                route_indexes,
                change_counts,
                route["total_rows"],
                f"{fmt(route['time_start'])} a {fmt(route['time_end'])}",
                fmt(route["error_xz"]["mean"]),
                fmt(route["error_xz"]["median"]),
                fmt(route["error_xz"]["max"]),
                fmt(route["latency_total"]["mean"]),
            ]
        )
    return rows


def build_worst_rows(analysis):
    rows = []
    for row in analysis["worst_rows"]:
        rows.append(
            [
                int(row.get("sample_index", 0)) if row.get("sample_index") is not None else "-",
                fmt(row.get("unity_time")),
                row.get("route_name") or "-",
                int(row.get("is_route_change_window", 0)) if row.get("is_route_change_window") is not None else "-",
                fmt(row.get("seconds_since_route_change")),
                fmt(row.get("real_x")),
                fmt(row.get("real_z")),
                fmt(row.get("shadow_x")),
                fmt(row.get("shadow_z")),
                fmt(row.get("error_x")),
                fmt(row.get("error_z")),
                fmt(row.get("error_xz")),
                fmt(row.get("detection_age_unity_s")),
                fmt(row.get("last_detection_confidence")),
                int(row.get("last_raw_count", 0)) if row.get("last_raw_count") is not None else "-",
            ]
        )
    return rows


def build_raw_count_rows(analysis):
    total_rows = analysis["total_rows"]
    return [
        [raw_count, count, pct(count, total_rows)]
        for raw_count, count in sorted(analysis["raw_counter"].items())
    ]


def build_charts(rows, max_points):
    return {
        "error": svg_line_chart(
            [
                ("erro XZ", "#111827", [(row.get("unity_time"), row.get("error_xz")) for row in rows]),
                ("erro X", "#ef4444", [(row.get("unity_time"), row.get("error_x")) for row in rows]),
                ("erro Z", "#2563eb", [(row.get("unity_time"), row.get("error_z")) for row in rows]),
            ],
            max_points=max_points,
            title="Erro por tempo",
        ),
        "position_x": svg_line_chart(
            [
                ("real X", "#ef4444", [(row.get("unity_time"), row.get("real_x")) for row in rows]),
                ("shadow X", "#2563eb", [(row.get("unity_time"), row.get("shadow_x")) for row in rows]),
            ],
            max_points=max_points,
            title="Posicao X por tempo",
        ),
        "position_z": svg_line_chart(
            [
                ("real Z", "#ef4444", [(row.get("unity_time"), row.get("real_z")) for row in rows]),
                ("shadow Z", "#2563eb", [(row.get("unity_time"), row.get("shadow_z")) for row in rows]),
            ],
            max_points=max_points,
            title="Posicao Z por tempo",
        ),
        "age_conf": svg_line_chart(
            [
                ("idade da deteccao", "#7c3aed", [(row.get("unity_time"), row.get("detection_age_unity_s")) for row in rows]),
                ("confianca YOLO", "#059669", [(row.get("unity_time"), row.get("last_detection_confidence")) for row in rows]),
            ],
            max_points=max_points,
            title="Latencia e confianca",
        ),
        "xy": svg_xy_chart(rows, max_points=max_points),
    }


def build_dashboard_html(csv_path, rows, max_points, outlier_threshold):
    analysis = build_analysis(rows, outlier_threshold)
    charts = build_charts(rows, max_points)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dashboard Cena 5 Homografia</title>
  <style>
    :root {{
      --bg: #f6f7fb;
      --panel: #ffffff;
      --text: #172033;
      --muted: #667085;
      --line: #e5e7eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
      line-height: 1.45;
    }}
    header {{
      padding: 28px 34px 20px;
      background: linear-gradient(135deg, #111827, #1f3b72);
      color: white;
    }}
    header h1 {{ margin: 0 0 8px; font-size: 28px; }}
    header p {{ margin: 4px 0; color: #dbeafe; }}
    main {{ padding: 24px 34px 40px; max-width: 1280px; margin: 0 auto; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    }}
    .card {{ padding: 16px; }}
    .card .label {{ color: var(--muted); font-size: 13px; }}
    .card .value {{ font-size: 27px; font-weight: 760; margin-top: 6px; }}
    .card .hint {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
    .panel {{ padding: 18px; margin: 18px 0; overflow-x: auto; }}
    .panel h2 {{ margin: 0 0 12px; font-size: 19px; }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      min-width: 680px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      color: #344054;
      background: #f9fafb;
      font-weight: 700;
    }}
    td.num {{ text-align: right; }}
    .chart {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .chart-bg {{ fill: #ffffff; }}
    .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
    .axis {{ stroke: #9ca3af; stroke-width: 1.2; }}
    .axis-label {{ fill: #667085; font-size: 12px; }}
    .legend {{ fill: #344054; font-size: 13px; font-weight: 650; }}
    .vertical-label {{ transform: rotate(-90deg); transform-origin: center; }}
    .note {{ color: var(--muted); font-size: 13px; margin-top: 8px; }}
    @media (max-width: 960px) {{
      .cards, .two-col {{ grid-template-columns: 1fr; }}
      main, header {{ padding-left: 18px; padding-right: 18px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Dashboard Cena 5 Homografia</h1>
    <p>Arquivo analisado: <strong>{html.escape(csv_path.name)}</strong></p>
    <p>Gerado em: {html.escape(generated_at)}</p>
  </header>

  <main>
    <section class="cards">
      <div class="card"><div class="label">Amostras</div><div class="value">{analysis["total_rows"]}</div><div class="hint">linhas validas no CSV</div></div>
      <div class="card"><div class="label">Duracao</div><div class="value">{fmt(analysis["duration"], 2)} s</div><div class="hint">baseado em unity_time</div></div>
      <div class="card"><div class="label">Erro XZ medio</div><div class="value">{fmt(analysis["error_xz"]["mean"])}</div><div class="hint">distancia planar media</div></div>
      <div class="card"><div class="label">Erro XZ mediano</div><div class="value">{fmt(analysis["error_xz"]["median"])}</div><div class="hint">menos sensivel a outliers</div></div>
      <div class="card"><div class="label">Erro XZ medio normal</div><div class="value">{fmt(analysis["normal_movement"]["error_xz"]["mean"])}</div><div class="hint">is_route_change_window = 0</div></div>
      <div class="card"><div class="label">Erro XZ maximo</div><div class="value">{fmt(analysis["error_xz"]["max"])}</div><div class="hint">{analysis["outlier_count"]} amostras acima de {fmt(outlier_threshold, 2)}</div></div>
      <div class="card"><div class="label">Latencia total media</div><div class="value">{fmt(analysis["normal_movement"]["latency_total"]["mean"])} s</div><div class="hint">media no movimento normal</div></div>
      <div class="card"><div class="label">Confianca media YOLO</div><div class="value">{fmt(analysis["confidence"]["mean"])}</div><div class="hint">media de last_detection_confidence</div></div>
      <div class="card"><div class="label">Frames sem deteccao</div><div class="value">{analysis["missing_count"]}</div><div class="hint">{pct(analysis["missing_count"], analysis["total_rows"])} das amostras</div></div>
    </section>

    <section class="panel">
      <h2>Resumo estatistico dos erros</h2>
      {table(["Eixo", "Media assinada", "MAE", "RMSE", "Mediana", "Min", "Max", "Desvio padrao"], build_metric_rows(analysis), numeric_columns=set(range(1, 8)))}
      <p class="note">MAE usa modulo do erro. A media assinada ajuda a identificar tendencia direcional do shadow em relacao ao cubo real.</p>
    </section>

    <section class="panel">
      <h2>Comparacao por contexto de movimento</h2>
      {table(["Contexto", "Amostras", "%", "Erro XZ medio", "Erro XZ mediano", "Erro XZ max", "Erro XZ RMSE", "Latencia media", "Latencia mediana"], build_context_comparison_rows(analysis), numeric_columns={1, 2, 3, 4, 5, 6, 7, 8})}
      <p class="note">Movimento normal usa is_route_change_window = 0. Janela apos troca/reset usa is_route_change_window = 1 e ajuda a isolar os picos gerados pelo teleporte entre caminhos.</p>
    </section>

    <section class="panel">
      <h2>Resumo por rota</h2>
      {table(["Rota", "route_index", "route_change_count", "Amostras", "Intervalo unity_time", "Erro XZ medio", "Erro XZ mediano", "Erro XZ max", "Latencia media"], build_route_rows(analysis), numeric_columns={1, 2, 3, 5, 6, 7, 8})}
    </section>

    <section class="panel"><h2>Erro ao longo do tempo</h2>{charts["error"]}</section>

    <section class="two-col">
      <section class="panel"><h2>Trajetoria no plano XZ</h2>{charts["xy"]}</section>
      <section class="panel">
        <h2>Deteccoes brutas por amostra</h2>
        {table(["last_raw_count", "Quantidade", "Percentual"], build_raw_count_rows(analysis), numeric_columns={0, 1, 2})}
        <p class="note">last_raw_count = 0 indica que o shadow manteve a ultima posicao conhecida porque nao houve deteccao nova naquele instante.</p>
      </section>
    </section>

    <section class="panel"><h2>Posicao X: real vs shadow</h2>{charts["position_x"]}</section>
    <section class="panel"><h2>Posicao Z: real vs shadow</h2>{charts["position_z"]}</section>
    <section class="panel"><h2>Latencia e confianca</h2>{charts["age_conf"]}</section>

    <section class="panel">
      <h2>Erro por trecho da execucao</h2>
      {table(["Trecho", "Amostras", "Intervalo unity_time", "Erro X medio", "Erro Z medio", "Erro XZ medio", "Erro XZ max"], build_segment_rows(analysis), numeric_columns={1, 3, 4, 5, 6})}
    </section>

    <section class="panel">
      <h2>Maiores erros encontrados</h2>
      {table(["sample", "tempo", "rota", "janela_reset", "s_desde_reset", "real_x", "real_z", "shadow_x", "shadow_z", "erro_x", "erro_z", "erro_xz", "idade", "conf", "raw"], build_worst_rows(analysis), numeric_columns={0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14})}
    </section>
  </main>
</body>
</html>
"""


def write_dashboard(csv_path, rows, output_path, max_points, outlier_threshold):
    html_text = build_dashboard_html(csv_path, rows, max_points, outlier_threshold)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
