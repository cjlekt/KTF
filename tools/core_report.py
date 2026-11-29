"""Compare the archived IPC replay and the imported viewer running KTF Core."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

from architecture_report import comparison, paragraph, plot, readings, styles, table, timeline


def series_stats(values):
    return [median(values), quantiles(values, n=20, method="inclusive")[18], max(values)]


def summarize(rows):
    return {
        "frames": len(rows),
        "pose_ms_median_p95_max": series_stats([r["ms"] for r in rows]),
        "first_minus_120_ms": rows[36]["ms"],
        "first_minus_120_edge_ratio": rows[36]["output"]["edge"][2],
        "worst_edge_ratio": max(r["output"]["edge"][2] for r in rows),
        "crossings_sum": sum(r["output"]["crossings"] for r in rows),
        "penetration_max": max(r["output"]["depth"] for r in rows),
        "minimum_gap": min(r["solver"]["gap"] for r in rows if r["solver"]["gap"] is not None),
    }


def build(baseline, folder, revision, verification):
    core = folder / "core"
    old, new = readings(baseline), readings(core)
    if len(old) != 144 or len(new) != 144 or [r["pose"] for r in old] != [r["pose"] for r in new]:
        raise ValueError("Expected the same complete 144-pose replay in both viewers")
    if any(row["revision"] != [new[0]["revision"][0], index + 1]
           for index, row in enumerate(new)):
        raise ValueError("Core did not publish monotonically ordered revisions")
    samples = [json.loads(line) for line in (folder / "thread-samples.jsonl").read_text(
        encoding="utf-8-sig").splitlines()]
    clocks = [datetime.fromisoformat(s["time"]) for s in samples]
    start = clocks[0]
    groups = sorted({s["process"] for s in samples})
    ticks = [value for row in new for value in row["ui_pending_tick_ms"]]
    measurements = {
        "control": summarize(old),
        "core": summarize(new),
        "ui_pending_tick_ms_median_p95_max": series_stats(ticks),
        "render_payload_per_pose_bytes_max": max(r["upload"]["dynamic_bytes"] for r in new),
        "render_static_bytes_sum": sum(r["upload"]["static_bytes"] for r in new),
        "frames_with_static_upload": sum(r["upload"]["static_bytes"] > 0 for r in new),
        "observed_rayon_workers_max": max(r["upload"]["rayon_workers_seen"] for r in new),
        "ipc_request_bytes_sum": sum(r["solver"]["transport"]["request_bytes"] for r in new),
        "ipc_response_bytes_sum": sum(r["solver"]["transport"]["response_bytes"] for r in new),
        "decoded_position_bytes_sum": sum(r["solver"]["transport"]["decoded_position_bytes"] for r in new),
        "ipc_tracked_capacity_growths": sum(r["solver"]["transport"]["tracked_capacity_growths"] for r in new),
        "support_ms_median_p95_max": series_stats([r["solver"]["support_ms"] for r in new]),
        "sampled_peak_by_process": {
            name: {
                "working_set_mib": max(s["working_set"] for s in samples if s["process"] == name) / 2**20,
                "active_threads": max(s["cpu_active_threads"] for s in samples if s["process"] == name),
            } for name in groups
        },
    }
    (folder / "comparison.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    a, b = measurements["control"], measurements["core"]
    css = styles()
    def p(value, name="BodyText"):
        return paragraph(css, value, name)

    rows = [["Динамика 144 поз", "Контроль 8d9594e", "KTF Core"]]
    for label, key, digits in (
        ("Время, медиана / P95 / пик, мс", "pose_ms_median_p95_max", 1),
        ("Первый шаг −120°, мс", "first_minus_120_ms", 1),
        ("Растяжение ребра при −120°", "first_minus_120_edge_ratio", 4),
        ("Макс. растяжение за движение", "worst_edge_ratio", 4),
        ("Пересечения, сумма", "crossings_sum", 0),
        ("Макс. глубина на выходе", "penetration_max", 5),
        ("Минимальный зазор IPC", "minimum_gap", 6),
    ):
        def fmt(value):
            if isinstance(value, list):
                return " / ".join(fmt(item) for item in value)
            return f"{value:.{digits}f}".replace(".", ",")
        rows.append([label, fmt(a[key]), fmt(b[key])])
    work = [
        p("KTF 2.0 · вычислительное ядро", "Title"),
        p(f"ЭТАП C  /  experiment/ktf-v2  /  {revision}", "Caption"),
        Spacer(1, 10),
        p("IPC импортированного просмотрщика выполняется в фоне. Core единолично владеет историей решателя и публикует только завершённые координаты с номером поколения сцены и шага. Прежний просмотрщик используется как контроль."),
        timeline(["Поза", "Опора", "Core / IPC", "Готовая\nгеометрия", "WGPU"]),
        p("Условия воспроизведения", "Heading2"),
        p("Windows 11, Intel Core i5-12400F, Radeon RX 6600 XT. Один риг, 22 954 вершины, 45 875 треугольников, 97 костей. Нейтральный прогрев и 144 неизменных команды в одинаковом порядке, без объединения поз. Используются прежние материальная модель IPC Tissue, настройки контактов и критерий сходимости. Производится один принятый шаг на запрос. Побитовое совпадение разных машин или бюджетов потоков не проверялось."),
        table(css, rows),
        p("Полный расчёт позы, мс", "Heading2"),
        plot([[(r["frame"], r["ms"]) for r in values] for values in (old, new)]),
        p("Синий — контроль, зелёный — Core. Замер включает построение опоры и получение результата. Независимая проверка пересечений и захват PNG измеряются отдельно.", "Caption"),
        PageBreak(),
        p("Потоки, память и передача данных", "Heading1"),
    ]
    for key, title, unit in (("cpu_active_threads", "Наблюдаемая активность потоков", "потоки"),
                             ("working_set", "Рабочий набор процессов", "МиБ")):
        divisor = 2**20 if key == "working_set" else 1
        curves = [[((clock - start).total_seconds(), sample[key] / divisor)
                   for sample, clock in zip(samples, clocks) if sample["process"] == group]
                  for group in groups]
        work.extend([p(title, "Heading2"), plot(curves),
                     p(f"Горизонтальная ось — секунды, вертикальная — {unit}. Синий — {groups[0]}, зелёный — {groups[1]}.", "Caption")])
    ui = " / ".join(f"{v:.2f}" for v in measurements["ui_pending_tick_ms_median_p95_max"])
    support = measurements["support_ms_median_p95_max"][0]
    work.extend([
        p(f"Интервалы между обновлениями UI во время ожидания IPC: {ui} мс (медиана / P95 / пик). Это интервалы цикла приложения. Показ кадров монитором и задержка ввода здесь не измерялись."),
        p(f"Опора: медиана {support:.2f} мс, один расчёт на принятую команду. WGPU: до {measurements['render_payload_per_pose_bytes_max']:,} байт динамических атрибутов на позу. Статические данные отправлены на {measurements['frames_with_static_upload']} шагах, всего {measurements['render_static_bytes_sum']:,} байт. Активных рабочих потоков Rayon при упаковке: до {measurements['observed_rayon_workers_max']}."),
        p(f"JSON: {measurements['ipc_request_bytes_sum']:,} байт запросов и {measurements['ipc_response_bytes_sum']:,} байт ответов. Рост наблюдаемых IPC-буферов за траекторию: {measurements['ipc_tracked_capacity_growths']}. Счётчики описывают конкретные буферы и маршруты передачи. Выделения парсера, TBB, VRAM и аппаратные счётчики в этот замер не входят."),
        PageBreak(),
        p("Контакт под разными нагрузками", "Heading1"),
    ])
    for name, note in (
        ("025-contact.png", "XYZ 0 / −80 / −65°. Область первого контакта."),
        ("036-fold.png", "XYZ 0 / −80 / −120°. Подмышечный залом остаётся видимым."),
        ("036-grid.png", "XYZ 0 / −80 / −120°. Диагностическая полигональная сетка."),
    ):
        work.append(comparison(css, baseline, core, name, note, ("Контроль 8d9594e", "KTF Core")))
    work += [PageBreak(), p("Тестирование и пределы миграции", "Heading1")]
    for line in verification.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            work += [p(line), Spacer(1, 5)]
    with (folder / "KTF-v2-C.pdf").open("xb") as output:
        SimpleDocTemplate(output, title="KTF 2.0 — этап C", pagesize=A4,
                          leftMargin=47, rightMargin=47, topMargin=46, bottomMargin=42).build(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("revision")
    parser.add_argument("verification", type=Path)
    args = parser.parse_args()
    build(args.baseline, args.folder, args.revision, args.verification)
