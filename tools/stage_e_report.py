"""Generate the native IPC benchmark report from local KTF captures."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, readings, styles, table, timeline
from core_report import series_stats
from stage_d_report import video


BUDGETS = (1, 2, 4, 6, 8, 12)


def runs(folder):
    found = []
    for run in sorted(folder.glob("run-*")):
        capture = run / "capture"
        if not (capture / "metrics.jsonl").is_file():
            continue
        records = readings(capture)
        if len(records) == 144:
            found.append((run, records))
    return found


def process_samples(run):
    return [json.loads(line) for line in (run / "thread-samples.jsonl").read_text(
        encoding="utf-8-sig").splitlines()]


def coordinate_comparison(coords, reference):
    points = np.memmap(coords, dtype="<f4", mode="r", shape=reference.shape)
    frame_rms, frame_max = [], []
    for native, python_pose in zip(points, reference):
        distance = np.linalg.norm(native.astype(np.float64) - python_pose, axis=1)
        frame_rms.append(float(np.sqrt(np.mean(distance*distance))))
        frame_max.append(float(np.max(distance)))
    worst = int(np.argmax(frame_max))
    return {"max_coordinate_rms": max(frame_rms), "max_coordinate_offset": frame_max[worst],
            "worst_frame": worst}


def summarized(run, rows, reference):
    stats = [r["solver"] for r in rows]
    samples = process_samples(run)
    viewer = [sample for sample in samples if sample["process"] == "viewer"]
    python = [sample for sample in samples if sample["process"] == "python"]
    metrics = {
        "pose_ms": series_stats([r["ms"] for r in rows]),
        "math_ms": series_stats([s["ms"] for s in stats]),
        "exchange_ms": series_stats([s["exchange_ms"] - s["ms"] for s in stats]),
        "wait_ms": median(s.get("wait_ms", 0.0) for s in stats),
        "queue_ms": median(s.get("queue_ms", 0.0) for s in stats),
        "boundary_ms": median(s["transport"].get("boundary_ms", 0.0) for s in stats),
        "boundary_copies": stats[0]["transport"].get("boundary_copies"),
        "boundary_bytes": stats[0]["transport"].get("boundary_copy_bytes"),
        "tracked_growths": sum(s["transport"]["tracked_capacity_growths"] for s in stats),
        "contacts_at_120": stats[36]["contacts"],
        "edge_at_120": rows[36]["output"]["edge"][-1],
        "crossings": sum(r["output"]["crossings"] for r in rows),
        "penetration_max": max(r["output"]["depth"] for r in rows),
        "max_native_participants": max(s.get("native_peak_participants", 0) for s in stats),
        "max_observed_viewer_threads": max(m["cpu_active_threads"] for m in viewer),
        "max_observed_python_threads": max((m["cpu_active_threads"] for m in python), default=0),
        "viewer_rss_mib": max(m["working_set"] for m in viewer) / 2**20,
        "python_rss_mib": (max(m["working_set"] for m in python) / 2**20) if python else None,
    }
    coords = run / "capture" / "positions.f32"
    if reference is not None and coords.is_file():
        metrics.update(coordinate_comparison(coords, reference))
    return metrics


def render(root, revision, encoder, strict):
    py = runs(root / "control")
    configurations = {n: runs(root / "native" / f"threads-{n:02d}") for n in BUDGETS}
    count = sum(map(len, configurations.values()))
    if not py or not count or strict and any(len(records) < 3 for records in configurations.values()):
        raise ValueError("Missing required 144-pose runs")
    expected = [r["pose"] for r in py[0][1]]
    for records in (py, *configurations.values()):
        for _, rows in records:
            if [r["pose"] for r in rows] != expected:
                raise ValueError("The pose sequence differs from the Python control")
    coord_path = py[0][0] / "capture" / "positions.f32"
    reference = (np.memmap(coord_path, dtype="<f4", mode="r",
                           shape=(144, py[0][1][0]["vertices"], 3)) if coord_path.is_file() else None)
    baseline = [summarized(run, rows, None) for run, rows in py]
    native = {n: [summarized(run, rows, reference) for run, rows in records]
              for n, records in configurations.items()}
    if reference is not None:
        for budget, records in configurations.items():
            if len(records) < 2:
                continue
            paths = [run / "capture" / "positions.f32" for run, _ in records]
            if all(path.is_file() for path in paths):
                first = np.memmap(paths[0], dtype="<f4", mode="r", shape=reference.shape)
                for index, path in enumerate(paths[1:], 1):
                    native[budget][index]["repeat_vs_first"] = coordinate_comparison(path, first)
    examples = next(records for n, records in reversed(list(configurations.items())) if records)
    python_capture, native_capture = py[0][0] / "capture", examples[0][0] / "capture"
    if encoder:
        video(encoder, python_capture, root / "python.mp4", 12, "%03d-front.png")
        video(encoder, native_capture, root / "native.mp4", 12, "%03d-front.png")
    report = {"python": baseline, "native": native}
    memory_case = runs(root / "memory-repeat")
    if reference is not None and memory_case:
        path = memory_case[0][0] / "capture" / "positions.f32"
        if path.is_file():
            report["python_repeat_vs_first"] = coordinate_comparison(path, reference)
    with (root / "comparison.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)

    def med(rows, key, index=None):
        return median(r[key] if index is None else r[key][index] for r in rows)

    css = styles()
    def p(s, kind="BodyText"):
        return paragraph(css, s, kind)

    all_rows = [("Python", baseline)] + [(str(n), values) for n, values in native.items()]
    timing = [["Потоки / прогоны", "Медиана / P95 / максимум, мс", "Пересечения, сумма"]]
    threads = [["Бюджет / прогоны", "Пик экземпляров TBB / потоков процесса", "Пик RAM, МиБ"]]
    payload = [["Бюджет", "Математика / данные / ожидание, мс", "Копии и рост буферов"]]
    for label, values in all_rows:
        if not values:
            timing.append([label, "Нет завершённого прогона", "—"])
            continue
        timing.append([f"{label} / {len(values)}",
                       f"{med(values, 'pose_ms', 0):.1f} / {med(values, 'pose_ms', 1):.1f} / "
                       f"{max(x['pose_ms'][2] for x in values):.1f}", str(sum(x["crossings"] for x in values))])
        activity = (str(max(x["max_observed_python_threads"] for x in values)) if label == "Python"
                    else str(max(x["max_native_participants"] for x in values)))
        ram = max(x["viewer_rss_mib"] for x in values)
        child = f" + {max(x['python_rss_mib'] or 0 for x in values):.0f} IPC" if label == "Python" else ""
        threads.append([f"{label} / {len(values)}", f"{activity} / {max(x['max_observed_viewer_threads'] for x in values)}",
                        f"{ram:.0f}{child}"])
        duration = (med(values, "exchange_ms", 0) if label == "Python" else med(values, "boundary_ms"))
        copies = values[0]["boundary_copies"]
        label_copies = f"{copies} преобразования XYZ на шаг" if copies is not None else "счётчика копий Python нет"
        payload.append([label, f"{med(values, 'math_ms', 0):.2f} / {duration:.3f} / {med(values, 'wait_ms'):.3f}",
                        f"{label_copies}. Росты именованных буферов за прогон: {med(values, 'tracked_growths'):.0f}."])

    first_native = next(values for values in reversed(list(native.values())) if values)
    offsets = [v["max_coordinate_offset"] for rows in native.values() for v in rows if "max_coordinate_offset" in v]
    rms = [v["max_coordinate_rms"] for rows in native.values() for v in rows if "max_coordinate_rms" in v]
    story = [
        p("KTF 2.0 · нативный IPC", "Title"),
        p(f"ЭТАП E  /  experiment/ktf-v2  /  {revision}  /  IPC Toolkit 1.6.1", "Caption"),
        timeline(["Скелетная\nопора", "Core", "C ABI", "IPC Toolkit", "Принятый\nкадр"]),
        p(f"Завершено {count} из 18 нативных прогонов. Каждый использует одну и ту же последовательность из 144 поз и реальные кадры импортированного просмотрщика. Контрольные прогоны Python используют комплект IPC Toolkit той же версии."),
        p("Полное время принятого шага", "Heading2"),
        table(css, timing),
        p("Медиана шага по бюджету, мс", "Heading2"),
        plot([[(n, med(v, "pose_ms", 0)) for n, v in native.items() if v]]),
        p("Горизонтальная ось — предельное число потоков. Показана медиана медиан повторов. Максимум в таблице — наибольший замер среди повторов.", "Caption"),
        PageBreak(),
        p("Бюджет, данные и память", "Heading1"),
        table(css, threads),
        p("Нативная колонка показывает наблюдавшихся участников арены oneTBB. Активность процесса Windows фиксируется по приросту CPU-времени между выборками. Общий процесс включает UI и WGPU. Независимые пики Python и UI приведены отдельно."),
        p("Компоненты шага", "Heading2"),
        table(css, payload),
        p("Для Python время данных включает передачу и разбор JSON. Для native показано время преобразований f32↔f64. Замеры роста относятся к именованным буферам, а число внутренних выделений Eigen, Toolkit и SciPy не покрыто. Ожидание нативного бэкенда включает резерв ресурсов и вход в арену."),
        PageBreak(),
        p("Активность потоков и рабочий набор", "Heading1"),
    ]
    control_samples = process_samples(py[0][0])
    native_samples = process_samples(examples[0][0])
    for key, divisor, title in (("cpu_active_threads", 1, "Потоки с приростом CPU-времени"),
                                ("working_set", 2**20, "Рабочий набор, МиБ")):
        story += [p(title, "Heading2"),
                  plot([[(s["elapsed_ms"]/1000, s[key]/divisor) for s in control_samples if s["process"] == "python"],
                        [(s["elapsed_ms"]/1000, s[key]/divisor) for s in native_samples if s["process"] == "viewer"]])]
    story += [
        p("Горизонтальная ось — секунды прогона. Синий — отдельный процесс Python IPC. Зелёный — общий процесс нативного IPC, интерфейса и WGPU.", "Caption"),
    ]
    memory_rows = memory_case[0][1] if memory_case else py[0][1]
    if any(r["solver"].get("memory_probe") for r in memory_rows):
        phase = {}
        for row in memory_rows:
            for name, values in (row["solver"].get("memory_probe") or {}).items():
                current = phase.setdefault(name, [0, 0])
                current[:] = [max(previous, actual) for previous, actual in zip(current, values[:2])]
        phases = {"start": "Начало шага", "before_hessian": "Перед гессианом",
                  "toolkit_hessians": "После гессианов Toolkit", "assembled_matrix": "После сборки системы",
                  "after_cg": "После CG", "after_ccd": "После CCD",
                  "line_search": "Поиск шага", "validation": "Проверка выхода"}
        story += [p("Python IPC по этапам", "Heading2"),
                  table(css, [["Фаза", "Рабочий набор, МиБ", "Private Commit, МиБ"]] +
                        [[phases[name], f"{v[0]/2**20:.1f}", f"{v[1]/2**20:.1f}"] for name, v in phase.items()]),
                  p("Это наблюдаемые максимумы на границах фаз. Привязка временного пика к конкретному аллокатору требует профиля вызовов.", "Caption")]
        events = [(row["frame"], name, peak / 2**20) for row in memory_rows
                  for name, peak in (row["solver"].get("memory_peaks") or [])]
        if events:
            result = max(enumerate(events), key=lambda item: (item[1][2], -item[0]))[1]
            story.append(p(f"Первое наблюдение максимума рабочего набора {result[2]:.1f} МиБ за этот прогон: кадр {result[0]}, «{phases[result[1]]}»."))
    story += [
        PageBreak(),
        p("Состояния и визуальная проверка", "Heading1"),
    ]
    if offsets:
        story.append(p(f"По сохранённым f32-кадрам максимальное отличие одной вершины от Python составляет {max(offsets):.6g} единицы модели, наибольшее RMS по всей поверхности — {max(rms):.6g}."))
    if deviations := [v["repeat_vs_first"]["max_coordinate_offset"] for rows in native.values()
                      for v in rows if "repeat_vs_first" in v]:
        story.append(p(f"В повторах с одинаковым бюджетом максимальное расхождение с первым нативным прогоном составляет {max(deviations):.6g} единицы модели."))
    if repeated := report.get("python_repeat_vs_first"):
        story.append(p(f"Два прогона Python различались максимум на {repeated['max_coordinate_offset']:.6g} единицы модели."))
    story += [
        p(f"При первом −120° отношение длин рёбер составило {baseline[0]['edge_at_120']:.4f} в Python и {first_native[0]['edge_at_120']:.4f} в выбранном нативном прогоне."),
        comparison(css, python_capture, native_capture, "025-contact.png", "XYZ 0 / −80 / −65°. Контакт.",
                   ("Python IPC", "Нативный IPC"), width=210),
        comparison(css, python_capture, native_capture, "036-fold.png", "XYZ 0 / −80 / −120°. Сжатие.",
                   ("Python IPC", "Нативный IPC"), width=210),
        comparison(css, python_capture, native_capture, "036-grid.png", "XYZ 0 / −80 / −120°. Сетка.",
                   ("Python IPC", "Нативный IPC"), width=210),
        PageBreak(), p("Проверки и пределы измерений", "Heading1")
    ]
    for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            story.append(p(line))
    with (root / "KTF-v2-E.pdf").open("xb") as output:
        SimpleDocTemplate(output, title="KTF 2.0 — этап E", pagesize=A4, leftMargin=47,
                          rightMargin=47, topMargin=46, bottomMargin=42).build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    render(args.root, args.revision, args.ffmpeg, not args.partial)
