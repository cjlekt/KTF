"""Build the Stage D report from three paired KTF viewer runs and the editor audit."""
import argparse
import json
import subprocess
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

from architecture_report import comparison, paragraph, plot, readings, styles, table, timeline
from core_report import series_stats, summarize


def profile(run):
    rows = readings(run / "capture")
    sample_path = run / "thread-samples.jsonl"
    samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8-sig").splitlines()]
    result = summarize(rows)
    result["ui_tick_ms"] = series_stats([tick for r in rows for tick in r["ui_pending_tick_ms"]])
    result["exchange_overhead_ms"] = series_stats([
        r["solver"]["exchange_ms"] - r["solver"]["ms"] for r in rows
    ])
    result["dynamic_upload_bytes_peak"] = max(r["upload"]["dynamic_bytes"] for r in rows)
    result["static_upload_bytes_total"] = sum(r["upload"]["static_bytes"] for r in rows)
    for process in ("viewer", "python"):
        filtered = [s for s in samples if s["process"] == process]
        result[f"{process}_working_set_mib_peak"] = max(s["working_set"] for s in filtered) / 2**20
        result[f"{process}_active_threads_peak"] = max(s["cpu_active_threads"] for s in filtered)
    return rows, samples, result


def video(encoder, source, output, rate, pattern):
    subprocess.run([str(encoder), "-n", "-hide_banner", "-loglevel", "error",
                    "-framerate", str(rate), "-i", str(source / pattern), "-c:v", "libx264",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(output)], check=True)


def build(root, revision, encoder=None):
    stages = {"C": root / "control", "D": root / "compare"}
    runs = {stage: [profile(folder / f"run-{i:02d}") for i in range(1, 4)]
            for stage, folder in stages.items()}
    expected = [row["pose"] for row in runs["C"][0][0]]
    if len(expected) != 144 or any([row["pose"] for row in rows] != expected
                                  for run in runs.values() for rows, _, _ in run):
        raise ValueError("All six runs must follow the same 144-pose trajectory")
    editor = readings(root / "editor")
    if len(editor) != 6 or editor[3]["same_positions_as_previous"] is not True:
        raise ValueError("The editor replay or DSN invariant is missing")

    if encoder:
        for stage, folder in stages.items():
            video(encoder, folder / "run-01" / "capture", root / f"viewer-{stage}.mp4", 12, "%03d-front.png")
        video(encoder, root / "editor", root / "editor.mp4", 2, "%03d-editor.png")
    results = {stage: [metrics for _, _, metrics in records] for stage, records in runs.items()}
    with (root / "comparison.json").open("x", encoding="utf-8") as target:
        json.dump(results, target, indent=2, ensure_ascii=False)

    css = styles()
    def p(value, name="BodyText"):
        return paragraph(css, value, name)

    def numbers(values, digits=1):
        return " / ".join(f"{value:.{digits}f}".replace(".", ",") for value in values)

    def stats(key):
        return [[f"{stage}, прогон {i}", numbers(records[i - 1][key]),
                 str(records[i - 1]["crossings_sum"])]
                for stage, records in results.items() for i in range(1, 4)]

    labels = ("Этап C · d974423", f"Этап D · {revision}")
    story = [
        p("KTF 2.0 · перенос механик", "Title"),
        p(f"ЭТАП D  /  experiment/ktf-v2  /  {revision}", "Caption"),
        Spacer(1, 10),
        p("Редактор и просмотрщик используют одну реализацию ограниченной фоновой очереди. Редактор передаёт Core состояние сцены целиком и получает его обратно после завершения пакета. Переключатели визуальных слоёв работают с принятой поверхностью."),
        timeline(["Команда", "Ревизия\nсцены", "Очередь\nCore", "Принятая\nгеометрия", "WGPU"]),
        p("Методика", "Heading2"),
        p("Windows, Intel Core i5-12400F, Radeon RX 6600 XT. IPC Tissue, одинаковые сборочные параметры и модель с 22 954 вершинами, 45 875 треугольниками и 97 костями. Три прогона контроля, затем три прогона кандидата. По 144 упорядоченных позы на прогон. Время пересчёта исключает отдельную проверку пересечений и сохранение PNG."),
        table(css, [["Версия", "Медиана / P95 / максимум, мс", "Пересечения, сумма"]] + stats("pose_ms_median_p95_max")),
        p("Время пересчёта, первый прогон", "Heading2"),
        plot([[(row["frame"], row["ms"]) for row in run[0][0]] for run in runs.values()]),
        p("Синий — этап C. Зелёный — этап D. Горизонтальная ось — номер позы.", "Caption"),
        PageBreak(),
        p("Профиль потоков и памяти", "Heading1"),
    ]
    perf = [["Версия и прогон", "Пик RAM, UI / IPC, МиБ", "Активные потоки, UI / IPC"]]
    for stage, records in results.items():
        for i, m in enumerate(records, 1):
            perf.append([f"{stage}, прогон {i}",
                         numbers([m["viewer_working_set_mib_peak"], m["python_working_set_mib_peak"]]),
                         numbers([m["viewer_active_threads_peak"], m["python_active_threads_peak"]], 0)])
    story += [table(css, perf),
              p("Пики рабочего набора процессов приведены отдельно. Поток учитывается, когда его накопленное процессорное время выросло между выборками. Потоки TBB текущего Python-модуля измеряются, ограничение конфигурации пока предназначено для нативного адаптера.")]
    for process, title in (("viewer", "Рабочий набор просмотрщика"), ("python", "Рабочий набор IPC")):
        curves = [[(s["elapsed_ms"]/1000, s["working_set"]/2**20)
                   for s in records[0][1] if s["process"] == process] for records in runs.values()]
        story += [p(title, "Heading2"), plot(curves)]
    story += [p("Горизонтальная ось — секунды. Вертикальная — МиБ. Синий — этап C. Зелёный — этап D.", "Caption"),
              PageBreak(), p("Контакт и обмен с IPC", "Heading1")]
    physics = [["Версия и прогон", "Растяжение −120°, глубина, зазор", "Обмен сверх IPC, медиана"]]
    for stage, records in results.items():
        for i, m in enumerate(records, 1):
            physics.append([f"{stage}, прогон {i}",
                            numbers([m["first_minus_120_edge_ratio"], m["penetration_max"], m["minimum_gap"]], 6),
                            f"{m['exchange_overhead_ms'][0]:.2f} мс"])
    story += [table(css, physics),
              p("Растяжение — отношение длины ребра к исходной. Глубина и зазор указаны в единицах модели. Зазор — минимальное значение из контактной диагностики IPC. Время обмена сверх IPC включает передачу, кодирование JSON, разбор ответа и работу с буфером координат."),
              p(f"На первом прогоне этапа D WGPU получил до {results['D'][0]['dynamic_upload_bytes_peak']:,} байт динамических атрибутов на позу. Статический атрибутный поток суммарно передал {results['D'][0]['static_upload_bytes_total']:,} байт. Счётчики фиксируют полезную нагрузку приложения."),
              p("Интервалы UI при ожидании IPC", "Heading2"),
              table(css, [["Версия", "Медиана / P95 / максимум, мс", "Пересечения, сумма"]] + stats("ui_tick_ms")),
              p("Это интервалы между обновлениями цикла UI, измеренные в аудите. Вывод кадров монитором и полная задержка от ввода здесь не измеряются."),
              PageBreak(), p("Одинаковые позы и ракурсы", "Heading1")]
    first = [folder / "run-01" / "capture" for folder in stages.values()]
    for name, caption in (
        ("025-contact.png", "XYZ 0 / −80 / −65°. Сближение руки и корпуса."),
        ("036-fold.png", "XYZ 0 / −80 / −120°. Крупный план подмышки."),
        ("036-grid.png", "XYZ 0 / −80 / −120°. Диагностика сетки."),
    ):
        story.append(comparison(css, *first, name, caption, labels))
    story += [PageBreak(), p("Проверка анимационного редактора", "Heading1")]

    # Each image is captured by the WGPU editor. Use the same paired layout as the viewer.
    dsn_on = root / "editor" / "002-editor.png"
    dsn_off = root / "editor" / "003-editor.png"
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, Table
    def panel(path):
        w, h = ImageReader(str(path)).getSize()
        return Image(str(path), width=239, height=239*h/w)
    story += [Table([[p("DSN включён"), p("DSN выключен")],
                     [panel(dsn_on), panel(dsn_off)]], colWidths=[250, 250]),
              p("Кадр 5. Полный массив физических координат совпал при переключении DSN. Затем редактор воспроизвёл кадр 8 и вернулся к кадру 2."),
              p("Тесты и открытые ограничения", "Heading2")]
    for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            story += [p(line), Spacer(1, 5)]
    with (root / "KTF-v2-D.pdf").open("xb") as output:
        SimpleDocTemplate(output, title="KTF 2.0 — этап D", pagesize=A4,
                          leftMargin=47, rightMargin=47, topMargin=46, bottomMargin=42).build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args()
    build(args.root, args.revision, args.ffmpeg)
