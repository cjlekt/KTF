"""Create the local G3 evidence package from the recorded KTF viewer runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.graphics.shapes import Circle, Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Image, PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, styles, table
from stage_d_report import video
from stage_e_report import process_samples
from stage_g_report import describe, read_gpu, verified_runs


def overlap_map(root, capture, frame=129):
    with (root / "shell-pairs.jsonl").open(encoding="utf-8") as stream:
        data = [json.loads(line) for line in stream]
    sets = {key: [p["point"] for p in data if p["frame"] == frame
                   and p["stage"] == key and p["type"] == "proper"]
            for key in ("skinning", "accepted")}
    model = np.memmap(capture / "positions.f32", mode="r", dtype="<f4").reshape(144, -1, 3)[frame]
    origin = np.min(model[:, :2], axis=0)
    scale = min(207 / max(1e-6, np.ptp(model[:, 0])), 190 / max(1e-6, np.ptp(model[:, 1])))
    d = Drawing(490, 227)
    for j, (name, caption) in enumerate(zip(sets, ("Скиннинг", "Принятое состояние"))):
        left = 244 * j
        d.add(Rect(left, 4, 236, 207, fillColor=colors.HexColor("#f2f5fa"), strokeColor=None))
        d.add(String(left + 8, 216, caption, fontName="KTF", fontSize=10))
        for x, y in (model[::20, :2] - origin) * scale:
            d.add(Circle(left + 12 + x, 10 + y, 0.45,
                         fillColor=colors.HexColor("#a4b5c7"), strokeColor=None))
        for x, y in (np.asarray(sets[name])[:, :2] - origin) * scale:
            d.add(Circle(left + 12 + x, 10 + y, 1.0,
                         fillColor=colors.HexColor("#be3429"), strokeColor=None))
    return d


def build(root, revision, encoder, g2_archive=None):
    control = verified_runs(root / "control/threads-12")
    variants = {n: verified_runs(root / f"adaptive/threads-{n:02d}") for n in (6, 8, 12)}
    if len(control) != 1 or not variants[12]:
        raise ValueError("Need fresh control and adaptive replay")
    ref_capture = control[0][0] / "capture"
    ref_poses = [r["pose"] for r in control[0][1]]
    ref_views = (ref_capture / "views.jsonl").read_bytes()
    for records in variants.values():
        for folder, rows in records:
            if [r["pose"] for r in rows] != ref_poses or (folder / "capture/views.jsonl").read_bytes() != ref_views:
                raise ValueError(f"Replay mismatch in {folder}")
    groups = {"control12": control, **{f"adaptive{n}": records for n, records in variants.items()}}
    summary = {key: [describe(folder, rows) for folder, rows in group] for key, group in groups.items()}
    with (root / "comparison.json").open("x", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    with (root / "frames.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(("configuration", "run", "frame", "ms", "cpu_ms", "candidates_peak",
                         "prefix_attempted", "prefix_accepted", "crossings", "edge_max"))
        for mode, records in groups.items():
            for folder, rows in records:
                for row in rows:
                    solver, stage = row["solver"], row["solver"].get("stage_g2", {})
                    profile = solver["stage_f"]
                    writer.writerow((mode, folder.name, row["frame"], row["ms"], profile["process_cpu_ms"],
                                     profile["peak_ccd_candidates"], stage.get("prefix_attempts"),
                                     stage.get("prefix_accepted"), row["output"]["crossings"],
                                     row["output"]["edge"][-1]))
    new_capture = variants[12][0][0] / "capture"
    if encoder:
        video(encoder, ref_capture, root / "control.mp4", 12, "%03d-front.png")
        video(encoder, new_capture, root / "adaptive.mp4", 12, "%03d-front.png")
    stages = json.loads((root / "shell-stages.json").read_text(encoding="utf-8"))
    counts = {(r["frame"], r["stage"]): r["counts"].get("proper", 0) for r in stages["frames"]}
    recovery = json.loads((root / "recovery/repair.json").read_text(encoding="utf-8"))
    css = styles()

    def p(value, kind="BodyText"):
        return paragraph(css, value, kind)

    diagnosis = [["Кадр", "Скиннинг", "Опора", "Принятое / экран"]]
    for frame in (0, 25, 36, 129, 143):
        diagnosis.append([str(frame), str(counts[frame, "skinning"]), str(counts[frame, "support"]),
                          f"{counts[frame, 'accepted']} / {counts[frame, 'visible']}"])
    story = [
        p("KTF 2.0 · глобальный контакт", "Title"),
        p(f"ЭТАП G3  /  experiment/ktf-v2  /  {revision}  /  контроль f4581a0", "Caption"),
        p("Intel Core i5-12400F, Radeon RX 6600 XT, Windows 11. В таблице показаны строгие пересечения "
          "внутри ребра и грани по всей импортированной сетке. Промежуточные итерации Newton здесь не сняты."),
        table(css, diagnosis),
        p("Карта пересечений, кадр 129", "Heading2"),
        overlap_map(root, ref_capture),
        p("Ортогональная проекция XY по измеренным координатам. Красные точки обозначают пересечения. "
          "Серая сетка на карте представлена выборкой вершин.", "Caption"),
        PageBreak(), p("Копия исходной геометрии и полный IPC", "Heading1"),
        p(f"В исходной сетке найдено {recovery['before_hits']} пересечения вокруг вершины "
          f"{recovery['vertex']} правого указательного пальца. В отдельной копии вершина "
          f"смещена на {recovery['displacement']:.6f} единицы модели. Длины прилегающих рёбер "
          f"изменились максимум на {100*recovery['maximum_relative_change_incident_edges']:.2f}%, "
          f"самопересечений осталось {recovery['after_hits']}."),
        p("Полный режим использует тот же IPC Toolkit. LBVH отбирает потенциальные пары по всей сетке, "
          "а барьер рассчитывается по активным контактам. Исходная модель остаётся отдельным файлом."),
    ]
    recovered = root / "shell_recovered/000-front.png"
    if recovered.is_file():
        story += [Image(str(recovered), width=478, height=478*2/3),
                  p("Реальный кадр отдельного испытания полного IPC на восстановленной копии. "
                    "Целевая поза подана напрямую после нейтральной, без истории плавного сближения.", "Caption")]
    full_shell = root / "whole-shell-single-pose.json"
    if full_shell.is_file():
        result = json.loads(full_shell.read_text(encoding="utf-8"))
        story += [
            table(css, [
                ["Пересечения / максимум ребра", "Шаг / пик RSS CCD", "Контакты / пик кандидатов"],
                [f"{result['intersections']} / {result['maximum_edge_ratio']:.2f}×",
                 f"{result['ms']/1000:.1f} с / {result['peak_rss_mib']:.0f} МиБ",
                 f"{result['contacts']:,} / {result['peak_candidates']:,}"],
            ]),
            p(f"Смещение относительно целевой скелетной опоры RMS {result['target_rms']:.3f} "
              f"единицы модели, зазор {result['gap']:.7f}. Качество деформации и стоимость расчёта "
              "выходят за пределы критериев для включения режима."),
        ]
    timings = [["Режим / повторы", "Медиана / P95 / кадр 129, мс", "CPU / пик RSS CCD"]]
    for key, stats in summary.items():
        if not stats:
            continue
        timings.append([f"{key} / {len(stats)}",
                        f"{median(r['step'][0] for r in stats):.1f} / "
                        f"{median(r['step'][1] for r in stats):.1f} / "
                        f"{median(r['step_129'] for r in stats):.1f}",
                        f"{median(r['cpu_sum_ms'] for r in stats)/1000:.1f} с / "
                        f"{max(r['ccd_peak_rss_mib'] for r in stats):.1f} МиБ"])
    story += [PageBreak(), p("Адаптивный префикс CCD", "Heading1"), table(css, timings),
              p("Стратегия проверяет величину команды скелета и первую итерацию Newton. Длина короткого "
                "интервала зависит от размера движения и ограничена диапазоном 0,76–0,86. "
                "Если раннее столкновение не подтверждается, IPC проверяет весь сегмент."),
              plot([[(r["frame"], r["ms"]) for r in group[0][1]] for group in (control, variants[12])]),
              p("По оси X номер позы, по оси Y время шага в мс. Синий — полный CCD, зелёный — адаптивный.", "Caption")]
    abrupt = root / "frame129-whole-shell.json"
    if abrupt.is_file():
        peak = [["Кадр 129 / проход", "Кандидаты CCD", "Пересечения всей поверхности"]]
        for row in json.loads(abrupt.read_text(encoding="utf-8")):
            label = "Полный CCD" if row["mode"] == "control" else "Адаптивный"
            peak.append([f"{label} / {row['run']}", f"{row['frame129_candidates']:,}", str(row["shell_129"])])
        story.append(table(css, peak))
    story += [PageBreak(), p("Сравнение на той же модели", "Heading1")]
    for ident, label in (("036-fold.png", "Подмышечная зона при −120°"),
                         ("129-front.png", "Резкая перестановка, кадр 129")):
        story.append(comparison(css, ref_capture, new_capture, ident, label,
                                ("Полный CCD", "Адаптивный префикс"), 225))

    samples = process_samples(control[0][0])
    gpu = read_gpu(control[0][0] / "gpu-samples.jsonl")
    story += [PageBreak(), p("Нагрузка на контрольном прогоне", "Heading1"),
              p("Потоки CPU с приростом времени между опросами", "Heading2"),
              plot([[(s["elapsed_ms"]/1000, s["cpu_active_threads"]) for s in samples]]),
              p("Рабочий набор процесса, МиБ", "Heading2"),
              plot([[(s["elapsed_ms"]/1000, s["working_set"]/2**20) for s in samples]])]
    if gpu:
        story += [PageBreak(), p("Отрисовка GPU и память", "Heading1"),
                  p("Загрузка движка 3D процесса, %", "Heading2"), plot([[(r[0], r[1]) for r in gpu]]),
                  p("Выделенная память GPU, МиБ", "Heading2"), plot([[(r[0], r[2]) for r in gpu]])]
    if g2_archive:
        with (g2_archive / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            reduced = [(int(row["frame"]), int(row["min_reduced_dofs"])) for row in csv.DictReader(stream)
                       if row["mode"] == "integration" and row["min_reduced_dofs"]]
        if reduced:
            story += [PageBreak(), p("Сокращение размерности · архив G2", "Heading1"),
                      plot([[(0, 68862), (143, 68862)], reduced]),
                      p("Синий — полная система, зелёный — минимум степеней свободы на кадре. "
                        "Архивный прогон одновременно проверял префикс на тех же входных координатах.", "Caption"),
                      p("Приняты 1142 из 2119 сокращённых направлений, отклонены 977. "
                        "Медиана линейной стадии выросла примерно со 100 до 232 мс. "
                        "Изолированные замеры сборки проекции, восстановления направления, полной "
                        "невязки и повторного PCG в G3 не выполнены.")]
    notes = root / "verification.txt"
    if notes.is_file():
        story += [PageBreak(), p("Результаты и ограничения", "Heading1")]
        story.extend(p(line) for line in notes.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    SimpleDocTemplate(str(root / "KTF-v2-G3.pdf"), pagesize=A4, title="KTF 2.0 · этап G3",
                      leftMargin=46, rightMargin=46, topMargin=44, bottomMargin=44).build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--g2-archive", type=Path)
    args = parser.parse_args()
    build(args.root, args.revision, args.encoder, args.g2_archive)
