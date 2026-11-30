"""Report paired KTF Stage G viewer captures without publishing model data."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, readings, styles, table
from core_report import series_stats
from stage_d_report import video
from stage_e_report import coordinate_comparison, process_samples, runs


MODES = {"control": "Эталон F", "temporal": "Временной фильтр", "refit": "Refit",
         "stream": "Потоковый CCD", "packed": "Компактный CCD", "swept": "Компактный CCD + swept refit"}
BUDGETS = (6, 8, 12)
FLAG = {"refit": "refit", "temporal": "temporal", "stream": "stream_ccd", "packed": "packed_ccd"}
EXPECTED = {mode: {flag} for mode, flag in FLAG.items()}
EXPECTED["swept"] = {"packed_ccd", "swept_refit"}
FLAG_NAMES = set(FLAG.values()) | {"swept_refit"}
MIB = 2**20


def describe(run, rows):
    solvers = [row["solver"] for row in rows]
    phases = [s["stage_f"] for s in solvers]
    samples = process_samples(run)
    abrupt = phases[129]
    peak_batch = max(abrupt["batches"], key=lambda batch: batch["candidates"])
    return {
        "step": series_stats([r["ms"] for r in rows]),
        "cpu_sum_ms": sum(p["process_cpu_ms"] for p in phases),
        "max_active_viewer_threads": max(s["cpu_active_threads"] for s in samples),
        "broad_ccd": median(p["exclusive_ms"]["broad"] + p["exclusive_ms"]["ccd_narrow"] for p in phases),
        "sampled_rss_mib": max(s["working_set"] for s in samples) / MIB,
        "ccd_peak_rss_mib": max(p["peak_rss_after_ccd"] for p in phases) / MIB,
        "ccd_candidates_peak": max(p["peak_ccd_candidates"] for p in phases),
        "peak_candidate_mib": max(p["peak_candidate_bytes"] for p in phases) / MIB,
        "ccd_output_allocations": sum(p["ccd_output_allocations"] for p in phases),
        "csr_growths": sum(p["hessian_growths"] for p in phases),
        "crossings": sum(r["output"]["crossings"] for r in rows),
        "max_depth": max(r["output"]["depth"] for r in rows),
        "min_gap": min(s["gap"] for s in solvers if s["gap"] is not None),
        "max_contacts": max(s["contacts"] for s in solvers),
        "max_newton": max(p["iterations"] for p in phases),
        "median_residual": median(s["gradient_before_last_step"] for s in solvers),
        "max_edge": max(r["output"]["edge"][-1] for r in rows),
        "edge_129": rows[129]["output"]["edge"][-1],
        "edge_36": rows[36]["output"]["edge"][-1],
        "step_129": rows[129]["ms"],
        "ui_p95": series_stats([ms for row in rows for ms in row["ui_pending_tick_ms"]])[1],
        "frame_129_broad_ccd": peak_batch["broad_ms"] + peak_batch["narrow_ms"],
        "frame_129_batch": peak_batch,
    }


def activity(capture, destination):
    """Classify the accepted scene offline; never deactivate solver vertices."""
    rows = readings(capture)
    rest = np.fromfile(capture / "rest.f32", dtype="<f4").reshape(-1, 3).astype(np.float64)
    points, support = (
        np.memmap(capture / file, mode="r", dtype="<f4", shape=(len(rows), len(rest), 3))
        for file in ("positions.f32", "support.f32")
    )
    edges = np.fromfile(capture / "edges.u32", dtype="<u4").reshape(-1, 2)
    contact = np.fromfile(capture / "contact-edges.u32", dtype="<u4")
    scale = np.linalg.norm(np.ptp(rest, axis=0))
    a, b = edges.T
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    valid = length > scale * 1e-4
    active = np.zeros(len(rest), dtype=bool)
    before = np.zeros_like(rest)
    result = []
    for i, current in enumerate(points):
        motion = current.astype(np.float64) - points[max(0, i - 1)]
        speed = np.linalg.norm(motion, axis=1) / scale
        acceleration = np.linalg.norm(motion - before, axis=1) / scale
        before = motion
        driving = np.linalg.norm(support[i] - support[max(0, i - 1)], axis=1) / scale
        relative_edge_error = np.zeros_like(length)
        relative_edge_error[valid] = np.abs(np.linalg.norm(current[a[valid]] - current[b[valid]], axis=1)
                                           / length[valid] - 1)
        strain = np.zeros(len(rest))
        np.maximum.at(strain, a, relative_edge_error)
        np.maximum.at(strain, b, relative_edge_error)
        score = np.maximum.reduce((speed / 0.002, acceleration / 0.003,
                                   driving / 0.002, strain / 0.08))
        active = (score >= 1) | (active & (score >= 0.5))
        transition = score >= 0.5
        transition[a[active[b]]] = True
        transition[b[active[a]]] = True
        if rows[i]["solver"]["contacts"] > 0:
            transition[contact] = True
        transition &= ~active
        n, m = np.count_nonzero(active), np.count_nonzero(transition)
        result.append([i, int(n), int(m), int(len(rest) - n - m)])
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "active", "transition", "passive"))
        writer.writerows(result)
    return result


def read_gpu(path):
    if not path.is_file():
        return []
    return [
        (row["elapsed_ms"] / 1000,
         sum(e["UtilizationPercentage"] for e in row["engines"] if "engtype_3D" in e["Name"]),
         sum(v["DedicatedUsage"] for v in row["memory"]) / MIB,
         sum(v["SharedUsage"] for v in row["memory"]) / MIB)
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines())
        if row["memory"] or row["engines"]
    ]


def verified_runs(folder):
    accepted = []
    for run, frames in runs(folder):
        status_file = run / "completion.json"
        if status_file.is_file():
            status = json.loads(status_file.read_text(encoding="utf-8-sig"))
            if status.get("exit_code") != 0 or status.get("frames") != len(frames):
                continue
        accepted.append((run, frames))
    return accepted


def collect(root, archive, partial):
    groups, stats = {}, {}
    reference_poses = None
    for budget in BUDGETS:
        control = verified_runs(root / "control" / f"threads-{budget:02d}")
        if len(control) != 3:
            control = runs(root / "reference-f" / f"threads-{budget:02d}")
        if len(control) != 3:
            control = runs(archive / "parallel" / f"threads-{budget:02d}")
        if not control:
            if not partial:
                raise ValueError(f"Missing control budget {budget}")
            continue
        ref_run, ref_rows = control[0]
        camera = (ref_run / "capture/views.jsonl").read_bytes()
        poses = [frame["pose"] for frame in ref_rows]
        if reference_poses is None:
            reference_poses = poses
        reference = np.memmap(ref_run / "capture/positions.f32", mode="r", dtype="<f4",
                              shape=(144, ref_rows[0]["vertices"], 3))
        for mode in MODES:
            records = control if mode == "control" else verified_runs(root / mode / f"threads-{budget:02d}")
            if mode == "swept" and len(records) != 3:
                retry = verified_runs(root / "swept-retry" / f"threads-{budget:02d}")
                if retry:
                    records = retry
            if not partial and (mode not in ("temporal", "stream") or budget == 12) and len(records) != 3:
                raise ValueError(f"Missing repeats: {mode} / {budget}")
            if not records:
                continue
            groups[mode, budget] = records
            details = stats.setdefault(mode, {}).setdefault(budget, [])
            for run, rows in records:
                if [row["pose"] for row in rows] != reference_poses:
                    raise ValueError(f"Pose sequence differs: {run}")
                if (run / "capture/views.jsonl").read_bytes() != camera:
                    raise ValueError(f"Camera settings differ: {run}")
                if mode in EXPECTED:
                    for row in rows:
                        flags = row["solver"]["stage_g"]
                        observed = {k for k in FLAG_NAMES if flags.get(k, False)}
                        if observed != EXPECTED[mode]:
                            raise ValueError(f"Unexpected solver flags in {run}: {flags}")
                data = describe(run, rows)
                data["run"] = str(run)
                data["coordinates"] = coordinate_comparison(run / "capture/positions.f32", reference)
                details.append(data)
    return groups, stats


def render(root, archive, revision, encoder, partial, output):
    groups, stats = collect(root, archive, partial)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.json").open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2, ensure_ascii=False)
    with (output / "frames.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("mode", "budget", "repeat", "pose_id", "step_ms", "cpu_ms", "contacts",
                         "ccd_stencils", "ccd_max_candidates", "broad_ms", "ccd_ms",
                         "crossings", "depth", "gap", "edge_max", "iterations", "residual"))
        for (mode, budget), records in groups.items():
            for i, (_, rows) in enumerate(records, 1):
                for row in rows:
                    solver, quality = row["solver"], row["output"]
                    p = solver["stage_f"]
                    writer.writerow((mode, budget, i, row["frame"], row["ms"], p["process_cpu_ms"],
                                     solver["contacts"], p["ccd_stencils"], p["peak_ccd_candidates"],
                                     p["exclusive_ms"]["broad"], p["exclusive_ms"]["ccd_narrow"],
                                     quality["crossings"], quality["depth"], solver["gap"],
                                     quality["edge"][-1], p["iterations"], solver["gradient_before_last_step"]))

    picked = next(mode for mode in ("swept", "packed", "stream", "refit", "temporal") if (mode, 12) in groups)
    control_capture = groups["control", 12][0][0] / "capture"
    new_capture = groups[picked, 12][0][0] / "capture"
    if (control_capture / "views.jsonl").read_bytes() != (new_capture / "views.jsonl").read_bytes():
        raise ValueError("Camera settings differ")
    if encoder:
        for (mode, budget), records in groups.items():
            if budget == 12:
                video(encoder, records[0][0] / "capture", output / f"{mode}.mp4", 12, "%03d-front.png")
        bimanual = runs(root / "bimanual" / "threads-12")
        if bimanual:
            video(encoder, bimanual[0][0] / "capture", output / "bimanual.mp4", 12, "%03d-front.png")
        if (root / "editor" / "005-editor.png").is_file():
            video(encoder, root / "editor", output / "editor.mp4", 2, "%03d-editor.png")

    css = styles()
    def p(value, kind="BodyText"):
        return paragraph(css, value, kind)
    keys = sorted(groups, key=lambda key: (key[1], list(MODES).index(key[0])))

    def values(mode, budget, key):
        return [r[key] for r in stats[mode][budget]]

    def median_key(mode, budget, key):
        return median(values(mode, budget, key))

    timings = [["Режим / потоки / повторы", "Медиана / P95 / пик, мс", "CPU / P95 интерфейса"]]
    memory = [["Режим / потоки", "Пик RSS, МиБ: опрос / CCD", "Кандидаты / массив, МиБ"]]
    quality = [["Режим / потоки", "Пересечения / глубина / зазор", "Ребро №129 / пик / Δ позиций"]]
    for mode, budget in keys:
        runs_ms = values(mode, budget, "step")
        label = f"{MODES[mode]} / {budget}"
        timings.append([f"{label} / {len(runs_ms)}", f"{median(x[0] for x in runs_ms):.1f} / "
                        f"{median(x[1] for x in runs_ms):.1f} / {max(x[2] for x in runs_ms):.1f}",
                        f"{median_key(mode, budget, 'cpu_sum_ms') / 1000:.1f} с / "
                        f"{median_key(mode, budget, 'ui_p95'):.1f} мс"])
        memory.append([label, f"{max(values(mode, budget, 'sampled_rss_mib')):.1f} / "
                       f"{max(values(mode, budget, 'ccd_peak_rss_mib')):.1f}",
                       f"{max(values(mode, budget, 'ccd_candidates_peak')):,} / "
                       f"{max(values(mode, budget, 'peak_candidate_mib')):.1f}"])
        quality.append([label, f"{sum(values(mode, budget, 'crossings'))} / "
                        f"{max(values(mode, budget, 'max_depth')):.5f} / {min(values(mode, budget, 'min_gap')):.5f}",
                        f"{max(values(mode, budget, 'edge_129')):.3f} / {max(values(mode, budget, 'max_edge')):.3f} / "
                        f"{max(row['max_coordinate_offset'] for row in values(mode, budget, 'coordinates')):.4f}"])

    story = [
        p("KTF 2.0 · адаптивная оптимизация", "Title"),
        p(f"ЭТАП G  /  experiment/ktf-v2  /  {revision}  /  эталон 4f7bc26", "Caption"),
        p("Версия для проверки оформления по доступным прогонам.", "Caption") if partial else
        p("Сравнительный отчёт по результатам воспроизводимых прогонов.", "Caption"),
        p("Модель из 22 954 вершин, 45 875 треугольников и 97 костей. Стенд Windows 11, "
          "Intel Core i5-12400F, AMD Radeon RX 6600 XT. В каждом прогоне 144 позы в неизменном порядке. "
          "Эффект swept refit измерен добавлением к компактному режиму. Материал, трение, "
          "правило принятия шага и проверка пересечений едины."),
        table(css, timings),
        p("График полного шага при 12 потоках", "Heading2"),
        plot([[(x["frame"], x["ms"]) for x in groups[m, 12][0][1]] for m in ("control", picked)]),
        p(f"Синий — этап F. Зелёный — {MODES[picked]}. Горизонтальная ось — кадр, вертикальная — мс.", "Caption"),
        PageBreak(), p("Память при расчёте контакта", "Heading1"), table(css, memory),
    ]
    peak = [["Режим, 12 потоков", "Кадр 129, мс", "Крупнейший проход Broad + CCD, мс"]]
    for mode in MODES:
        if (mode, 12) in groups:
            peak.append([MODES[mode], f"{median_key(mode, 12, 'step_129'):.1f}",
                         f"{median_key(mode, 12, 'frame_129_broad_ccd'):.1f}"])
    abrupt = [groups[m, 12][0][1][129]["solver"]["stage_f"]["batches"] for m in ("control", picked)]
    story += [p("Опрос памяти выполняется раз в несколько секунд. Пик CCD берётся из накопленного "
                "рабочего набора процесса на границах прохода. Ёмкость массивов кандидатов измеряется отдельно."),
              p("Как хранятся кандидаты", "Heading2"),
              p("Этап F собирает полные объекты кандидатов в локальные векторы потоков и объединяет их "
                "в выходной массив. В компактном режиме локальные векторы хранят по два 32-битных индекса "
                "на пару. Узкая фаза Toolkit читает их пакетами по 256 без слияния в общий массив. "
                "Swept refit обновляет точные границы на обоих концах шага в отдельном дереве."),
              p("Внутренние выделения Toolkit и разбиения интервалов Tight Inclusion отдельно не измерены.", "Caption"),
              PageBreak(), p("Резкое движение на кадре 129", "Heading1"), table(css, peak),
              p("Потоковый проход объединяет обход листьев и CCD. Для сравнения используется сумма времени "
                "этих операций с построением дерева."),
              p("Число кандидатов, млн", "Heading2"),
              plot([[(i, x["candidates"] / 1e6) for i, x in enumerate(batches, 1)] for batches in abrupt]),
              p("Ёмкость массивов, МиБ", "Heading2"),
              plot([[(i, x["candidate_bytes"] / MIB) for i, x in enumerate(batches, 1)] for batches in abrupt]),
              p("Ось X — проход CCD. Синий — F, зелёный — эксперимент.", "Caption"),
              PageBreak(), p("Корректность и визуальное сравнение", "Heading1"),
              table(css, quality),
              p("Ребро — отношение к исходной длине. Δ — максимальное евклидово отклонение вершины "
                "от первого контрольного прогона того же бюджета. Глубина относится к проверяемым областям. "
                "Зазор — геометрическая дистанция в выбранных контактных ограничениях.", "Caption")]
    visual_pages = (
        ("Контакт и подмышечная область", (
            ("025-contact.png", "Крупный план первого контакта при −65°"),
            ("036-fold.png", "Крупный план подмышки при −120°"),
            ("036-angle45.png", "Вид под 45° при −120°"),
        )),
        ("Деформация сетки и резкое движение", (
            ("036-grid.png", "Полигональная сетка при −120°"),
            ("036-side.png", "Боковой ракурс при −120°"),
            ("129-front.png", "Резкое движение на кадре 129"),
        )),
    )
    for title, shots in visual_pages:
        story += [PageBreak(), p(title, "Heading1")]
        for name, label in shots:
            story.append(comparison(css, control_capture, new_capture, name, label,
                                    (MODES["control"], MODES[picked]), width=232))

    story += [PageBreak(), p("Нагрузка CPU и RAM", "Heading1")]
    samples = [[s for s in process_samples(capture.parent) if s["process"] == "viewer"]
               for capture in (control_capture, new_capture)]
    cpu = [[(s["elapsed_ms"] / 1000, s["cpu_active_threads"]) for s in run] for run in samples]
    memory_series = [[(s["elapsed_ms"] / 1000, s["working_set"] / MIB) for s in run] for run in samples]
    story += [p("Потоки процесса просмотрщика с приростом CPU-времени", "Heading2"),
              plot(cpu),
              p("Ось X — секунды, ось Y — потоки, работавшие с момента последнего опроса. "
                "Включает GUI и WGPU. Синий — F, зелёный — эксперимент.", "Caption"),
              p("Рабочий набор процесса", "Heading2"),
              plot(memory_series),
              p("Ось X — секунды, ось Y — МиБ. Выборочный опрос может пропустить короткий пик.", "Caption")]
    activity_folder = root / "activity" / "threads-12"
    activity_run = runs(activity_folder)
    activity_capture = activity_folder / "run-01" / "capture"
    if activity_run and (activity_capture / "support.f32").is_file():
        active = activity(activity_capture, output / "activity.csv")
        story += [PageBreak(), p("Активные области и нагрузка GPU", "Heading1"),
                  p("Оценка областей по движению, изменению опоры и деформации рёбер", "Heading2"),
                  plot([[(r[0], r[i]) for r in active] for i in (1, 2, 3)]),
                  p("Синий — активные вершины, зелёный — переходные, третий ряд — пассивные. "
                    "Показано число вершин на кадр. Применены гистерезис и одно кольцо соседей. "
                    "При контакте к переходу добавляются вершины потенциальных контактных полос. "
                    "Разметка вычислена после прогона. Невязка, CCD и нагрузка на пассивные вершины учитываются "
                    "полным решателем, а покомпонентная карта этих сигналов пока недоступна.", "Caption")]
    gpu = read_gpu(activity_capture.parent / "gpu-samples.jsonl")
    if gpu:
        story += [p("GPU и вычислительные потоки", "Heading2"),
                  plot([[(r[0], r[1]) for r in gpu]]),
                  p(f"Windows WDDM, движок 3D процесса KTF. Пик {max(r[1] for r in gpu)}%, выделенная "
                    f"память {max(r[2] for r in gpu):.0f} МиБ, общая {max(r[3] for r in gpu):.0f} МиБ. "
                    "Горизонтальная ось — секунды, вертикальная — %. Это отрисовка WGPU; IPC работает на CPU.",
                    "Caption")]
    notes = root / "verification.txt"
    if notes.is_file():
        story += [PageBreak(), p("Проверки и технические решения", "Heading1")]
        story.extend(p(line) for line in notes.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    path = output / "KTF-v2-G.pdf"
    if path.exists():
        raise FileExistsError(path)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("KTF", 8)
        canvas.drawString(46, 26, "KTF 2.0 · этап G")
        canvas.drawRightString(A4[0] - 46, 26, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, topMargin=44, bottomMargin=44,
                      leftMargin=46, rightMargin=46, title="KTF 2.0 · Этап G").build(
                          story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.root, args.archive, args.revision, args.encoder, args.partial, args.output or args.root)
