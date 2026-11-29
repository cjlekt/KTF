"""Build the Stage F comparison from complete 144-pose viewer captures."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, styles, table
from core_report import series_stats
from stage_d_report import video
from stage_e_report import coordinate_comparison, process_samples, runs

PHASES = {
    "broad": "Broad Phase",
    "narrow_discrete": "Narrow Phase, дискретная",
    "ccd_narrow": "CCD, непрерывная narrow phase",
    "energy": "Энергия",
    "gradient": "Градиент и локальные члены материала",
    "hessian": "Гессианы Toolkit",
    "assembly": "Сборка разреженной системы",
    "preconditioner": "Предобуславливание",
    "pcg": "Линейный решатель PCG",
    "line_search": "Управление Line Search",
    "validation": "Проверка итоговой геометрии",
    "other": "Прочая подготовка и измерение",
}
MODES = {"control": "Контроль", "reuse": "CSR", "parallel": "CSR + PCG"}
BUDGETS = (8, 12)


def summarized(run, rows):
    solvers = [r["solver"] for r in rows]
    detail = [s["stage_f"] for s in solvers]
    samples = process_samples(run)
    return {
        "step": series_stats([r["ms"] for r in rows]),
        "math": series_stats([s["ms"] for s in solvers]),
        "phases": {k: median(d["exclusive_ms"][k] for d in detail) for k in PHASES},
        "cpu_ms": median(d["process_cpu_ms"] for d in detail),
        "cpu_active_threads": max(s["cpu_active_threads"] for s in samples),
        "hessian_growths": sum(d["hessian_growths"] for d in detail),
        "rss_mib": max(s["working_set"] for s in samples) / 2**20,
        "crossings": sum(r["output"]["crossings"] for r in rows),
        "peak_edge_ratio": max(r["output"]["edge"][-1] for r in rows),
        "edge_at_120": rows[36]["output"]["edge"][-1],
        "max_depth": max(r["output"]["depth"] for r in rows),
        "minimum_gap": min(s["gap"] for s in solvers if s["gap"] is not None),
        "peak_contacts": max(s["contacts"] for s in solvers),
        "max_outer_iterations": max(d["iterations"] for d in detail),
        "pcg_iterations": median(d["pcg_iterations"] for d in detail),
        "residual": median(s["gradient_before_last_step"] for s in solvers),
        "max_timer_closure_error_ms": max(abs(sum(d["exclusive_ms"].values()) - s["ms"])
                                          for d, s in zip(detail, solvers)),
        "step_129": solvers[129]["stage_f"],
        "step_36": solvers[36]["stage_f"],
    }


def render(root, revision, encoder, selected):
    datasets = {mode: {n: runs(root / mode / f"threads-{n:02d}") for n in BUDGETS} for mode in MODES}
    if any(len(records) != 3 for groups in datasets.values() for records in groups.values()):
        raise ValueError("Expected three complete runs per configuration")
    reference = [r["pose"] for r in datasets["control"][12][0][1]]
    summary = {mode: {n: [] for n in BUDGETS} for mode in MODES}
    for mode, groups in datasets.items():
        for n, records in groups.items():
            first = datasets["control"][n][0]
            dimensions = (144, first[1][0]["vertices"], 3)
            positions = np.memmap(first[0] / "capture/positions.f32", dtype="<f4", mode="r", shape=dimensions)
            for run, rows in records:
                if [r["pose"] for r in rows] != reference:
                    raise ValueError("The full pose sequence differs from the control")
                metrics = summarized(run, rows)
                metrics["against_control"] = coordinate_comparison(run / "capture/positions.f32", positions)
                summary[mode][n].append(metrics)
    with (root / "comparison.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, ensure_ascii=False)

    css = styles()
    def p(content, kind="BodyText"):
        return paragraph(css, content, kind)

    def med(mode, n, key, index=None):
        rows = summary[mode][n]
        return median(row[key] if index is None else row[key][index] for row in rows)

    table_rows = [["Режим / потоки", "Шаг: медиана / P95 / максимум, мс", "Математика: медиана / P95, мс"]]
    for mode, label in MODES.items():
        for n in BUDGETS:
            rows = summary[mode][n]
            table_rows.append([f"{label} / {n}",
                               f"{med(mode,n,'step',0):.1f} / {med(mode,n,'step',1):.1f} / {max(x['step'][2] for x in rows):.1f}",
                               f"{med(mode,n,'math',0):.1f} / {med(mode,n,'math',1):.1f}"])
    story = [
        p("KTF 2.0 · математическая оптимизация", "Title"),
        p(f"ЭТАП F  /  experiment/ktf-v2  /  {revision}  /  контроль d83695d", "Caption"),
        p("Сравнение трёх вариантов на одной последовательности из 144 поз. Выполнено три повтора при каждом бюджете 8 и 12 потоков. CSR переиспользует выходную память матрицы. В режиме CSR + PCG добавлено параллельное произведение по строкам внутри той же арены oneTBB."),
        table(css, table_rows),
        p("Время шага при 12 потоках, мс", "Heading2"),
        plot([[(r["frame"], r["ms"]) for r in datasets[mode][12][0][1]]
              for mode in ("control", selected)]),
        p("Синий — контроль. Зелёный — выбранная реализация. Показаны первые повторы. Горизонтальная ось — номер позы.", "Caption"),
        PageBreak(), p("Детальный профиль", "Heading1"),
    ]
    phases = [["Стадия", "Контроль / CSR, мс, 12 потоков", "CSR + PCG, мс"]]
    for key, label in PHASES.items():
        x, y, z = (median(r["phases"][key] for r in summary[mode][12]) for mode in MODES)
        phases.append([label, f"{x:.2f} / {y:.2f}", f"{z:.2f}"])
    closure = max(r["max_timer_closure_error_ms"] for groups in summary.values()
                  for records in groups.values() for r in records)
    story += [table(css, phases),
              p(f"Таймеры взаимоисключающие. Разность суммы стадий и полного математического времени по всем позам не превышает {closure:.3f} мс. Проверка итогового состояния включает собственный поиск пересечений. PCG измеряется за вычетом отдельной стадии предобуславливания."),
              p("CPU-время и память", "Heading2")]
    performance = [["Режим / потоки", "CPU-время / RSS, мс / МиБ", "Росты итогового CSR за 144 позы"]]
    for mode, label in MODES.items():
        for n in BUDGETS:
            performance.append([f"{label} / {n}", f"{med(mode,n,'cpu_ms'):.1f} / "
                                f"{max(x['rss_mib'] for x in summary[mode][n]):.0f}",
                                str([x["hessian_growths"] for x in summary[mode][n]])])
    story += [table(css, performance),
              p("CPU-время процесса включает фоновые потоки IPC и работу окна во время шага. Росты CSR — наблюдаемое увеличение ёмкости, в том числе после сборки. Счётчик охватывает конкретный массив, а внутренний аллокатор сторонних библиотек измеряется только по доступным границам фаз.", "Caption"),
              PageBreak(), p("Кадр 129 · резкое движение и CCD", "Heading1")]
    ordinary, abrupt = (summary["control"][12][0][name] for name in ("step_36", "step_129"))
    sweep = [["Кадр", "Трафареты / проходы / мин. выделений", "Макс. набор / ёмкость, МиБ"]]
    for frame, s in ((36, ordinary), (129, abrupt)):
        sweep.append([str(frame), f"{s['ccd_stencils']:,} / {s['ccd_batches']} / {s['ccd_output_allocations']}",
                      f"{s['peak_ccd_candidates']:,} / {s['peak_candidate_bytes']/2**20:.1f}"])
    story += [table(css, sweep)]
    worst = max(abrupt["batches"], key=lambda b: b["candidates"])
    story += [p(f"Крупнейший проход кадра 129 собрал {worst['edge_edge']:,} EE и {worst['face_vertex']:,} VF. Broad phase заняла {worst['broad_ms']:.1f} мс, непрерывная narrow phase — {worst['narrow_ms']:.1f} мс."),
              p(f"Накопленный пик RSS вокруг этого прохода: {worst['rss_before']/2**20:.1f} МиБ до поиска, {worst['rss_after_broad']/2**20:.1f} МиБ после broad phase и {worst['rss_after_narrow']/2**20:.1f} МиБ после narrow phase. Выходной массив и локальные буферы потоков LBVH сосуществуют во время слияния кандидатов."),
              p("Кандидаты на отдельных CCD-проходах", "Heading2"),
              plot([[(i+1, b["candidates"]/1e6) for i,b in enumerate(s["batches"])] for s in (ordinary, abrupt)]),
              p("Горизонтальная ось — CCD-проход внутри Newton. Вертикальная ось — миллионы кандидатов. Синий — плавный кадр 36. Зелёный — резкий кадр 129.", "Caption"),
              PageBreak(), p("Визуальное сравнение", "Heading1")]
    control = datasets["control"][12][0][0] / "capture"
    elected = datasets[selected][12][0][0] / "capture"
    for frame, label in (
        ("025-contact.png", "XYZ 0 / −80 / −65°. Первый контакт."),
        ("036-fold.png", "XYZ 0 / −80 / −120°. Подмышечная зона."),
        ("036-grid.png", "XYZ 0 / −80 / −120°. Деформация сетки."),
    ):
        story.append(comparison(css, control, elected, frame, label, (MODES["control"], MODES[selected]), width=210))
    story += [PageBreak(), p("Корректность и дальнейшие эксперименты", "Heading1")]
    quality = [["Режим / потоки", "Пересечения / ребро / мин. зазор", "Контакты / Newton / мед. невязка"]]
    for mode, label in MODES.items():
        for n in BUDGETS:
            rows = summary[mode][n]
            quality.append([f"{label} / {n}", f"{sum(x['crossings'] for x in rows)} / "
                            f"{max(x['peak_edge_ratio'] for x in rows):.4f} / "
                            f"{min(x['minimum_gap'] for x in rows):.6f}",
                            f"{max(x['peak_contacts'] for x in rows)} / {max(x['max_outer_iterations'] for x in rows)} / "
                            f"{med(mode,n,'residual'):.5g}"])
    story.append(table(css, quality))
    for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            story.append(p(line))
    story += [p("Детали выбора предобуславливателя, проверки refit BVH и применимости прямых и многоуровневых решателей приведены в docs/KTF-v2-stage-f.md."),
              p("Исследования для этапа G: [Offset Geometric Contact](https://doi.org/10.1145/3731205), [Barrier-Free Elastodynamics](https://arxiv.org/abs/2512.12151), [AGIPC](https://doi.org/10.1145/3799902.3811199), [Deformation-Aware BVH](https://github.com/o1a2h/deformation-aware-bvh).")]
    with (root / "KTF-v2-F.pdf").open("xb") as output:
        SimpleDocTemplate(output, title="KTF 2.0 — этап F", pagesize=A4, leftMargin=47,
                          rightMargin=47, topMargin=46, bottomMargin=42).build(story)
    if encoder:
        for mode in MODES:
            source = datasets[mode][12][0][0] / "capture"
            video(encoder, source, root / f"{mode}.mp4", 12, "%03d-front.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--selected", choices=tuple(MODES), default="parallel")
    args = parser.parse_args()
    render(args.root, args.revision, args.ffmpeg, args.selected)
