"""Build the local Stage G2 report from archived measurements and one combined audit."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, readings, styles, table
from stage_d_report import video
from stage_g_report import describe, verified_runs


def load(folder, name):
    file = folder / name
    return json.loads(file.read_text(encoding="utf-8-sig")) if file.is_file() else None


def render(root, archive, revision, encoder):
    reference = verified_runs(archive / "swept/threads-12")
    prefix = verified_runs(root / "prefix/threads-12")
    integration = verified_runs(root / "integration-fixed/threads-12")
    if len(reference) != 3 or not prefix:
        raise ValueError("Reference or prefix measurements unavailable")
    poses = [r["pose"] for r in reference[0][1]]
    cameras = (reference[0][0] / "capture/views.jsonl").read_bytes()
    for run, rows in reference + prefix + integration:
        if [r["pose"] for r in rows] != poses or (run / "capture/views.jsonl").read_bytes() != cameras:
            raise ValueError(f"Different replay input: {run}")

    groups = {"stage_g": reference, "prefix": prefix, "integration": integration}
    summary = {mode: [describe(run, rows) for run, rows in records] for mode, records in groups.items()}
    diagnostic_rows = []
    diagnostic_file = root / "integration-fixed/threads-12/run-01/capture/metrics.jsonl"
    if diagnostic_file.is_file():
        diagnostic_rows = readings(diagnostic_file.parent)
    sample = [r["solver"]["stage_g2"] for r in diagnostic_rows]
    summary["reduction"] = {
        "recorded_poses": len(sample),
        "completed_viewer": bool(integration),
        "min_dofs": min((s["min_reduced_dofs"] for s in sample), default=None),
        "full_dofs": sample[0]["full_dofs"] if sample else None,
        "peak_reduced_nnz": max((s["peak_reduced_nnz"] for s in sample), default=None),
        **{key: sum(s[key] for s in sample) for key in
           ("reduced_attempts", "reduced_accepted", "prefix_attempts", "prefix_accepted")},
    }
    summary["whole_shell"] = load(root, "whole-shell.json")
    summary["prefix_whole_shell"] = load(root, "prefix-whole-shell.json")
    summary["gpu"] = load(root, "gpu-aabb.json")
    with (root / "comparison.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
    with (root / "frames.csv").open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("mode", "repeat", "frame", "ms", "cpu_ms", "candidates", "edge_max",
                         "crossings", "depth", "gap", "min_reduced_dofs", "accepted_reduced"))
        for mode, records in groups.items():
            for rep, (_, rows) in enumerate(records, 1):
                for row in rows:
                    solver = row["solver"]
                    profile = solver["stage_f"]
                    stats = solver.get("stage_g2", {})
                    writer.writerow((mode, rep, row["frame"], row["ms"], profile["process_cpu_ms"],
                                     profile["peak_ccd_candidates"], row["output"]["edge"][-1],
                                     row["output"]["crossings"], row["output"]["depth"], solver["gap"],
                                     stats.get("min_reduced_dofs"), stats.get("reduced_accepted")))

    ref_capture = reference[0][0] / "capture"
    prefix_capture = prefix[0][0] / "capture"
    if encoder:
        for name, capture in (("control", ref_capture), ("prefix", prefix_capture)):
            video(encoder, capture, root / f"{name}.mp4", 12, "%03d-front.png")
        if integration:
            video(encoder, integration[0][0] / "capture", root / "integration.mp4", 12, "%03d-front.png")

    css = styles()

    def p(value, kind="BodyText"):
        return paragraph(css, value, kind)

    def metric(mode, key):
        return median(row[key] for row in summary[mode])

    performance = [["Показатель", "Этап G", "Префикс CCD"]]
    for title, key in (("Кадр 129, мс", "step_129"),
                       ("Крупнейший проход Broad + CCD, мс", "frame_129_broad_ccd"),
                       ("Пик кандидатов на траектории", "ccd_candidates_peak"),
                       ("Пик рабочего набора CCD, МиБ", "ccd_peak_rss_mib"),
                       ("CPU-время на 144 позы, с", "cpu_sum_ms")):
        scale = 1000. if key == "cpu_sum_ms" else 1.
        performance.append([title, f"{metric('stage_g', key)/scale:,.1f}",
                            f"{metric('prefix', key)/scale:,.1f}"])
    for label, idx in (("Медиана шага, мс", 0), ("P95 шага, мс", 1)):
        performance.append([label] + [f"{median(r['step'][idx] for r in summary[mode]):.1f}"
                                      for mode in ("stage_g", "prefix")])

    story = [
        p("KTF 2.0 · структурная оптимизация", "Title"),
        p(f"ЭТАП G2  /  experiment/ktf-v2  /  {revision}  /  эталон a7fdb39", "Caption"),
        p(f"Сопоставлены три архивных прогона этапа G и {len(prefix)} прогона префиксного CCD "
          "по 144 позы при бюджете 12 потоков. Intel Core i5-12400F, AMD Radeon RX 6600 XT, Windows 11."),
        table(css, performance),
        p("Время физического шага по кадрам, мс", "Heading2"),
        plot([[(r["frame"], r["ms"]) for r in group[0][1]] for group in (reference, prefix)]),
        p("Синий — контроль, зелёный — префикс CCD. По оси X номер позы.", "Caption"),
        PageBreak(), p("Сокращение поиска столкновений", "Heading1"),
        p("Для больших шагов Newton строится консервативный LBVH на первых 80% линейного сегмента. "
          "IPC получает исходные траектории и ограничение поискового интервала. Префикс принимается "
          "только при обнаруженном раннем контакте. Иначе проверяется полный шаг."),
        p("Кадр 129. Число кандидатов по проходам CCD, млн", "Heading2"),
        plot([[(i, b["candidates"] / 1e6) for i, b in enumerate(group[0][1][129]["solver"]["stage_f"]["batches"], 1)]
              for group in (reference, prefix)]),
        p("Синий — контроль, зелёный — префикс CCD. Сравнение на одинаковых позах.", "Caption"),
        p(f"Остаточные пересечения в полосах IPC в префиксных прогонах — "
          f"{sum(x['crossings'] for x in summary['prefix'])}. "
          f"Максимальное растяжение на кадре 129 — {max(x['edge_129'] for x in summary['prefix']):.3f}."),
        PageBreak(), p("Контакт на импортированной модели", "Heading1"),
    ]
    for filename, title in (("036-fold.png", "Подмышечная зона при −120°"),
                            ("129-front.png", "Резкое движение, кадр 129")):
        story.append(comparison(css, ref_capture, prefix_capture, filename, title,
                                ("Эталон G", "Префикс CCD"), width=228))

    story += [PageBreak(), p("Адаптивная система и проверка всей поверхности", "Heading1")]
    counts = summary["reduction"]
    if counts["recorded_poses"]:
        story += [p(f"Записано поз — {counts['recorded_poses']}. Размер задачи менялся с "
                    f"{counts['full_dofs']} до {counts['min_dofs']} переменных. "
                    f"Приняты {counts['reduced_accepted']} из {counts['reduced_attempts']} "
                    f"сокращённых решений. Подтверждённых ранних шагов CCD — "
                    f"{counts['prefix_accepted']} из {counts['prefix_attempts']}."),
                  p("Активные вершины и их соседи сохраняют отдельные переменные. Группы пассивных вершин "
                    "делят общий приращённый сдвиг. Каждый кандидат решения проверяется по полной невязке."),
                  plot([[(r["frame"], r["solver"]["stage_g2"][key]) for r in diagnostic_rows]
                        for key in ("full_dofs", "min_reduced_dofs")]),
                  p("Синий — полное число переменных. Зелёный — минимальное число переменных попытки.", "Caption")]
    shell = summary["whole_shell"]
    if shell:
        rows = [["Кадр", "Эталон G", "Префикс CCD", "Префикс и сокращение"]]
        prefix_hits = {row["frame"]: row.get("experiment", {}).get("proper_edge_face", "—")
                       for row in (summary["prefix_whole_shell"] or {}).get("frames", [])}
        for row in shell["frames"]:
            rows.append([str(row["frame"]), str(row["baseline"]["proper_edge_face"]),
                         str(prefix_hits.get(row["frame"], "—")),
                         str(row.get("experiment", {}).get("proper_edge_face", "—"))])
        story += [p("Проверка всей поверхности без масок", "Heading2"), table(css, rows),
                  p("Учтены попадания внутрь ребра и грани. Граничные и вырожденные случаи приведены в JSON.",
                    "Caption")]

    story += [PageBreak(), p("GPU и стабильность", "Heading1")]
    gpu = summary["gpu"]
    if gpu:
        story += [p(f"WGPU Compute на {gpu['adapter']} ({gpu['backend']}). Проверено {gpu['vertices']:,} "
                    "консервативных границ на сохранённых координатах поз 128 и 129."),
                  table(css, [["Путь", "Медиана, мс"]] + [[label, f"{median(gpu[key]):.3f}"]
                    for key, label in (("cpu_ms", "CPU"),
                                       ("gpu_resident_with_fence_ms", "GPU с синхронизацией"),
                                       ("gpu_upload_dispatch_readback_ms", "GPU с обменом"))]),
                  p(f"Размер массива в одном направлении — {gpu['transfer_bytes_each_way']:,} байт. "
                    "Измерены границы вершин f32, а не перенос CCD на GPU.", "Caption")]
    notes = root / "verification.txt"
    if notes.is_file():
        story.extend(p(line) for line in notes.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    output = root / "KTF-v2-G2.pdf"
    if output.exists():
        raise FileExistsError(output)
    SimpleDocTemplate(str(output), pagesize=A4, title="KTF 2.0 · этап G2",
                      leftMargin=46, rightMargin=46, topMargin=44, bottomMargin=44).build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--encoder", type=Path)
    args = parser.parse_args()
    render(args.root, args.archive, args.revision, args.encoder)
