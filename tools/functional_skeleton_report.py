"""Build a local, reproducible report from fixed-pose KAF viewer captures."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, SimpleDocTemplate

from anatomical_core_report import read_jsonl
from architecture_report import comparison, paragraph, plot, styles, table, timeline


def triangle_conditioning(capture):
    faces = np.fromfile(capture / "faces.u32", dtype="<u4").reshape(-1, 3)
    rest = np.fromfile(capture / "rest.f32", dtype="<f4").reshape(-1, 3).astype(float)
    neutral = np.memmap(capture / "positions.f32", dtype="<f4", mode="r").reshape(-1, len(rest), 3)[0]
    triplets = rest[faces]
    edges = triplets - np.roll(triplets, -1, axis=1)
    lengths = np.linalg.norm(edges, axis=2)
    area2 = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    quality = area2 / np.maximum(lengths.max(axis=1)**2, np.finfo(float).tiny)
    records = []
    for i in np.flatnonzero(quality < 1e-4):
        a, b, c = triplets[i]
        e1, e2 = b-a, c-a
        length = np.linalg.norm(e1)
        tangent = np.array([[length, np.dot(e1, e2)/length], [0., area2[i]/length]])
        angles = [np.degrees(np.arctan2(area2[i], -np.dot(edges[i, (k-1) % 3], edges[i, k])))
                  for k in range(3)]
        offset = np.linalg.norm(neutral[faces[i]].astype(float) - triplets[i], axis=1)
        records.append({"face": int(i), "vertices": faces[i].tolist(), "area": area2[i]/2,
                        "condition_2": float(np.linalg.cond(tangent)),
                        "minimum_angle_deg": float(min(angles)),
                        "edge_ratio": float(lengths[i].max()/lengths[i].min()),
                        "neutral_vertex_error": float(offset.max())})
    return records


def read_groups(root, core, previous_g4):
    control = core / "supports"
    observations = next(r for r in json.loads((previous_g4 / "control-metrics.json").read_text(encoding="utf-8"))
                        if r["capture"] == "dqs")
    groups = [(control, observations["frames"])]
    for filename in ("surface-metrics.json", "refined-metrics.json"):
        path = root / filename
        if path.is_file():
            for run in json.loads(path.read_text(encoding="utf-8")):
                groups.append((root / run["capture"], run["frames"]))
    compare_views = lambda cap: [row for row in read_jsonl(cap / "views.jsonl")
                                 if row["view"] in ("front", "rear", "side", "support-rear")]
    same = compare_views(control)
    for cap, frames in groups:
        if [r["pose"] for r in frames] != [r["pose"] for r in observations["frames"]]:
            raise ValueError(f"Pose sequence differs in {cap}")
        if compare_views(cap) != same:
            raise ValueError(f"Fixed camera views differ in {cap}")
        for name in ("rest.f32", "faces.u32"):
            if (cap / name).read_bytes() != (control / name).read_bytes():
                raise ValueError(f"Geometry differs in {cap}")
    return groups


def kinematic_metrics(capture, reference):
    rows = read_jsonl(capture / "skeleton-diagnostics.jsonl")
    ref_rows = read_jsonl(reference / "skeleton-diagnostics.jsonl")
    constraints = []
    for row, ref in zip(rows, ref_rows):
        authored = {joint["id"]: joint for joint in ref["rig"]["joints"]}
        current = {joint["id"]: joint for joint in row["rig"]["joints"]}
        for chain in row["girdle"]["chains"]:
            if chain["pose"] is None:
                continue
            expected = np.asarray(authored[chain["arm"]]["axes"])
            actual = np.asarray(current[chain["arm"]]["axes"])
            difference = float(np.linalg.norm(expected[1:] - actual[1:]))
            angle_error = float(np.degrees(2*np.arcsin(min(1., difference/(2*np.sqrt(2)))) ))
            constraints.append({**chain["pose"], "frame": row["frame"], "side": chain["side"],
                                "angle_error_deg": angle_error,
                                "center_shift": float(np.linalg.norm(actual[0] - expected[0])),
                                "solve_ms": row["girdle"]["elapsed_ms"]})
    return {"binding_ms": rows[0]["girdle"]["binding_ms"],
            "attachments": [c["attachment_count"] for c in rows[0]["girdle"]["chains"]],
            "max_length_error": max(r["length_error"] for r in constraints),
            "max_orientation_error_deg": max(r["angle_error_deg"] for r in constraints),
            "max_center_shift": max(r["center_shift"] for r in constraints),
            "max_slide_angle_deg": max(abs(r["slide_angle_deg"]) for r in constraints),
            "max_acromial_residual": max(r["acromial_residual"] for r in constraints),
            "median_solve_ms": median(r["solve_ms"] for r in constraints),
            "rows": constraints}


def wrap_comparison(root, css):
    reference, history, direct = (root / n for n in ("wrap-reference", "wrap-history", "wrap-direct"))
    if not (direct / "000-front.png").is_file():
        return []
    poses = read_jsonl(history / "metrics.jsonl")
    if [r["pose"] for r in poses] != [r["pose"] for r in read_jsonl(reference / "metrics.jsonl")]:
        raise ValueError("Wrap experiment used different pose commands")
    if (reference / "views.jsonl").read_bytes() != (history / "views.jsonl").read_bytes():
        raise ValueError("Wrap experiment used different cameras")
    direct_pose = np.fromfile(direct / "positions.f32", dtype="<f4").reshape(-1, 3)
    jumps, direct_errors = [], []
    for folder in (reference, history):
        positions = np.fromfile(folder / "positions.f32", dtype="<f4").reshape(len(poses), -1, 3)
        jumps.append(np.linalg.norm(np.diff(positions, axis=0), axis=2).max(axis=1))
        direct_errors.append(float(np.linalg.norm(positions[6] - direct_pose, axis=1).max()))
    rows = [["Режим", "Скачок 180° → −179°", "Разница с прямой командой −179°"]]
    for label, jump, error in zip(("Заданная дуга", "Дуга с историей"), jumps, direct_errors):
        rows.append([label, f"{jump[5]:.5f}", f"{error:.5f}"])
    with (root / "wrapped-arc.json").open("x", encoding="utf-8") as file:
        json.dump({"max_displacement": [j.tolist() for j in jumps], "direct_difference": direct_errors}, file)
    return [
        PageBreak(), paragraph(css, "Переход угла через границу ±180°", "Heading1"), table(css, rows),
        paragraph(css, "В одном сеансе контрольная и экспериментальная цепи получают одинаковую "
                  "последовательность из 11 команд. Для прямой команды используется свежая сцена. "
                  "Разница показывает зависимость поверхности от уже пройденной дуги."),
        plot([[(i + 1, float(v)) for i, v in enumerate(jump)] for jump in jumps]),
        paragraph(css, "Ось Y — максимальное смещение вершины между соседними командами. "
                  "Синий — дуга, зелёный — дуга с историей.", "Caption"),
        comparison(css, reference, history, "006-front.png", "Одинаковая команда −179° после 180°.",
                   ("Заданная дуга", "Эксперимент с историей"), 234),
    ]


def build(root, core, previous_g4, revision):
    groups = read_groups(root, core, previous_g4)
    control = groups[0][0]
    weak = triangle_conditioning(control)
    summary = {}
    for capture, frames in groups:
        times = [r["ms"] for r in read_jsonl(capture / "metrics.jsonl")]
        summary[capture.name] = {
            "intersections": sum(r["proper"] for r in frames),
            "median_ms": median(times), "p95_ms": float(np.percentile(times, 95)), "max_ms": max(times),
            "selected": [frames[i] for i in (0, 34, 78, 79, 80, 81)],
        }
        if capture != control:
            summary[capture.name].update(kinematic_metrics(capture, control))
    with (root / "functional-summary.json").open("x", encoding="utf-8") as file:
        json.dump({"groups": summary, "weak_triangles": weak}, file, ensure_ascii=False, indent=2)
    with (root / "conditioning.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=weak[0])
        writer.writeheader()
        writer.writerows(weak)

    css = styles()
    p = lambda value, kind="BodyText": paragraph(css, value, kind)
    labels = ["DQS, контроль", "Кинематика", "Кинематика с привязкой", "С областью работы"]
    costs = [["Вариант", "Медиана / P95, мс", "82 позы · сумма пересечений"]]
    for label, data in zip(labels, summary.values()):
        costs.append([label, f"{data['median_ms']:.3f} / {data['p95_ms']:.3f}", str(data["intersections"])])
    poses = [["Поза", "Контроль / кинематика", "Привязка / с областью работы"]]
    for index, label in [(34, "Y 180°"), (78, "Z −60°"), (79, "Z −65°"), (80, "Z −120°")]:
        values = [f"{rows[index]['proper']} ({rows[index]['edge_max']:.2f}×)" for _, rows in groups]
        poses.append([label, " / ".join(values[:2]), " / ".join(values[2:])])
    constraints = [["Режим", "Ошибка длины / осей", "Сдвиг / остаток акромиона"]]
    for label, row in zip(labels[1:], list(summary.values())[1:]):
        constraints.append([label, f"{row['max_length_error']:.2e} / {row['max_orientation_error_deg']:.5f}°",
                            f"{row['max_center_shift']:.4f} / {row['max_acromial_residual']:.4f}"])
    story = [
        p("KAF · Функциональный плечевой пояс", "Title"),
        p(f"ПРОМЕЖУТОЧНЫЙ ОТЧЁТ / G4.6-A–G4.6-C / {revision} / контроль ed2350a", "Caption"),
        p("Одна импортированная модель, 22 954 вершины, 45 875 треугольников. Опыты без IPC "
          "сопоставлены с архивом исходного DQS на 82 командах. Контроль зафиксирован до блока."),
        timeline(["Ручная\nкоманда", "Грудная\nопора", "Ключица\nи лопатка", "Скиннинг", "Проверка\nгеометрии"]),
        p("Пересечения всей сетки и максимум длины ребра", "Heading2"), table(css, poses),
        p("Время позы без рендера и записи диагностик", "Heading2"), table(css, costs),
        p("Сумма включает тренировочные и стрессовые позы. Четыре исходных пересечения "
          "присутствуют в нейтральной позе. Один повтор на режим ограничивает выводы о скорости.", "Caption"),
        PageBreak(), p("Геометрия ключиц и лопаток в KAF", "Heading1"),
    ]
    for name, title in (("000-support-front.png", "Спереди · зелёным показаны шесть квадов каждой ключицы"),
                        ("000-support-rear.png", "Сзади · золотые лопатки и суставные центры")):
        path = root / "quad-supports" / name
        width, height = ImageReader(str(path)).getSize()
        story += [Image(str(path), width=392, height=392*height/width), p(title, "Caption")]
    story += [PageBreak(), p("Ограничения плечевой цепи", "Heading1"), table(css, constraints),
              p("Длина сегмента контролируется проекцией на сферу грудино-ключичного сустава. "
                "Угловая компенсация сохраняет направление плечевой кости, центр может ограниченно сдвигаться. "
                "Грудная стенка аппроксимирована эллиптическим участком. Остаток акромиона показывает "
                "невыполненную долю пространственной команды."),
              comparison(css, control, groups[-1][0], "080-support-rear.png",
                         "Одинаковая команда X=0°, Y=−80°, Z=−120° и задний ракурс.",
                         ("Контроль", "Локальная помощь и привязка"), 234),
              plot([[(r["frame"], r["proper"]) for r in frames] for _, frames in groups]),
              p("Число пересечений по позам · контроль, кинематика, привязка и итоговая область работы.", "Caption"),
              PageBreak(), p("Плохо обусловленные треугольники", "Heading1")]
    weak_table = [["Грань", "Число обусловленности", "Мин. угол, град.", "Ошибка нейтрали"]]
    for row in weak:
        weak_table.append([str(row["face"]), f"{row['condition_2']:.3g}", f"{row['minimum_angle_deg']:.3g}",
                           f"{row['neutral_vertex_error']:.3g}"])
    story += [table(css, weak_table), p("Метрики рассчитаны в f64 по сохранённым координатам f32. "
                                       "Слабая геометрическая опора усиливает погрешность даже в нейтрали. "
                                       "Таблица не меняет связность или контакт.")]
    grid = groups[-1][0] / "080-grid.png"
    width, height = ImageReader(str(grid)).getSize()
    story += [Image(str(grid), width=392, height=392*height/width),
              p("Растяжение и сжатие на итоговой экспериментальной опоре при −120°.", "Caption")]
    story += wrap_comparison(root, css)
    story += [PageBreak(), p("Результаты проверки и состояние этапа", "Heading1")]
    story.extend(p(line) for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip())
    SimpleDocTemplate(str(root / "KTF-v2-G4.6-G4.7-Functional-Skeleton.pdf"), pagesize=A4,
                      leftMargin=46, rightMargin=46, topMargin=44, bottomMargin=44,
                      title="KAF · Функциональный плечевой пояс").build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("core", type=Path)
    parser.add_argument("g4", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    build(args.root, args.core, args.g4, args.revision)
