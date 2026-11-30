"""Assemble the G4 viewer comparison using local files only."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.graphics.shapes import Circle, Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, readings, styles, table
from g4_skinning import load_capture
from g3_shell_stages import intersections, topology
from stage_d_report import video
from stage_e_report import process_samples
from stage_g_report import read_gpu


def maps(root, names, frame):
    result = Drawing(490, 190)
    for column, name in enumerate(names):
        _, rest, faces, points, _ = load_capture(root / name)
        edges, _ = topology(faces)
        current = points[frame].astype(float)
        hits = [point for kind, point in intersections(current, faces, edges).values() if kind == "proper"]
        origin = rest[:, :2].min(axis=0)
        scale = min(216 / np.ptp(rest[:, 0]), 172 / np.ptp(rest[:, 1]))
        offset = np.array([column * 243 + 10, 3])
        result.add(String(float(offset[0]), 180, name, fontName="KTF", fontSize=10))
        for x, y in (current[::20, :2] - origin) * scale + offset:
            result.add(Circle(x, y, .45, fillColor=colors.HexColor("#abbdcb"), strokeColor=None))
        if hits:
            for x, y in (np.asarray(hits)[:, :2] - origin) * scale + offset:
                result.add(Circle(x, y, .9, fillColor=colors.HexColor("#b13224"), strokeColor=None))
    return result


def channel_maps(root):
    rig, rest, _, _, _ = load_capture(root / "dqs-directional")
    rows = [entry for mesh in rig["meshes"] for entry in mesh["channels"]]
    indices = [i for i, row in enumerate(rows) if row]
    values = np.asarray([rows[i][3] for i in indices])
    locations = rest[indices, :2]
    result = Drawing(490, 155)
    offset = locations.min(axis=0)
    scale = min(106 / max(np.ptp(locations[:, 0]), 1e-6), 115 / max(np.ptp(locations[:, 1]), 1e-6))
    for column, name in enumerate(("Twist", "Swing", "Вдоль кости", "Поперёк кости")):
        left = column * 122
        result.add(String(left + 8, 142, name, fontName="KTF", fontSize=10))
        for (x, y), value in zip((locations - offset)*scale, values[:, column]):
            shade = colors.Color(.14 + .24*(1.-value), .55 + .27*(1.-value), .57 + .29*(1.-value))
            result.add(Circle(left + 8 + x, 6 + y, .68, fillColor=shade, strokeColor=None))
    return result


def ipc_comparison(root, control, css):
    candidate = root / "replay-weights-profiled/run-01"
    runs = [readings(folder / "capture") for folder in (control, candidate)]
    poses = [row["pose"] for row in runs[0]]
    assert len(poses) == 144 and poses == [row["pose"] for row in runs[1]]
    assert (control / "capture/rest.f32").read_bytes() == (candidate / "capture/rest.f32").read_bytes()
    assert (control / "capture/views.jsonl").read_bytes() == (candidate / "capture/views.jsonl").read_bytes()
    table_rows = [["Вариант", "Медиана / P95, мс", "Кадр 129 · скелет / принято"]]
    details = [["Вариант", "CPU / RAM / VRAM", "Пик контактов / кандидатов"]]
    phases = [["Вариант", "Медиана по позам · Broad / CCD, мс", "Линейный решатель, мс"]]
    for label, folder, rows in zip(("G3, контроль", "G4, статические веса"), (control, candidate), runs):
        assert json.loads((folder / "completion.json").read_text(encoding="utf-8-sig"))["exit_code"] == 0
        times = [row["ms"] for row in rows]
        capture = folder / "capture"
        faces = np.asfortranarray(np.fromfile(capture / "faces.u32", dtype="<u4").reshape(-1, 3), dtype=np.int32)
        edges, _ = topology(faces)
        counts = []
        for file in ("skinning.f32", "positions.f32"):
            position = np.memmap(capture / file, dtype="<f4", mode="r").reshape(144, -1, 3)[129]
            counts.append(sum(kind == "proper" for kind, _ in intersections(position, faces, edges).values()))
        table_rows.append([label, f"{median(times):.0f} / {np.percentile(times, 95):.0f}",
                           f"{counts[0]} / {counts[1]}"])
        assert not any(row["output"]["crossings"] for row in rows)
        profile = [row["solver"]["stage_f"] for row in rows]
        cpu = sum(record["process_cpu_ms"] for record in profile) / 1000
        ram = max(sample["working_set"] for sample in process_samples(folder)) / 2**20
        vram = max((r[2] for r in read_gpu(folder / "gpu-samples.jsonl")), default=None)
        memory = f"{cpu:.1f} с / {ram:.1f} МиБ / " + (f"{vram:.1f} МиБ" if vram is not None else "—")
        details.append([label, memory,
                        f"{max(row['solver']['contacts'] for row in rows):,} / "
                        f"{max(record['peak_ccd_candidates'] for record in profile):,}"])
        exclusive = [r["exclusive_ms"] for r in profile]
        phases.append([label, f"{median(r['broad'] for r in exclusive):.1f} / "
                        f"{median(r['ccd_narrow'] for r in exclusive):.1f}",
                       f"{median(r['pcg'] for r in exclusive):.1f}"])
    return [PageBreak(), paragraph(css, "Пилот IPC · 144 позы", "Heading1"), table(css, table_rows),
            table(css, details), table(css, phases),
            paragraph(css, "Архивный свежий контроль G3 сравнивается с одним повтором G4. "
                      "У обоих прогонов ноль пересечений в старых полосах. Для кадра 129 в таблице "
                      "показаны пересечения всей сетки, до корректоров и после IPC. CPU — сумма времени "
                      "процесса по шагам, RAM и VRAM — максимумы нерегулярной выборки.", "Caption"),
            comparison(css, control / "capture", candidate / "capture", "036-fold.png",
                       "Плавный подход к −120° с IPC, одинаковый ракурс",
                       ("Контроль G3", "Статические веса G4"), 236)]


def build(root, revision, encoder, control_ipc=None):
    sources = ["control", "weights", "directional"]
    if (root / "continuous-metrics.json").is_file():
        sources.append("continuous")
    groups = [row for source in sources
              for row in json.loads((root / f"{source}-metrics.json").read_text(encoding="utf-8"))]
    baseline = groups[1]
    camera = (root / baseline["capture"] / "views.jsonl").read_bytes()
    for group in groups:
        assert [r["pose"] for r in group["frames"]] == [r["pose"] for r in baseline["frames"]]
        assert (root / group["capture"] / "views.jsonl").read_bytes() == camera
    css = styles()

    def p(text, kind="BodyText"):
        return paragraph(css, text, kind)

    runs = {result["capture"]: result for result in groups}
    labels = {"lbs": "LBS, исходные", "dqs": "DQS, исходные", "lbs-weights": "LBS, коррекция",
              "dqs-weights": "DQS, коррекция", "dqs-directional": "DQS, каналы",
              "dqs-continuous": "DQS, каналы + переход"}
    counts = [["Метод", "−60°", "−65°", "−120° / ребро"]]
    costs = [["Метод", "Медиана / P95 скиннинга, мс", "Пересечения за 82 позы"]]
    for name, data in runs.items():
        frames = data["frames"]
        counts.append([labels[name], str(frames[78]["proper"]), str(frames[79]["proper"]),
                       f"{frames[80]['proper']} / {frames[80]['edge_max']:.3f}×"])
        timings = [frame["skinning_ms"] for frame in frames]
        costs.append([labels[name], f"{median(timings):.3f} / {np.percentile(timings, 95):.3f}",
                      str(sum(frame["proper"] for frame in frames))])
    story = [
        p("KTF 2.0 · Скиннинг плечевого пояса", "Title"),
        p(f"ЭТАПЫ G4.1–G4.3 / experiment/ktf-v2 / {revision} / контроль 8578588", "Caption"),
        p(f"22 954 вершины и 45 875 треугольников. Серий — {len(groups)}, по 82 одинаковые команды. "
          "Прямые повороты выполняются в локальных осях без автоматического подъёма ключицы, "
          "контакта, IPC и позовых корректоров. Набор содержит стресс-позы вне анатомической амплитуды."),
        p("Самопересечения всей сетки в комбинированных позах", "Heading2"),
        table(css, counts),
        p("Число строгих попаданий ребра внутрь грани. Последняя колонка также показывает "
          "максимальное отношение длины ребра к исходному для всей сетки.", "Caption"),
        p("Вычислительная стоимость", "Heading2"),
        table(css, costs),
        p("Время измерено до диагностики, отправки геометрии в WGPU и рендеринга. "
          "Сумма попаданий включает стресс-позы и те же четыре попадания исходного меша на каждом кадре. "
          "Эти значения служат сравнением одного прогона, оценка вариативности отсутствует."),
        PageBreak(), p("Одинаковые позы и камеры", "Heading1"),
    ]
    for image, label in (("078-fold.png", "Плечо, X=0°, Y=−80°, Z=−60°"),
                         ("080-grid.png", "X=0°, Y=−80°, Z=−120°, карта растяжения и сжатия")):
        story.append(comparison(css, root / "dqs", root / "dqs-directional", image, label,
                                ("DQS, исходные веса", "DQS, направленные каналы"), 236))
    story += [PageBreak(), p("Веса, локальные оси и пересечения", "Heading1"),
              comparison(css, root / "dqs", root / "dqs-directional", "078-weights.png",
                         "Бирюзовый — базовый вес выбранной верхней кости руки",
                         ("Импортированные веса", "Скорректированные веса"), 236),
              comparison(css, root / "dqs", root / "dqs-directional", "078-axes.png",
                         "Локальные оси X, Y, Z. Положение и ориентация кости совпадают",
                         ("DQS, исходные веса", "DQS, направленные каналы"), 236),
              maps(root, ("dqs", "dqs-directional"), 78),
              p("Ортогональная проекция XY. Красные отметки — измеренные пересечения при −60°.", "Caption"),
              PageBreak(), p("Направленные весовые поля", "Heading1"),
              channel_maps(root),
              p("Проекция исходной поверхности. Показаны вершины переходных областей с готовыми "
                "альтернативными каналами. Более тёмный цвет соответствует большей доле верхней кости "
                "в паре с ключицей. Это предвычисленные карты, вклад во время анимации зависит от позы."),
              PageBreak(), p("Прямое осевое вращение и нагрузка", "Heading1")]
    series = [runs[name]["frames"] for name in ("dqs", "dqs-weights", "dqs-directional", "dqs-continuous")
              if name in runs]
    for caption, key, selected in (("Пересечения при прямом положительном повороте вокруг Y", "proper", slice(26, 39)),
                                  ("Максимальное ребро того же участка", "edge_max", slice(26, 39)),
                                  ("Время скиннинга на всех позах, мс", "skinning_ms", slice(None))):
        story += [p(caption, "Heading2"),
                  plot([[(r["frame"], r[key]) for r in run[selected]] for run in series])]
    story += [p("Ось X — номер команды. Ряды в порядке DQS, статическая коррекция, направленные "
                "каналы и непрерывный полуповорот. Локальная кость направлена вдоль +Y.", "Caption")]
    if control_ipc:
        story += ipc_comparison(root, control_ipc, css)
    story += [PageBreak(), p("Регрессии и пределы проверки", "Heading1")]
    story.extend(p(line) for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines()
                 if line.strip())
    SimpleDocTemplate(str(root / "KTF-v2-G4.pdf"), pagesize=A4, title="KTF 2.0 · G4",
                      leftMargin=46, rightMargin=46, topMargin=44, bottomMargin=44).build(story)
    if encoder:
        for mode in ("dqs", "dqs-directional"):
            video(encoder, root / mode, root / f"{mode}.mp4", 12, "%03d-front.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--control-ipc", type=Path)
    args = parser.parse_args()
    build(args.root, args.revision, args.encoder, args.control_ipc)
