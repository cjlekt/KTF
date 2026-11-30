"""Verify and document the anatomical core experiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, SimpleDocTemplate

from architecture_report import comparison, paragraph, plot, styles, table, timeline


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def analyze(capture, control):
    for name in ("faces.u32", "rest.f32", "positions.f32"):
        a = hashlib.sha256((capture / name).read_bytes()).digest()
        b = hashlib.sha256((control / name).read_bytes()).digest()
        if a != b:
            raise ValueError(f"Anatomical overlay changed {name}")
    views = read_jsonl(capture / "views.jsonl")
    if [v for v in views if v["view"] != "support-rear"] != read_jsonl(control / "views.jsonl"):
        raise ValueError("Shared viewpoints differ from the reference")
    records = read_jsonl(capture / "skeleton-diagnostics.jsonl")
    if len(records) != 82 or any(len(item["surface"]["events"]) > 24 for item in records):
        raise ValueError("Incomplete diagnostic sweep or unbounded event list")
    bones = json.loads((capture / "bone-supports.json").read_text(encoding="utf-8"))
    if len(bones) != 2 or any(len(bone["triangles"]) != 10 for bone in bones):
        raise ValueError("Expected two default scapular profiles")
    points = np.memmap(capture / "positions.f32", dtype="<f4", mode="r").reshape(82, -1, 3)
    if not np.array_equal(points[0], points[-1]):
        raise ValueError("The return to rest is not reproducible")
    return records, bones, {
        "geometry_ms": median(r["surface"]["geometry_ms"] for r in records),
        "analysis_ms": median(r["analysis_ms"] for r in records),
        "surface_jump_180_181": float(np.linalg.norm(points[34] - points[35], axis=1).max()),
        "rig_residual": max(j["hierarchy_residual"] for r in records for j in r["rig"]["joints"]),
        "mesh_probe_ms": median(s["elapsed_ms"] for r in records for s in r["mesh_bones"]),
    }


def build(root, control, revision):
    capture = root / "supports"
    records, bones, data = analyze(capture, control)
    names = {j["node"]: j["name"] for j in json.loads((capture / "rig.json").read_text(encoding="utf-8"))["joints"]}
    with (root / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    with (root / "anatomical-frames.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        keys = ["frame", "min_stretch", "max_stretch", "max_stretch_poor_rest", "poorly_conditioned_rest",
                "max_abs_shear", "vertices_near_relative_half_turn", "abs_anchor_dot_min", "analysis_ms"]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({**record["surface"], **record["rig"]["dqs"], **record})

    css = styles()

    def p(value, style="BodyText"):
        return paragraph(css, value, style)

    sheet = [["Поза", "Растяжение · основная сетка", "Тонкие грани · максимум"]]
    for frame in (0, 33, 34, 35, 78, 79, 80):
        pose = records[frame]["pose"]
        row = records[frame]["surface"]
        sheet.append([f"Y {pose[1]:g}° / Z {pose[2]:g}°", f"{row['max_stretch']:.2f}×",
                      f"{row['max_stretch_poor_rest']:.2f}×"])
    half_turn = records[34]["rig"]["dqs"]
    supports = [["Опора", "Импортированный узел", "Треугольники / области"]]
    for bone in bones:
        binding = "виртуальная" if bone["virtual_anchor"] else "импортированная"
        supports.append([bone["name"], f"{names[bone['anchor']]} · {binding}",
                         f"{len(bone['triangles'])} / {len(bone['regions'])}"])

    story = [
        p("KAF · Anatomical Skeleton Core", "Title"),
        p(f"ПРОМЕЖУТОЧНЫЙ ОТЧЁТ / G4.4–G4.5 / {revision} / контроль 9f3168e", "Caption"),
        p("Диагностика и полигональные опоры проверены в работающем просмотрщике. "
          "До включения IPC в каждом из 82 кадров все 22 954 позиции совпали побитово с G4.3. "
          "Возврат к исходной позе воспроизведён."),
        timeline(["Импорт\nскелета", "Мировые\nматрицы", "Скиннинг", "Анализ\nградиента", "JSONL\nи снимки"]),
        p("Растяжение и обусловленность исходной сетки", "Heading2"), table(css, sheet),
        p("Тонкие треугольники выделены в отдельный класс. Их метрика повышенно чувствительна к "
          "округлению. Порог отношения удвоенной площади к квадрату длиннейшего ребра — 10⁻⁴.", "Caption"),
        p(f"Обработка одного кадра заняла {data['analysis_ms']:.2f} мс по медиане. "
          f"Геометрическая часть составила {data['geometry_ms']:.2f} мс, "
          f"один запрос ближайшей точки опоры — {data['mesh_probe_ms'] * 1000:.1f} мкс. "
          "Эти проходы запускаются явно в сеансе аудита."),
        PageBreak(), p("Скачок исходного DQS около 180°", "Heading1"),
        p(f"При Y=180° почти ортогональные опорные кватернионы обнаружены у "
          f"{half_turn['vertices_near_relative_half_turn']} вершин. Минимум модуля скалярного "
          f"произведения — {half_turn['abs_anchor_dot_min']:.2g}. Между 180° и 181° "
          f"наибольший сдвиг вершины составил {data['surface_jump_180_181']:.3f} единицы модели."),
        p("Численно вырожденных кватернионных смесей на этом кадре не было. Измерения "
          "подтверждают близость смены кратчайшей ветви DQS. Проверка исправления относится к G4.6."),
        plot([[(r["frame"], r["rig"]["dqs"]["vertices_near_relative_half_turn"]) for r in records]]),
        p("Число вершин у порога |dot| &lt; 0,015. По оси X номер команды из 82.", "Caption"),
        comparison(css, control, capture, "080-grid.png",
                   "Сетка в одинаковом ракурсе. KTF-001 без физики, X=0°, Y=−80°, Z=−120°.",
                   ("Контроль 9f3168e", "Диагностика G4.4–G4.5"), 237),
        PageBreak(), p("Две открытые полигональные лопатки", "Heading1"), table(css, supports),
        p("Профиль описывает медиальный край, нижний угол, ость и акромион. В отдельном JSON "
          "редактируются локальные вершины, треугольники и параметры областей. Синие линии "
          "показывают обычные суставы и их центры. Охрой показаны полигональные опоры."),
    ]
    for index, label in ((0, "Вид сзади в исходной позе"), (80, "Тот же ракурс при −120°")):
        path = capture / f"{index:03d}-support-rear.png"
        width, height = ImageReader(str(path)).getSize()
        story.extend([Image(str(path), width=392, height=392 * height / width), p(label, "Caption")])
    story += [PageBreak(), p("Проверки и границы этапа", "Heading1")]
    story.extend(p(line) for line in (root / "verification.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip())
    SimpleDocTemplate(str(root / "KTF-v2-G4-Anatomical-Skeleton-Core.pdf"), pagesize=A4,
                      title="KAF · Anatomical Skeleton Core", leftMargin=46, rightMargin=46,
                      topMargin=44, bottomMargin=44).build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("reference_capture", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    build(args.root, args.reference_capture, args.revision)
