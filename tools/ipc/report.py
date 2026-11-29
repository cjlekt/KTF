"""Build a Russian KTF report from local WGPU captures and JSONL metrics."""
import argparse
from io import BytesIO
import json
import os
import subprocess
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def rows(folder):
    return [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def shots(folder, pattern):
    return sorted(folder.glob(pattern))


def scaled(path, width):
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * h / w)


def build(root):
    config = json.loads((root / "run.json").read_text(encoding="utf-8-sig"))
    baseline, candidate = [root / config[key] for key in ("baseline", "candidate")]
    base, test = rows(baseline), rows(candidate)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    pdfmetrics.registerFont(TTFont("KTF", str(fonts / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("KTFBold", str(fonts / "arialbd.ttf")))
    style = getSampleStyleSheet()
    for name in ("Normal", "BodyText"):
        style[name].fontName = "KTF"
    for name in ("Title", "Heading1", "Heading2"):
        style[name].fontName = "KTFBold"
    story = []

    def para(message, named="BodyText"):
        return Paragraph(escape(str(message)), style[named])

    def add(message, named="BodyText"):
        story.append(para(message, named))

    def table(data, widths):
        result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        commands = [
            ("FONTNAME", (0, 0), (-1, -1), "KTF"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9ef")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), .5, colors.HexColor("#7f989f")),
        ]
        if any(isinstance(cell, Image) for row in data for cell in row):
            commands.append(("NOSPLIT", (0, 0), (-1, -1)))
        result.setStyle(TableStyle(commands))
        story.extend([result, Spacer(1, 7)])

    def metric(row, key, fmt=".3f"):
        value = row["solver"].get(key)
        return "—" if value is None else format(value, fmt)

    def caption(row, name):
        xyz = " / ".join(format(x, ".0f") for x in row["pose"])
        return para(f"{name} · {row['stage']} · XYZ {xyz}° · {row['ms']:.0f} мс · "
                    f"{row['solver']['contacts']} контактов · {row['output']['crossings']} пересечений · "
                    f"ребро {row['output']['edge'][2]:.3f}× · зазор {metric(row,'gap','.5f')}")

    add("KTF-027 · Физика мягких тканей", "Title")
    add("1. Общая информация", "Heading1")
    for item in ("date", "branch", "commit", "hardware", "model", "architecture", "step"):
        add(config[item])
    add(f"{test[0]['vertices']} вершин, {config.get('triangles', test[0]['triangles'])} треугольников, {test[0]['bones']} костей.")
    add("2. Изменения в программе", "Heading1")
    for item in config["changes"]:
        add(item)
    add("3. Визуальное сравнение", "Heading1")
    view_names = {"front":"спереди", "rear":"сзади", "side":"сбоку", "angle45":"45°",
                  "contact":"зона контакта", "fold":"залом", "grid":"сетка и деформация"}
    for index in (25, 36):
        for view in ("front", "rear", "side", "angle45", "contact", "fold", "grid"):
            name = f"{index:03d}-{view}.png"
            if index >= min(len(base), len(test)) or not (baseline / name).exists() or not (candidate / name).exists():
                continue
            table([[f"83edac5 · {view_names[view]}", f"KTF-027 · {view_names[view]}"],
                   [scaled(baseline / name, 225), scaled(candidate / name, 225)],
                   [caption(base[index], "База"), caption(test[index], "Опыт")]], [240, 240])

    add("4. Последовательность деформации", "Heading1")
    selected = [0, 8, 20, 25, 36, 40, 52, 67, len(test)-1]
    items = [(scaled(candidate / f"{i:03d}-front.png", 150), caption(test[i], "Кадр " + str(i)))
             for i in sorted(set(selected)) if i < len(test) and (candidate / f"{i:03d}-front.png").exists()]
    for j in range(0, len(items), 3):
        group = items[j:j+3]
        table([["Последовательность"] * len(group), [a for a, _ in group], [b for _, b in group]],
              [160] * len(group))

    add("5. Диагностика", "Heading1")
    for item in config["observations"]:
        add(item)
    add("6. Физические показатели", "Heading1")
    add("Отношения рёбер измеряются по исходным рёбрам длиннее 0,008 единицы модели. "
        "Глубина оценивается только для пересекающихся пар. Минимальный зазор относится к активным парам IPC.")
    data = [["Кадр", "Z", "Режим", "Перес.", "Глубина", "Зазор", "Мин./макс. ребро", "Конт.", "Шаги", "мс"]]
    for index in (20, 21, 22, 23, 24, 25, 30, 33, 36, 41, 52, len(test)-1):
        for name, series in (("A", base), ("B", test)):
            if index >= len(series):
                continue
            entry = series[index]
            lower, _, upper = entry["output"]["edge"]
            data.append([index, int(entry["pose"][2]), name, entry["output"]["crossings"],
                         f"{entry['output']['depth']:.5f}", metric(entry,"gap",".5f"),
                         f"{lower:.3f} / {upper:.3f}", entry["solver"]["contacts"],
                         entry["solver"]["iterations"], f"{entry['ms']:.0f}"])
    table(data, [38, 29, 34, 36, 52, 53, 85, 45, 40, 48])
    for name, series in (("База", base), ("Опыт", test)):
        add(f"{name}. Кадров {len(series)}. Медиана пересчёта {median(r['ms'] for r in series):.0f} мс. "
            f"Пик {max(r['ms'] for r in series):.0f} мс. "
            f"Максимум пересечений в кадре {max(r['output']['crossings'] for r in series)}.")
    for title, read in (("Время полного шага, мс", lambda r: r["ms"]),
                        ("Максимальное отношение длины ребра", lambda r: r["output"]["edge"][2]),
                        ("Контактные ограничения", lambda r: r["solver"]["contacts"])):
        add(title, "Heading2")
        figure = Drawing(462, 135)
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height = 47, 19, 405, 106
        chart.data = [[(r["frame"], read(r)) for r in series] for series in (base, test)]
        chart.lines[0].strokeColor = colors.HexColor("#546b88")
        chart.lines[1].strokeColor = colors.HexColor("#087e75")
        figure.add(chart)
        story.append(figure)
        add("Синий — 83edac5. Зелёный — KTF-027. По горизонтали номер кадра.")
    if len(test) > 36:
        solver = test[36]["solver"]
        profile = solver.get("profile_ms", {})
        if profile:
            names = {"contact_energy": "начальный поиск и барьер", "derivatives": "производные и матрица",
                     "linear_solve": "линейный решатель", "ccd": "CCD", "line_search": "поиск шага"}
            add("Разбивка Z=−120°. " + ", ".join(f"{names[k]} {v:.0f} мс" for k, v in profile.items()))
        for heading, key in (("Скелетная опора", "volume_input"), ("После IPC", "volume_output")):
            measure = solver.get(key)
            if measure:
                add(f"{heading}. Локальный объёмный прокси: медиана ошибки {measure['median_abs']:.1%}, "
                    f"95-й процентиль {measure['p95_abs']:.1%}, инверсий {measure['inverted']}.")
    add("7. Автоматические тесты", "Heading1")
    for item in config["tests"]:
        add(item)
    add("8. Обнаруженные проблемы", "Heading1")
    for item in config["limits"]:
        add(item)
    add("9. Заключение", "Heading1")
    for item in config["conclusion"]:
        add(item)
    output = root / "KTF-027.pdf"

    def footer(canvas, document):
        canvas.setFont("KTF", 9)
        canvas.setFillColor(colors.HexColor("#526575"))
        canvas.drawString(49, 30, "KTF-027 · Отчёт визуального и физического прогона")
        canvas.drawRightString(document.pagesize[0] - 49, 30, str(document.page))

    buffer = BytesIO()
    SimpleDocTemplate(buffer, title="KTF-027 · Физика мягких тканей",
                      leftMargin=49, rightMargin=49, topMargin=56, bottomMargin=52
                      ).build(story, onFirstPage=footer, onLaterPages=footer)
    with output.open("xb") as file:
        file.write(buffer.getbuffer())


def encode(root, ffmpeg):
    config = json.loads((root / "run.json").read_text(encoding="utf-8-sig"))
    for name in ("baseline", "candidate"):
        frames = root / config[name]
        subprocess.run([str(ffmpeg), "-nostdin", "-n", "-loglevel", "error",
                        "-framerate", "12", "-i", str(frames / "%03d-front.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(root / f"{name}.mp4")], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report_directory", type=Path)
    cli.add_argument("--ffmpeg", type=Path)
    args = cli.parse_args()
    build(args.report_directory)
    if args.ffmpeg:
        encode(args.report_directory, args.ffmpeg)
