"""Render the KTF architecture audit from Markdown and local evidence."""
import argparse
import csv
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import re
from xml.sax.saxutils import escape, quoteattr

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle


INK = colors.HexColor("#193148")
TEAL = colors.HexColor("#0A736D")
PALE = colors.HexColor("#EFF5F7")
GREY = colors.HexColor("#526779")
PLOT = (colors.HexColor("#4D6894"), TEAL)


def styles():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, filename in (("KTF", "arial.ttf"), ("KTFB", "arialbd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    css = getSampleStyleSheet()
    for name in ("Normal", "BodyText", "Bullet"):
        css[name].fontName = "KTF"
        css[name].leading = 14
        css[name].textColor = INK
    for name in ("Title", "Heading1", "Heading2"):
        css[name].fontName = "KTFB"
        css[name].textColor = INK
    css["Title"].fontSize = 25
    css["Title"].leading = 29
    css["Title"].alignment = 0
    css.add(ParagraphStyle("Cell", fontName="KTF", fontSize=8.3, leading=11, textColor=INK))
    css.add(ParagraphStyle("HeaderCell", parent=css["Cell"], fontName="KTFB", textColor=colors.white))
    css.add(ParagraphStyle("Caption", parent=css["Cell"], textColor=GREY, spaceBefore=5))
    return css


def linked(text):
    parts = re.split(r"(\[[^\]]+\]\(https?://[^)]+\))", text)
    result = []
    for part in parts:
        link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part)
        if link:
            result.append(f'<link href={quoteattr(link[2])} color="#0A736D">{escape(link[1])}</link>')
        else:
            result.append(escape(part.replace("—", "-").replace("–", "-")))
    return "".join(result)


def paragraph(css, text, name="BodyText"):
    return Paragraph(linked(text), css[name])


def table(css, cells):
    widths = {
        2: [115, 375],
        3: [122, 186, 182],
        4: [55, 135, 145, 155],
        7: [110, 32, 48, 48, 48, 80, 124],
    }[len(cells[0])]
    entries = [[paragraph(css, value, "HeaderCell" if row == 0 else "Cell")
                for value in record] for row, record in enumerate(cells)]
    result = LongTable(entries, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def markdown(css, source):
    pending = []
    result = []

    def flush():
        if pending:
            result.append(paragraph(css, " ".join(pending)))
            pending.clear()

    lines = iter(source.read_text(encoding="utf-8-sig").splitlines())
    line = next(lines, None)
    while line is not None:
        if line.startswith("|"):
            flush()
            cells = []
            while line is not None and line.startswith("|"):
                if not line.startswith("| ---"):
                    cells.append([s.strip() for s in line.strip("|").split("|")])
                line = next(lines, None)
            result.extend([table(css, cells), Spacer(1, 8)])
            continue
        if line.startswith("#"):
            flush()
            mark, title = line.split(" ", 1)
            if title.startswith("4. Проект целевой архитектуры"):
                result.append(PageBreak())
            result.append(paragraph(css, title, {1: "Title", 2: "Heading1", 3: "Heading2"}[len(mark)]))
        elif not line.strip():
            flush()
        elif re.match(r"^(- |\d+\. )", line):
            flush()
            result.append(paragraph(css, line))
        else:
            pending.append(line)
        line = next(lines, None)
    flush()
    return result


def timeline(labels):
    d = Drawing(500, 69)
    for i, label in enumerate(labels):
        x = i * 101
        d.add(Rect(x, 12, 94, 41, rx=5, ry=5, strokeColor=TEAL, fillColor=PALE))
        for j, part in enumerate(label.split("\n")):
            d.add(String(x + 47, 35 - 12*j, part, textAnchor="middle", fontName="KTFB",
                         fontSize=8, fillColor=INK))
        if i < len(labels) - 1:
            d.add(Line(x + 94, 32, x + 100, 32, strokeColor=TEAL))
            d.add(Polygon([x+97, 35, x+101, 32, x+97, 29], fillColor=TEAL, strokeColor=None))
    return d


def plot(series):
    d = Drawing(500, 165)
    chart = LinePlot()
    chart.x, chart.y, chart.width, chart.height = 52, 24, 440, 128
    chart.data = series
    for i, shade in enumerate(PLOT):
        if i < len(series):
            chart.lines[i].strokeColor = shade
            chart.lines[i].strokeWidth = 1.1
    for axis in (chart.xValueAxis, chart.yValueAxis):
        axis.labels.fontName = "KTF"
        axis.labels.fontSize = 8
    d.add(chart)
    return d


def readings(folder):
    return [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def memory_curve(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [(datetime.fromisoformat(row["time"]), (int(row["viewer_bytes"]) + int(row["worker_bytes"])) / 2**20)
                for row in csv.DictReader(source) if row.get("viewer_bytes") and row.get("worker_bytes")]
    start = rows[0][0]
    return [((time - start).total_seconds(), memory) for time, memory in rows]


def comparison(css, baseline, replay, name, caption, labels=("Архив KTF-027", "Контрольный повтор"), width=239):
    def photo(folder):
        path = folder / name
        w, h = ImageReader(str(path)).getSize()
        return Image(str(path), width=width, height=width*h/w)

    result = LongTable([
        [paragraph(css, label, "HeaderCell") for label in labels],
        [photo(baseline), photo(replay)],
    ], colWidths=[250, 250], hAlign="LEFT")
    result.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), INK)]))
    return KeepTogether([result, paragraph(css, caption, "Caption"), Spacer(1, 9)])


def build(source, archive, report):
    css = styles()
    baseline = archive / "candidate"
    replay = report / "replay"
    data = markdown(css, source)
    data[1:1] = [paragraph(css, "ЭТАПЫ A / B   ·   КОНТРОЛЬНАЯ ВЕРСИЯ 8d9594e", "Caption"), Spacer(1, 9)]
    data += [
        paragraph(css, "Приложение. Движение данных", "Heading1"),
        paragraph(css, "Сегодня: вычисление в вызове интерфейса", "Heading2"),
        timeline(["UI", "Скелет\nи опора", "Python IPC\nчерез JSON", "BodyMesh\nи DSN", "WGPU"]),
        paragraph(css, "Проект: физический шаг отделён от частоты показа", "Heading2"),
        timeline(["UI\nи команды", "Core\nодин писатель", "Physics + Solver\nчерез Backend", "Готовый кадр\nс номером", "Render\nи диагностика"]),
        paragraph(css, "Смена камеры меняет только рендер. При замене сцены результаты старого поколения не публикуются."),
        KeepTogether([
            paragraph(css, "Контрольный профиль", "Heading1"),
            paragraph(css, "Полный пересчёт поз, мс. По горизонтали номер позы", "Heading2"),
            plot([[(r["frame"], r["ms"]) for r in readings(folder)] for folder in (baseline, replay)]),
            paragraph(css, "Синий - архив KTF-027. Зелёный - повтор. Захват PNG не входит в измеренный интервал.", "Caption"),
        ]),
        paragraph(css, "Выборочная RAM архивных прогонов, МиБ", "Heading2"),
        plot([memory_curve(archive / f"{mode}-memory.csv") for mode in ("baseline", "candidate")]),
        paragraph(css, "Синий - контроль A. Зелёный - режим B. По горизонтали секунды работы; в повторе RAM не замерялась.", "Caption"),
        paragraph(css, "Один риг, одинаковые ракурсы", "Heading1"),
        comparison(css, baseline, replay, "025-contact.png", "XYZ 0 / -80 / -65°. Начало контакта."),
        comparison(css, baseline, replay, "036-fold.png", "XYZ 0 / -80 / -120°. Остаточный залом под рукой."),
        comparison(css, baseline, replay, "036-grid.png", "XYZ 0 / -80 / -120°. Одинаковый режим полигональной диагностики."),
    ]

    def footer(canvas, document):
        canvas.setFillColor(GREY)
        canvas.setFont("KTF", 9)
        canvas.drawString(47, 27, "KTF 2.0   /   Архитектурный аудит и проект")
        canvas.drawRightString(A4[0] - 47, 27, str(document.page))

    buffer = BytesIO()
    SimpleDocTemplate(buffer, title="KTF 2.0 - архитектура и миграция", pagesize=A4,
                      leftMargin=47, rightMargin=47, topMargin=53, bottomMargin=49
                      ).build(data, onFirstPage=footer, onLaterPages=footer)
    with (report / "KTF-v2-architecture.pdf").open("xb") as output:
        output.write(buffer.getbuffer())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    build(args.source, args.archive, args.report)
