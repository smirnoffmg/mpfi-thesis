"""Fill the MIPT NIR 3 report template with the text of nir3_report.md.

Usage (from the repository root):
    make report

The report must be submitted as the MIPT .docx form, so the form itself is filled rather than
generated: cells keep the template's fonts and numbering. nir3_report.md holds the text; its
"# Текущее состояние" section goes into the "current state" cell, "# План работы" into the
plan cell. Supervisor cells are left for people to fill.
"""

import copy
import re
from urllib.parse import quote
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Twips
from docx.table import _Cell
from docx.text.paragraph import Paragraph

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "thesis" / "report"
TEMPLATE = ROOT / "form.docx"
SOURCE = ROOT / "nir3_report.md"
FINAL = "nir3/01 — Финал"
OUT = REPO / FINAL / "MPFI_отчет_Смирнов М.Г._ДС_НИР 3_финал.docx"
BLOB = "https://github.com/smirnoffmg/mpfi-thesis/blob/main/"
TREE = "https://github.com/smirnoffmg/mpfi-thesis/tree/main/"
NAME = "Смирнов М.Г._ДС_НИР 3_финал"
# Template attachment line prefix -> link; None drops the line (no conference programme yet).
ATTACHMENTS = {
    "Презентация исследования": f"{BLOB}{FINAL}/MPFI_презентация_{NAME}.pdf",
    "Первая глава диссертации": f"{BLOB}{FINAL}/MPFI_главы 1–2 ВКР_{NAME}.pdf",
    "Структура ВКР": f"{BLOB}{FINAL}/MPFI_структура ВКР_{NAME}.docx",
    "Собранные и описанные данные": f"{BLOB}{FINAL}/MPFI_данные эксперимента_{NAME}.pdf",
    "Артефакты, созданные": f"{BLOB}{FINAL}/MPFI_артефакты исследования_{NAME}.pdf",
    "(Если есть) Программа конференции": None,
    "Папка проекта": f"{TREE}nir3",
}

STUDENT = "Смирнов Максим Григорьевич"
EMPLOYER = "АО «Райффайзенбанк»"
TOPIC = (
    "Измерение технического долга в ML-проектах: индекс структурной хрупкости пайплайна "
    "(MPFI) и его эмпирическая валидация"
)
# Template numbering: numId 3 is a decimal list, numId 4 a bullet list.
DECIMAL_NUM, BULLET_NUM = "3", "4"
IMAGE_WIDTH = Cm(10.5)
# The text column of the template is 7215 twips wide; leave room for the cell margins.
TABLE_WIDTH = 7000
BOLD = re.compile(r"\*\*(.+?)\*\*")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def add_link(p: Paragraph, text: str, url: str, size: Pt | None = None) -> None:
    r_id = p.part.relate_to(quote(url, safe=":/#?=&%"), RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    for tag, val in (("w:color", "0563C1"), ("w:u", "single")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        rpr.append(el)
    if size:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size.pt * 2)))
        rpr.append(sz)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    p._p.append(link)


def sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("# "):
            current = line[2:].strip()
            out[current] = []
        elif current:
            out[current].append(line)
    return out


def clear(cell: _Cell) -> None:
    for p in cell.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for t in cell.tables:
        t._tbl.getparent().remove(t._tbl)
    first = cell.paragraphs[0]
    for r in first.runs:
        r._r.getparent().remove(r._r)
    pPr = first._p.pPr
    if pPr is not None and pPr.numPr is not None:
        pPr.remove(pPr.numPr)


def add_runs(p: Paragraph, text: str, size: Pt | None = None, italic: bool = False) -> None:
    text = text.replace("`", "")
    pos = 0
    for m in LINK.finditer(text):
        add_plain(p, text[pos : m.start()], size, italic)
        add_link(p, m.group(1), m.group(2), size)
        pos = m.end()
    add_plain(p, text[pos:], size, italic)


def add_plain(p: Paragraph, text: str, size: Pt | None, italic: bool) -> None:
    for i, part in enumerate(BOLD.split(text)):
        if not part:
            continue
        run = p.add_run(part)
        run.bold = i % 2 == 1
        run.italic = italic
        if size:
            run.font.size = size


def new_list(doc: Document) -> str:
    """A fresh decimal list that restarts at 1, so separate lists are not numbered on."""
    numbering = doc.part.numbering_part.element
    used = [int(n.get(qn("w:numId"))) for n in numbering.findall(qn("w:num"))]
    template = next(
        n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == DECIMAL_NUM
    )
    num = copy.deepcopy(template)
    num_id = str(max(used) + 1)
    num.set(qn("w:numId"), num_id)
    override = OxmlElement("w:lvlOverride")
    override.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:startOverride")
    start.set(qn("w:val"), "1")
    override.append(start)
    num.append(override)
    numbering.append(num)
    return num_id


def numbered(p: Paragraph, num_id: str) -> None:
    numPr = p._p.get_or_add_pPr().get_or_add_numPr()
    numPr.get_or_add_ilvl().val = 0
    numPr.get_or_add_numId().val = int(num_id)


def grid(table) -> None:
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "808080")
        borders.append(b)
    table._tbl.tblPr.append(borders)


def column_widths(rows: list[list[str]]) -> list[int]:
    longest = [max(len(BOLD.sub(r"\1", row[c])) for row in rows) for c in range(len(rows[0]))]
    weights = [max(n, 12) ** 0.5 for n in longest]
    return [round(TABLE_WIDTH * w / sum(weights)) for w in weights]


def add_table(cell: _Cell, rows: list[list[str]]) -> None:
    # Without explicit widths python-docx makes a nested table 1 inch wide in a cell that has
    # no tcW, and Word squeezes every column to a few letters.
    table = cell.add_table(rows=len(rows), cols=len(rows[0]))
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(TABLE_WIDTH))
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    widths = column_widths(rows)
    for gc, w in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths, strict=True):
        gc.set(qn("w:w"), str(w))
    for row in table.rows:
        for c, w in zip(row.cells, widths, strict=True):
            c.width = Twips(w)
    grid(table)
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            target = table.cell(r, c).paragraphs[0]
            add_runs(target, f"**{text}**" if r == 0 else text, size=Pt(8.5))
    cell.add_paragraph()


def render(doc: Document, cell: _Cell, lines: list[str]) -> None:
    clear(cell)
    first = True
    list_id: str | None = None
    table_rows: list[list[str]] = []

    def paragraph() -> Paragraph:
        nonlocal first
        if first:
            first = False
            return cell.paragraphs[0]
        return cell.add_paragraph()

    for line in [*lines, ""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= {"-", " ", ":"} for c in cells):
                table_rows.append(cells)
            continue
        if table_rows:
            add_table(cell, table_rows)
            table_rows = []
        if not re.match(r"\d+\. ", line):
            list_id = None
        if not line.strip():
            continue
        if line.startswith("## "):
            p = paragraph()
            p.paragraph_format.space_before = Pt(12)
            add_runs(p, f"**{line[3:]}**", size=Pt(12))
        elif line.startswith("### "):
            p = paragraph()
            p.paragraph_format.space_before = Pt(6)
            add_runs(p, f"**{line[4:]}**")
        elif m := re.match(r"!\[(.*)\]\((.+)\)", line):
            p = paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(ROOT / m.group(2)), width=IMAGE_WIDTH)
            add_runs(cell.add_paragraph(), m.group(1), size=Pt(9), italic=True)
        elif m := re.match(r"\d+\. (.+)", line):
            list_id = list_id or new_list(doc)
            p = paragraph()
            numbered(p, list_id)
            add_runs(p, m.group(1))
        elif line.startswith("- "):
            p = paragraph()
            numbered(p, BULLET_NUM)
            add_runs(p, line[2:])
        else:
            add_runs(paragraph(), line)


def set_text(cell: _Cell, text: str) -> None:
    clear(cell)
    cell.paragraphs[0].add_run(text)


def set_first(cell: _Cell, text: str) -> None:
    """Replace the first paragraph only: since the 10.12.2026 template the topic cell also holds
    the fixed practice assignment below the topic hint, and it must stay."""
    first = cell.paragraphs[0]
    for r in first.runs:
        r._r.getparent().remove(r._r)
    first.add_run(text)


def drop(cell: _Cell, *texts: str) -> None:
    for p in cell.paragraphs:
        if p.text.strip().startswith(texts):
            p._p.getparent().remove(p._p)


def main() -> None:
    doc = Document(str(TEMPLATE))
    text = sections(SOURCE.read_text(encoding="utf-8"))
    rows = doc.tables[0].rows

    set_text(rows[1].cells[-1], STUDENT)
    for r in (2, 3):
        for p in rows[r].cells[-1].paragraphs:
            for run in p.runs:
                run.italic = False
    set_first(rows[4].cells[-1], TOPIC)
    render(doc, rows[5].cells[-1], text["Текущее состояние"])
    # Nothing of the kind this semester: no hackathons, conferences, publications or grants.
    for r in range(6, 14):
        drop(rows[r].cells[-1], "Принимал(а) участие")
    drop(rows[14].cells[-1], "Может быть актуальна", "Поддержка:")
    employment = rows[15].cells[-1]
    drop(employment, "нет", "да, по срочному", "иное")
    employment.paragraphs[-1].add_run(EMPLOYER)
    render(doc, rows[16].cells[-1], text["План работы"])

    body = doc.paragraphs
    body[1]._p.getparent().remove(body[1]._p)  # the "blue text is a hint" note
    for p in doc.paragraphs:
        if p.text.startswith("Студент "):
            for run in p.runs:
                run.text = run.text.replace("/ФИО/", "/Смирнов М. Г./")
        elif p.text.startswith("Научный руководитель "):
            for run in p.runs:
                run.text = run.text.replace("/ФИО/", "/Зверева А. К./")

    for p in list(doc.paragraphs):
        for prefix, url in ATTACHMENTS.items():
            if p.text.strip().startswith(prefix):
                if url is None:
                    p._p.getparent().remove(p._p)
                else:
                    for run in p.runs:
                        run.text = run.text.replace(" ссылка", "").replace("ссылка", "")
                    p.add_run(" ")
                    add_link(p, "ссылка", url)
                break

    OUT.parent.mkdir(exist_ok=True)
    doc.save(str(OUT))
    print(OUT)


if __name__ == "__main__":
    main()
