#!/usr/bin/env python3
"""Additional file 2: every supplementary table as one worksheet.

The tables used to be printed in the supplementary document. Several were
too wide for a page and three ran to hundreds of rows, so the document
carried abbreviated headings and first-N-rows extracts. Here each table is
complete, with the machine-readable column names the CSVs use.

One sheet per table, in the order the document introduces them, named for
the table. Each sheet carries its number, its title and a one-line note on
provenance above the data, then a frozen header row and an autofilter, so a
reader can sort and filter without reading the caption first. The full
caption stays in the document.

The manifest comes from make_supplementary.py, which writes it as it emits
the captions, so the workbook and the document cannot list different tables.
A contents sheet links to each one.
"""
import json
import os

import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _ooxml import pin_dates
SUP = os.path.join(HERE, "supplementary")
TAB = os.path.join(SUP, "tables")
OUT = os.path.join(SUP, "supplementary_tables.xlsx")

TITLE = Font(bold=True, size=12, color="1F3864")
SUBTLE = Font(italic=True, size=9, color="595959")
HEAD = Font(bold=True, size=10, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
LINK = Font(size=10, color="0563C1", underline="single")
RULE = Border(bottom=Side(style="thin", color="BFBFBF"))

HEADER_ROW = 4          # title, note, blank, then the header
MAX_WIDTH = 52          # characters; longer cells wrap instead

_ITAL = re.compile(r"\*([^*]+)\*")


def rich(text, size=12, bold=False, color="1F3864"):
    """Render the captions' *italic* spans as real italics, not asterisks.

    The titles come from the markdown source, where species names are
    marked with asterisks. A spreadsheet has no markdown, so the markers
    would otherwise be printed literally.
    """
    base = dict(b=bold, sz=size, color=color)
    parts, last = [], 0
    for m in _ITAL.finditer(text):
        if m.start() > last:
            parts.append(TextBlock(InlineFont(**base), text[last:m.start()]))
        parts.append(TextBlock(InlineFont(i=True, **base), m.group(1)))
        last = m.end()
    if not parts:
        return text
    if last < len(text):
        parts.append(TextBlock(InlineFont(**base), text[last:]))
    return CellRichText(*parts)


def width(series, header):
    """Column width in characters, wide enough for the header at least."""
    longest = max([len(str(header))] + [len(str(v)) for v in series.head(400)])
    return min(max(longest + 2, 8), MAX_WIDTH)


def fit_to_page(ws, landscape=False):
    """Print on one page wide, so a wide sheet is not clipped on paper."""
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    if landscape:
        ws.page_setup.orientation = "landscape"
    ws.print_title_rows = f"{HEADER_ROW}:{HEADER_ROW}"


def add_sheet(book, sheet, title, csv):
    df = pd.read_csv(os.path.join(TAB, csv))
    ws = book.create_sheet(sheet)

    ws.cell(1, 1, rich(f"Table {sheet}. {title}", size=12, bold=True)).font = TITLE
    ws.cell(2, 1, f"{len(df):,} rows, {len(df.columns)} columns. "
                  f"Source: tables/{csv}. Caption in Additional file 1.").font = SUBTLE

    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(HEADER_ROW, j, col)
        c.font, c.fill = HEAD, HEAD_FILL
        c.alignment = Alignment(vertical="bottom", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=HEADER_ROW + 1):
        for j, v in enumerate(row, start=1):
            cell = ws.cell(i, j, None if pd.isna(v) else v)
            cell.alignment = Alignment(
                vertical="top", wrap_text=isinstance(v, str) and len(str(v)) > MAX_WIDTH)
            if i == HEADER_ROW + len(df):
                cell.border = RULE

    for j, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(j)].width = width(df[col], col)
    ws.freeze_panes = ws.cell(HEADER_ROW + 1, 1)
    ws.auto_filter.ref = (f"A{HEADER_ROW}:"
                          f"{get_column_letter(len(df.columns))}{HEADER_ROW + len(df)}")
    fit_to_page(ws, landscape=sum(ws.column_dimensions[get_column_letter(j)].width
                                  for j in range(1, len(df.columns) + 1)) > 70)
    return len(df), len(df.columns)


def main():
    manifest = json.load(open(os.path.join(TAB, "manifest.json")))
    book = Workbook()
    book.remove(book.active)          # the default empty sheet

    contents = book.create_sheet("Contents")
    contents.cell(1, 1, "Supplementary Tables").font = Font(bold=True, size=14,
                                                            color="1F3864")
    contents.cell(2, 1, "Pooled bioactivity benchmarks overstate "
                        "within-study discrimination").font = SUBTLE
    contents.cell(3, 1, "Additional file 2. Captions are in Additional file 1. "
                        "Every sheet is also a CSV in the repository.").font = SUBTLE
    for j, h in enumerate(["Table", "Title", "Rows", "Columns"], start=1):
        c = contents.cell(5, j, h)
        c.font, c.fill = HEAD, HEAD_FILL

    for i, entry in enumerate(manifest, start=6):
        nrow, ncol = add_sheet(book, entry["sheet"], entry["title"], entry["csv"])
        link = contents.cell(i, 1, entry["sheet"])
        link.hyperlink, link.font = f"#'{entry['sheet']}'!A1", LINK
        contents.cell(i, 2, rich(entry["title"], size=10, color="000000"))
        contents.cell(i, 3, nrow)
        contents.cell(i, 4, ncol)

    for col, w in zip("ABCD", (10, 62, 8, 10)):
        contents.column_dimensions[col].width = w
    contents.freeze_panes = contents.cell(6, 1)
    fit_to_page(contents)
    contents.print_title_rows = "5:5"
    book.save(OUT)
    pin_dates(OUT)
    print(f"  {os.path.basename(OUT):34s} {os.path.getsize(OUT)/1024:7.0f} KB"
          f"  {len(manifest)} tables")


if __name__ == "__main__":
    main()
