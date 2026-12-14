#!/usr/bin/env python3
'Build the supplementary workbook with Tables S1 through S29.'
import os
import shutil
import sys
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "supplementary", "supplementary_tables.xlsx")
OUT = os.path.join(HERE, "..", "supplementary_tables.xlsx")
shutil.copy(SRC, OUT)

NEW = [
    ("S20", "Within-study AUC under both splitting protocols, CN-MIC",
     "table_S20_within_by_protocol.csv"),
    ("S21", "Feature ablation on the study-disjoint folds, CN-MIC",
     "table_S21_feature_ablation.csv"),
    ("S22", "Training-set size as an explanation of the protocol drop, CN-MIC",
     "table_S22_matched_training_size.csv"),
    ("S23", "Single-study and multi-study compounds compared, CN-MIC",
     "table_S23_multi_study_control.csv"),
    ("S24", "Eligibility thresholds and the headline quantities",
     "table_S24_threshold_sensitivity.csv"),
    ("S25", "Stability of the cross-study term against the number of "
     "held-out studies", "table_S25_holdout_stability.csv"),
    ("S26", "Both protocols decomposed across the 25-organism panel",
     "table_S26_panel_protocol_invariance.csv"),
    ("S27", "Cross-study AUC by the prevalence gap between the two studies",
     "table_S27_prevalence_matched.csv"),
    ("S28", "BindingDB results after removing overlapping targets",
     "table_S28_bindingdb_independence.csv"),
    ("S29", "Resampling intervals for the primary quantities",
     "table_S29_cluster_uncertainty.csv"),
]

wb = openpyxl.load_workbook(OUT)
model = wb["S19"]
title_font = Font(bold=True, size=12, color="1F3864")
note_font = Font(italic=True, size=9, color="595959")
head_font = Font(bold=True, size=10, color="FFFFFF")
head_fill = model.cell(row=4, column=1).fill.copy()

for sheet, title, csv in NEW:
    df = pd.read_csv(os.path.join(HERE, "tables", csv))
    ws = wb.create_sheet(sheet)
    ws.cell(row=1, column=1, value=f"Table {sheet}. {title}").font = title_font
    ws.cell(row=2, column=1,
            value=f"{len(df)} rows, {len(df.columns)} columns. "
                  f"Source: tables/{csv}").font = note_font
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=4, column=j, value=col)
        c.font = head_font
        c.fill = head_fill
        c.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), 5):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=v)
    for j, col in enumerate(df.columns, 1):
        width = max(len(str(col)), *(len(str(v)) for v in df[col])) + 3
        ws.column_dimensions[get_column_letter(j)].width = min(width, 46)
    ws.freeze_panes = "A5"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "4:4"

c = wb["Contents"]
row = c.max_row + 1
for sheet, title, csv in NEW:
    df = pd.read_csv(os.path.join(HERE, "tables", csv))
    style_from = c.cell(row=c.max_row, column=1)
    for j, v in enumerate((sheet, title, len(df)), 1):
        cell = c.cell(row=row, column=j, value=v)
        cell.font = c.cell(row=c.max_row, column=j).font.copy()
        cell.alignment = c.cell(row=c.max_row, column=j).alignment.copy()
    c.cell(row=row, column=1).hyperlink = f"#{sheet}!A1"
    row += 1

wb.save(OUT)

# openpyxl stamps docProps/core.xml with the build time, so two builds of the
# same source differ. The docx writer pins its dates for the same reason.
sys.path.insert(0, str(Path(HERE).parent))
from _ooxml import pin_dates                                # noqa: E402
pin_dates(OUT)

wb2 = openpyxl.load_workbook(OUT)
print(f"{OUT}")
print(f"  {len(wb2.sheetnames)} sheets, {len(wb2.sheetnames) - 1} tables")
print(f"  added: {', '.join(s for s, _, _ in NEW)}")
