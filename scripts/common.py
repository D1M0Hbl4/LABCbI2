"""Общие вспомогательные функции для практикума.

Модуль не выполняет анализа: только пути, настройки отображения,
сохранение таблиц и графиков и вывод таблиц в формате Markdown.
"""

import math
import numbers
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"

for _directory in (PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 200)

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["font.size"] = 11
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def save_figure(name: str) -> Path:
    """Сохраняет текущий график в figures/ и закрывает его."""
    path = FIGURES_DIR / f"{name}.png"
    plt.savefig(path)
    plt.close()
    print(f"[рисунок] {path.name}")
    return path


def save_table(table: pd.DataFrame, name: str) -> Path:
    """Сохраняет таблицу в reports/ в формате CSV."""
    path = REPORTS_DIR / f"{name}.csv"
    table.to_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    print(f"[таблица] {path.name}")
    return path


def _format_cell(value, group_thousands: bool = True, column: str = "") -> str:
    """Форматирует значение для Markdown-таблицы в русской типографике."""
    if value is None or value is pd.NA:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, numbers.Real):
        numeric = float(value)
        if math.isnan(numeric):
            return "—"
        if "%" in str(column) and numeric.is_integer():
            return f"{numeric:.2f}".replace(".", ",").replace("-", "\u2212")
        if numeric.is_integer():
            integer = int(numeric)
            if group_thousands and abs(integer) >= 1_000:
                return f"{integer:,}".replace(",", "\u202f").replace("-", "\u2212")
            return str(integer).replace("-", "\u2212")
        if abs(numeric) < 0.001:
            formatted = f"{numeric:.4f}".replace(".", ",")
        elif abs(numeric) < 0.01:
            formatted = f"{numeric:.3f}".replace(".", ",")
        else:
            formatted = f"{numeric:.2f}".replace(".", ",")
        return formatted.replace("-", "\u2212")
    return str(value)


def md_table(
    table: pd.DataFrame,
    *,
    index: bool = True,
    float_format: str = "{:.2f}",
    max_rows: int | None = None,
    group_thousands: bool = True,
) -> str:
    """Формирует Markdown-таблицу с русскими десятичными разделителями."""
    frame = table if max_rows is None else table.head(max_rows)

    index_name = str(frame.index.name) if frame.index.name else ""
    headers = ([index_name] if index else []) + [
        str(column) for column in frame.columns
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]

    for row_index, row in frame.iterrows():
        cells = [str(row_index)] if index else []
        cells.extend(
            _format_cell(value, group_thousands, column)
            for column, value in zip(frame.columns, row)
        )
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)
