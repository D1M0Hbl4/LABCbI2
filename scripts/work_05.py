"""Компьютерная работа № 5.

Сравнительный анализ пунктуальности по времени, аэропортам,
маршрутам и перевозчикам.
Индивидуальное задание — вариант 4 «Отмены и задержки».
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    md_table,
    plt,
    save_figure,
    save_table,
)

MIN_GROUP_SIZE = 1000
MIN_CELL_SIZE = 100
TABLES_PATH = REPORTS_DIR / "work_05_tables.md"

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# Шаг 1–2. Загрузка и проверка
# ---------------------------------------------------------------------------

all_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet")
analysis_df = pd.read_parquet(
    PROCESSED_DIR / "flights_2008_delay_analysis.parquet"
)

required_analysis = {
    "FlightDate", "Month", "DayOfWeek", "ScheduledDepartureHour",
    "UniqueCarrier", "Origin", "Dest", "DepDelay", "ArrDelay",
    "Cancelled", "Diverted",
}
required_all = {"Cancelled", "Diverted", "UniqueCarrier"}

for name, frame, required in [
    ("all_df", all_df, required_all),
    ("analysis_df", analysis_df, required_analysis),
]:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: отсутствуют поля {sorted(missing)}")

analysis_df["FlightDate"] = pd.to_datetime(
    analysis_df["FlightDate"], errors="coerce"
)
for column in ["DepDelay", "ArrDelay"]:
    analysis_df[column] = pd.to_numeric(analysis_df[column], errors="coerce")

valid_analysis = (
    analysis_df["Cancelled"].eq(0)
    & analysis_df["Diverted"].eq(0)
    & np.isfinite(analysis_df["DepDelay"])
    & np.isfinite(analysis_df["ArrDelay"])
)
if not valid_analysis.all():
    raise ValueError("Аналитическая выборка содержит недопустимые строки.")

analysis_df["Route"] = (
    analysis_df["Origin"].astype("string")
    + "-"
    + analysis_df["Dest"].astype("string")
)
analysis_df["ArrivalDelayed15"] = analysis_df["ArrDelay"] >= 15
analysis_df["ArrivalDelayed60"] = analysis_df["ArrDelay"] >= 60

print("Записей в файле контроля качества:", len(all_df))
print("Рейсов в аналитической выборке:", len(analysis_df))

samples = pd.DataFrame({
    "Совокупность": [
        "Все запланированные рейсы (файл контроля качества)",
        "Выполненные неперенаправленные рейсы с известными задержками",
        "Исключено при формировании аналитической выборки",
    ],
    "Рейсов": [
        len(all_df),
        len(analysis_df),
        len(all_df) - len(analysis_df),
    ],
    "Доля от исходной, %": [
        100.0,
        round(len(analysis_df) / len(all_df) * 100, 2),
        round((len(all_df) - len(analysis_df)) / len(all_df) * 100, 2),
    ],
})
add_markdown("Исходные совокупности", md_table(samples.set_index("Совокупность")))


# ---------------------------------------------------------------------------
# Шаг 3. Универсальная функция
# ---------------------------------------------------------------------------

def summarize_delays(frame, group_columns):
    if isinstance(group_columns, str):
        group_columns = [group_columns]

    summary = (
        frame.groupby(group_columns, dropna=False, observed=True)
        .agg(
            n_flights=("ArrDelay", "size"),
            mean_dep_delay=("DepDelay", "mean"),
            mean_arr_delay=("ArrDelay", "mean"),
            median_arr_delay=("ArrDelay", "median"),
            p90_arr_delay=("ArrDelay", lambda x: x.quantile(0.90)),
            p95_arr_delay=("ArrDelay", lambda x: x.quantile(0.95)),
            delayed15_count=("ArrivalDelayed15", "sum"),
            delayed15_share=("ArrivalDelayed15", "mean"),
            delayed60_share=("ArrivalDelayed60", "mean"),
        )
        .reset_index()
    )

    summary["delayed15_percent"] = summary["delayed15_share"] * 100
    summary["delayed60_percent"] = summary["delayed60_share"] * 100
    summary["eligible_for_ranking"] = summary["n_flights"] >= MIN_GROUP_SIZE
    return summary


def display_columns(table, columns):
    return table[columns].round(2)


carrier_summary = summarize_delays(analysis_df, "UniqueCarrier")
print("Сумма рейсов по перевозчикам:", carrier_summary["n_flights"].sum())
assert carrier_summary["n_flights"].sum() == len(analysis_df)


# ---------------------------------------------------------------------------
# Шаг 4. Месяцы и дни недели
# ---------------------------------------------------------------------------

monthly_summary = summarize_delays(analysis_df, "Month").sort_values("Month")
weekday_summary = summarize_delays(analysis_df, "DayOfWeek").sort_values(
    "DayOfWeek"
)

monthly_md = monthly_summary.rename(columns={
    "Month": "Месяц",
    "n_flights": "Рейсов",
    "mean_dep_delay": "Средняя отправления, мин",
    "mean_arr_delay": "Средняя прибытия, мин",
    "median_arr_delay": "Медиана прибытия, мин",
    "p90_arr_delay": "90-й процентиль, мин",
    "delayed15_percent": "Доля ≥ 15 мин, %",
    "delayed60_percent": "Доля ≥ 60 мин, %",
})[["Месяц", "Рейсов", "Средняя отправления, мин", "Средняя прибытия, мин",
    "Медиана прибытия, мин", "90-й процентиль, мин", "Доля ≥ 15 мин, %",
    "Доля ≥ 60 мин, %"]]
add_markdown("Показатели по месяцам", md_table(monthly_md.set_index("Месяц")))

weekday_md = weekday_summary.rename(columns={
    "DayOfWeek": "День недели",
    "n_flights": "Рейсов",
    "mean_arr_delay": "Средняя прибытия, мин",
    "median_arr_delay": "Медиана, мин",
    "p90_arr_delay": "90-й процентиль, мин",
    "delayed15_percent": "Доля ≥ 15 мин, %",
})[["День недели", "Рейсов", "Средняя прибытия, мин", "Медиана, мин",
    "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
add_markdown("Показатели по дням недели", md_table(
    weekday_md.set_index("День недели")
))

figure, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(monthly_summary["Month"], monthly_summary["mean_arr_delay"],
             marker="o", label="Среднее")
axes[0].plot(monthly_summary["Month"], monthly_summary["median_arr_delay"],
             marker="s", label="Медиана")
axes[0].plot(monthly_summary["Month"], monthly_summary["p90_arr_delay"],
             marker="^", label="90-й процентиль")
axes[0].set_title("Задержка прибытия по месяцам")
axes[0].set_xlabel("Месяц")
axes[0].set_ylabel("Задержка, мин")
axes[0].set_xticks(range(1, 13))
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].bar(weekday_summary["DayOfWeek"],
            weekday_summary["delayed15_percent"], color="steelblue")
axes[1].set_title("Доля задержек ≥ 15 минут по дням недели")
axes[1].set_xlabel("День недели: 1 — понедельник, 7 — воскресенье")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(1, 8))
axes[1].grid(axis="y", alpha=0.3)

save_figure("лаб5_01_календарь_и_дни_недели")


# ---------------------------------------------------------------------------
# Шаг 5. Часы
# ---------------------------------------------------------------------------

valid_hour_mask = (
    analysis_df["ScheduledDepartureHour"].notna()
    & analysis_df["ScheduledDepartureHour"].between(0, 23)
)
hour_df = analysis_df.loc[valid_hour_mask].copy()
hourly_summary = summarize_delays(
    hour_df, "ScheduledDepartureHour"
).sort_values("ScheduledDepartureHour")

hourly_md = hourly_summary.rename(columns={
    "ScheduledDepartureHour": "Час",
    "n_flights": "Рейсов",
    "mean_arr_delay": "Средняя прибытия, мин",
    "median_arr_delay": "Медиана, мин",
    "p90_arr_delay": "90-й процентиль, мин",
    "delayed15_percent": "Доля ≥ 15 мин, %",
})[["Час", "Рейсов", "Средняя прибытия, мин", "Медиана, мин",
    "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
add_markdown("Показатели по плановому часу отправления", md_table(
    hourly_md.set_index("Час")
))

figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].bar(hourly_summary["ScheduledDepartureHour"],
            hourly_summary["n_flights"], color="gray")
axes[0].set_title("Число рейсов по плановому часу отправления")
axes[0].set_ylabel("Число рейсов")
axes[1].plot(hourly_summary["ScheduledDepartureHour"],
             hourly_summary["delayed15_percent"], marker="o",
             color="darkorange")
axes[1].set_title("Доля задержек прибытия ≥ 15 минут")
axes[1].set_xlabel("Плановый час отправления, местное время")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(24))
for axis in axes:
    axis.grid(alpha=0.3)
save_figure("лаб5_02_часы_отправления")

print("Строк без корректного часа:", int((~valid_hour_mask).sum()))


# ---------------------------------------------------------------------------
# Шаг 6. Аэропорты
# ---------------------------------------------------------------------------

origin_summary = summarize_delays(analysis_df, "Origin")
destination_summary = summarize_delays(analysis_df, "Dest")

origin_ranked = origin_summary.loc[
    origin_summary["eligible_for_ranking"] & origin_summary["Origin"].notna()
].copy()
destination_ranked = destination_summary.loc[
    destination_summary["eligible_for_ranking"]
    & destination_summary["Dest"].notna()
].copy()

origin_md = (
    origin_ranked.sort_values("mean_dep_delay", ascending=False).head(15)
    .rename(columns={
        "Origin": "Аэропорт",
        "n_flights": "Рейсов",
        "mean_dep_delay": "Средняя отправления, мин",
        "median_arr_delay": "Медиана прибытия, мин",
        "p90_arr_delay": "90-й процентиль, мин",
        "delayed15_percent": "Доля ≥ 15 мин, %",
    })[["Аэропорт", "Рейсов", "Средняя отправления, мин",
        "Медиана прибытия, мин", "90-й процентиль, мин",
        "Доля ≥ 15 мин, %"]]
)
add_markdown("Аэропорты отправления: 15 с наибольшей средней задержкой",
             md_table(origin_md.set_index("Аэропорт")))

destination_md = (
    destination_ranked.sort_values("delayed15_percent", ascending=False).head(15)
    .rename(columns={
        "Dest": "Аэропорт",
        "n_flights": "Прибытий",
        "mean_arr_delay": "Средняя прибытия, мин",
        "median_arr_delay": "Медиана, мин",
        "p90_arr_delay": "90-й процентиль, мин",
        "delayed15_percent": "Доля ≥ 15 мин, %",
    })[["Аэропорт", "Прибытий", "Средняя прибытия, мин", "Медиана, мин",
        "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
)
add_markdown("Аэропорты назначения: 15 с наибольшей долей задержек",
             md_table(destination_md.set_index("Аэропорт")))

top_destinations = (
    destination_ranked.nlargest(15, "n_flights")
    .sort_values("delayed15_percent")
)
figure, axis = plt.subplots(figsize=(11, 6))
axis.barh(top_destinations["Dest"].astype(str),
          top_destinations["delayed15_percent"], color="darkorange")
axis.set_title("Доля задержек прибытия ≥ 15 минут: "
               "15 крупнейших аэропортов назначения")
axis.set_xlabel("Доля рейсов аналитической выборки, %")
axis.set_ylabel("Аэропорт назначения")
for position, (value, flights) in enumerate(zip(
        top_destinations["delayed15_percent"], top_destinations["n_flights"])):
    axis.text(value + 0.2, position, f"{value:.1f} (n={int(flights)})",
              va="center", fontsize=8)
axis.set_xlim(0, top_destinations["delayed15_percent"].max() * 1.25)
axis.grid(axis="x", alpha=0.3)
save_figure("лаб5_03_аэропорты_назначения")

print("Аэропортов отправления всего / после порога:",
      len(origin_summary), "/", len(origin_ranked))
print("Аэропортов назначения всего / после порога:",
      len(destination_summary), "/", len(destination_ranked))


# ---------------------------------------------------------------------------
# Шаг 7. Маршруты
# ---------------------------------------------------------------------------

route_summary = summarize_delays(analysis_df, "Route")
route_ranked = route_summary.loc[
    (route_summary["n_flights"] >= MIN_CELL_SIZE) & route_summary["Route"].notna()
].copy()

route_carrier_counts = (
    analysis_df.groupby("Route", observed=True)["UniqueCarrier"]
    .nunique()
    .rename("n_carriers")
    .reset_index()
)
route_summary = route_summary.merge(
    route_carrier_counts, on="Route", how="left", validate="one_to_one"
)

route_md = (
    route_ranked.sort_values("delayed15_percent", ascending=False).head(15)
    .merge(route_carrier_counts, on="Route", how="left")
    .rename(columns={
        "Route": "Маршрут",
        "n_flights": "Рейсов",
        "n_carriers": "Перевозчиков",
        "mean_arr_delay": "Средняя прибытия, мин",
        "median_arr_delay": "Медиана, мин",
        "p90_arr_delay": "90-й процентиль, мин",
        "delayed15_percent": "Доля ≥ 15 мин, %",
    })[["Маршрут", "Рейсов", "Перевозчиков", "Средняя прибытия, мин",
        "Медиана, мин", "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
)
add_markdown("Маршруты: наибольшая доля задержек при не менее 100 рейсах", md_table(
    route_md.set_index("Маршрут")
))

route_top_n = (
    route_summary.sort_values("n_flights", ascending=False).head(10)
    .rename(columns={
        "Route": "Маршрут",
        "n_flights": "Рейсов",
        "n_carriers": "Перевозчиков",
        "delayed15_percent": "Доля ≥ 15 мин, %",
        "median_arr_delay": "Медиана, мин",
    })[["Маршрут", "Рейсов", "Перевозчиков", "Медиана, мин",
        "Доля ≥ 15 мин, %"]]
)
add_markdown("Маршруты: 10 самых загруженных", md_table(
    route_top_n.set_index("Маршрут")
))


# ---------------------------------------------------------------------------
# Шаг 8. Ранжирование перевозчиков
# ---------------------------------------------------------------------------

carrier_ranked = carrier_summary.loc[
    carrier_summary["eligible_for_ranking"]
    & carrier_summary["UniqueCarrier"].notna()
].copy()

ranking_columns = [
    "mean_arr_delay", "median_arr_delay", "p90_arr_delay", "delayed15_percent"
]
for column in ranking_columns:
    carrier_ranked["rank_" + column] = (
        carrier_ranked[column].rank(method="min", ascending=True)
    )

carrier_md = carrier_ranked.rename(columns={
    "UniqueCarrier": "Перевозчик",
    "n_flights": "Рейсов",
    "mean_arr_delay": "Средняя, мин",
    "median_arr_delay": "Медиана, мин",
    "p90_arr_delay": "90-й процентиль, мин",
    "delayed15_percent": "Доля ≥ 15 мин, %",
    "rank_mean_arr_delay": "Ранг (средняя)",
    "rank_median_arr_delay": "Ранг (медиана)",
    "rank_p90_arr_delay": "Ранг (90-й п.)",
    "rank_delayed15_percent": "Ранг (доля ≥ 15)",
})[["Перевозчик", "Рейсов", "Средняя, мин", "Медиана, мин",
    "90-й процентиль, мин", "Доля ≥ 15 мин, %", "Ранг (средняя)",
    "Ранг (медиана)", "Ранг (90-й п.)", "Ранг (доля ≥ 15)"]]
carrier_md = carrier_md.sort_values("Ранг (доля ≥ 15)")
add_markdown("Ранжирование перевозчиков по четырём показателям",
             md_table(carrier_md.set_index("Перевозчик")))


# ---------------------------------------------------------------------------
# Шаг 9. Отмены и перенаправления
# ---------------------------------------------------------------------------

valid_status = (
    all_df["Cancelled"].isin([0, 1])
    & all_df["Diverted"].isin([0, 1])
    & ~(all_df["Cancelled"].eq(1) & all_df["Diverted"].eq(1))
)
status_df = all_df.loc[valid_status].copy()
status_df["CompletedNormally"] = (
    status_df["Cancelled"].eq(0) & status_df["Diverted"].eq(0)
)

status_summary = (
    status_df.groupby("UniqueCarrier", dropna=False, observed=True)
    .agg(
        n_status_known=("Cancelled", "size"),
        cancelled_count=("Cancelled", "sum"),
        diverted_count=("Diverted", "sum"),
        completed_count=("CompletedNormally", "sum"),
    )
    .reset_index()
)
status_summary["cancelled_percent"] = (
    100 * status_summary["cancelled_count"] / status_summary["n_status_known"]
)
status_summary["diverted_percent"] = (
    100 * status_summary["diverted_count"] / status_summary["n_status_known"]
)

excluded_status = all_df.loc[~valid_status]
if len(excluded_status):
    excluded_counts = (
        excluded_status.groupby("UniqueCarrier", dropna=False, observed=True)
        .size().rename("excluded_status_rows").reset_index()
    )
    status_summary = status_summary.merge(
        excluded_counts, on="UniqueCarrier", how="outer", validate="one_to_one"
    )
else:
    status_summary["excluded_status_rows"] = 0
status_summary["excluded_status_rows"] = (
    status_summary["excluded_status_rows"].fillna(0).astype(int)
)

print("Строк с некорректным статусом:", int((~valid_status).sum()))

status_md = (
    status_summary.sort_values("n_status_known", ascending=False)
    .rename(columns={
        "UniqueCarrier": "Перевозчик",
        "n_status_known": "Рейсов со статусом",
        "cancelled_count": "Отменено",
        "cancelled_percent": "Отменено, %",
        "diverted_count": "Перенаправлено",
        "diverted_percent": "Перенаправлено, %",
        "completed_count": "Выполнено",
    })[["Перевозчик", "Рейсов со статусом", "Отменено", "Отменено, %",
        "Перенаправлено", "Перенаправлено, %", "Выполнено"]]
)
add_markdown("Отмены и перенаправления по перевозчикам", md_table(
    status_md.set_index("Перевозчик")
))


# ---------------------------------------------------------------------------
# Шаг 10. Объединённая таблица
# ---------------------------------------------------------------------------

carrier_dashboard = carrier_summary.merge(
    status_summary, on="UniqueCarrier", how="outer", validate="one_to_one"
)
dashboard_md = (
    carrier_dashboard.sort_values("n_status_known", ascending=False)
    .rename(columns={
        "UniqueCarrier": "Перевозчик",
        "n_status_known": "Рейсов со статусом",
        "cancelled_percent": "Отменено, %",
        "diverted_percent": "Перенаправлено, %",
        "n_flights": "Рейсов в анализе",
        "delayed15_percent": "Доля ≥ 15 мин, %",
        "mean_arr_delay": "Средняя прибытия, мин",
    })[["Перевозчик", "Рейсов со статусом", "Отменено, %",
        "Перенаправлено, %", "Рейсов в анализе", "Доля ≥ 15 мин, %",
        "Средняя прибытия, мин"]]
)
add_markdown("Объединённая таблица показателей перевозчиков", md_table(
    dashboard_md.set_index("Перевозчик")
))


# ---------------------------------------------------------------------------
# Шаг 11. Стандартизация
# ---------------------------------------------------------------------------


def standardization_for_pair(frame, carriers, min_cell=MIN_CELL_SIZE):
    pair_df = frame.loc[
        frame["UniqueCarrier"].isin(carriers)
        & frame["Route"].notna()
        & frame["Month"].between(1, 12)
    ].copy()

    cell_summary = (
        pair_df.groupby(["Route", "Month", "UniqueCarrier"], observed=True)
        .agg(n=("ArrDelay", "size"), p=("ArrivalDelayed15", "mean"))
        .reset_index()
    )

    n_wide = cell_summary.pivot(
        index=["Route", "Month"], columns="UniqueCarrier", values="n"
    ).reindex(columns=carriers)
    p_wide = cell_summary.pivot(
        index=["Route", "Month"], columns="UniqueCarrier", values="p"
    ).reindex(columns=carriers)

    common_mask = n_wide.ge(min_cell).all(axis=1)
    n_common = n_wide.loc[common_mask]
    p_common = p_wide.loc[common_mask]

    if n_common.empty:
        return None, None

    pooled = n_common.sum(axis=1)
    weights = pooled / pooled.sum()

    rows = []
    for carrier in carriers:
        carrier_rows = frame.loc[frame["UniqueCarrier"].eq(carrier)]
        common_n = int(n_common[carrier].sum())
        common_delayed = (n_common[carrier] * p_common[carrier]).sum()
        rows.append({
            "UniqueCarrier": carrier,
            "n_all_analysis": len(carrier_rows),
            "raw_all_percent": carrier_rows["ArrivalDelayed15"].mean() * 100,
            "n_common_cells": common_n,
            "common_coverage_percent": 100 * common_n / len(carrier_rows),
            "raw_common_percent": 100 * common_delayed / common_n,
            "standardized_percent": 100 * (weights * p_common[carrier]).sum(),
        })

    comparison = pd.DataFrame(rows)
    cells = (
        n_common.add_prefix("n_").join(p_common.add_prefix("p_"))
        .assign(weight=weights).reset_index()
    )
    return comparison, cells


all_carriers = (
    analysis_df["UniqueCarrier"].dropna().value_counts().index.tolist()
)
selected_carriers = all_carriers[:2]


def standardization_feasibility(frame, carriers, thresholds=(100, 50, 20)):
    pairs = list(itertools.combinations(carriers, 2))
    cells_by_pair = {}
    for pair in pairs:
        pair_df = frame.loc[
            frame["UniqueCarrier"].isin(pair)
            & frame["Route"].notna()
            & frame["Month"].between(1, 12)
        ]
        n_wide = (
            pair_df.groupby(["Route", "Month", "UniqueCarrier"], observed=True)
            .size().unstack("UniqueCarrier").reindex(columns=list(pair))
        )
        cells_by_pair[pair] = n_wide

    rows = []
    for threshold in thresholds:
        found = 0
        best_cells = 0
        best_pair = "—"
        for pair, n_wide in cells_by_pair.items():
            common = int(n_wide.ge(threshold).all(axis=1).sum())
            if common:
                found += 1
                if common > best_cells:
                    best_cells = common
                    best_pair = f"{pair[0]}–{pair[1]}"
        rows.append({
            "Порог": threshold,
            "Пар проверено": len(pairs),
            "Пар с общими ячейками": found,
            "Максимум общих ячеек": best_cells,
            "Пара с максимумом": best_pair,
        })
    return pd.DataFrame(rows)


feasibility = standardization_feasibility(analysis_df, all_carriers[:8])
add_markdown("Возможность стандартизованного сравнения", md_table(
    feasibility.set_index("Порог")
))

standardized_comparison, standardization_cells = standardization_for_pair(
    analysis_df, selected_carriers
)

if standardized_comparison is None:
    # ищем пару среди восьми крупнейших с наибольшим числом общих ячеек
    best = None
    candidates = all_carriers[:8]
    for first_index in range(len(candidates)):
        for second_index in range(first_index + 1, len(candidates)):
            pair = [candidates[first_index], candidates[second_index]]
            comparison, cells = standardization_for_pair(analysis_df, pair)
            if comparison is not None and cells is not None:
                if best is None or len(cells) > len(best[2]):
                    best = (comparison, cells, len(cells))
    if best is not None:
        standardized_comparison, standardization_cells = best[0], best[1]
        selected_carriers = standardized_comparison["UniqueCarrier"].tolist()

print("Стандартизация, перевозчики:", selected_carriers)

if standardized_comparison is not None:
    std_md = standardized_comparison.rename(columns={
        "UniqueCarrier": "Перевозчик",
        "n_all_analysis": "Рейсов в анализе",
        "raw_all_percent": "Доля ≥ 15 мин на всех рейсах, %",
        "n_common_cells": "Рейсов в общих ячейках",
        "common_coverage_percent": "Охват, %",
        "raw_common_percent": "Доля ≥ 15 мин в общих ячейках, %",
        "standardized_percent": "Стандартизованная доля, %",
    })[["Перевозчик", "Рейсов в анализе", "Доля ≥ 15 мин на всех рейсах, %",
        "Рейсов в общих ячейках", "Охват, %",
        "Доля ≥ 15 мин в общих ячейках, %", "Стандартизованная доля, %"]]
    add_markdown("Стандартизованное сравнение двух перевозчиков", md_table(
        std_md.set_index("Перевозчик")
    ))
else:
    add_markdown(
        "Стандартизованное сравнение двух перевозчиков",
        "Общих ячеек «маршрут — месяц» с не менее чем 100 рейсами "
        "у каждого перевозчика не нашлось, поэтому прямая стандартизация "
        "не выполняется.",
    )


# ---------------------------------------------------------------------------
# Шаг 12. Чувствительность
# ---------------------------------------------------------------------------

sensitivity_rows = []
for min_size in [100, 500, 1000, 5000]:
    eligible = origin_summary.loc[
        origin_summary["Origin"].notna()
        & (origin_summary["n_flights"] >= min_size)
    ]
    top_airports = (
        eligible.nlargest(5, "delayed15_percent")["Origin"]
        .astype(str).tolist()
    )
    sensitivity_rows.append({
        "Порог": min_size,
        "Аэропортов": len(eligible),
        "Топ-5 по доле ≥ 15 мин": ", ".join(top_airports),
    })
sensitivity_table = pd.DataFrame(sensitivity_rows)
add_markdown("Чувствительность к минимальному размеру группы", md_table(
    sensitivity_table.set_index("Порог")
))


# ---------------------------------------------------------------------------
# Индивидуальное задание. Вариант 4
# ---------------------------------------------------------------------------

top5 = status_summary.nlargest(5, "n_status_known")["UniqueCarrier"].tolist()

variant = status_summary.loc[status_summary["UniqueCarrier"].isin(top5)].merge(
    carrier_summary[["UniqueCarrier", "n_flights", "delayed15_percent",
                     "mean_arr_delay"]],
    on="UniqueCarrier", how="left", validate="one_to_one",
)
variant["rank_cancel"] = variant["cancelled_percent"].rank(ascending=False)
variant["rank_delay"] = variant["delayed15_percent"].rank(ascending=False)

variant_md = variant.rename(columns={
    "UniqueCarrier": "Перевозчик",
    "n_status_known": "Рейсов со статусом",
    "cancelled_count": "Отменено",
    "cancelled_percent": "Доля отмен, %",
    "diverted_count": "Перенаправлено",
    "diverted_percent": "Доля перенаправлений, %",
    "n_flights": "Рейсов в анализе",
    "delayed15_percent": "Доля задержек ≥ 15 мин, %",
    "rank_cancel": "Ранг по отменам",
    "rank_delay": "Ранг по задержкам",
})[["Перевозчик", "Рейсов со статусом", "Отменено", "Доля отмен, %",
    "Перенаправлено", "Доля перенаправлений, %", "Рейсов в анализе",
    "Доля задержек ≥ 15 мин, %", "Ранг по отменам", "Ранг по задержкам"]]
variant_md = variant_md.sort_values("Доля отмен, %", ascending=False)
add_markdown("Вариант 4: отмены и задержки пяти крупнейших перевозчиков",
             md_table(variant_md.set_index("Перевозчик")))

variant = variant.sort_values("cancelled_percent", ascending=True)
figure, axis = plt.subplots(figsize=(9, 5))
bars = axis.barh(variant["UniqueCarrier"], variant["cancelled_percent"],
                 color="indianred")
axis.set_title(
    "Доля отмен, % (знаменатель — все рейсы с известным статусом)"
)
axis.set_xlabel("Доля отменённых рейсов, %")
axis.set_ylabel("Перевозчик")
for bar, value, total in zip(bars, variant["cancelled_percent"],
                             variant["n_status_known"]):
    axis.text(value + 0.05, bar.get_y() + bar.get_height() / 2,
              f"{value:.2f}% (n={int(total)})", va="center", fontsize=8)
axis.set_xlim(0, max(variant["cancelled_percent"].max() * 1.4, 0.5))
axis.grid(axis="x", alpha=0.3)
save_figure("лаб5_04_отмены_топ5")

variant = variant.sort_values("delayed15_percent", ascending=True)
figure, axis = plt.subplots(figsize=(9, 5))
bars = axis.barh(variant["UniqueCarrier"], variant["delayed15_percent"],
                 color="steelblue")
axis.set_title(
    "Доля задержек прибытия ≥ 15 мин, % "
    "(знаменатель — выполненные рейсы аналитической выборки)"
)
axis.set_xlabel("Доля рейсов с задержкой ≥ 15 минут, %")
axis.set_ylabel("Перевозчик")
for bar, value, total in zip(bars, variant["delayed15_percent"],
                             variant["n_flights"]):
    axis.text(value + 0.2, bar.get_y() + bar.get_height() / 2,
              f"{value:.2f}% (n={int(total)})", va="center", fontsize=8)
axis.set_xlim(0, variant["delayed15_percent"].max() * 1.25)
axis.grid(axis="x", alpha=0.3)
save_figure("лаб5_05_задержки_топ5")

# сопоставление двух показателей по всем перевозчикам выше порога
scatter_data = carrier_ranked.merge(
    status_summary[["UniqueCarrier", "cancelled_percent"]],
    on="UniqueCarrier", how="inner", validate="one_to_one",
)
figure, axis = plt.subplots(figsize=(9, 6))
axis.scatter(scatter_data["cancelled_percent"],
             scatter_data["delayed15_percent"],
             s=scatter_data["n_flights"] / 30, alpha=0.6, color="teal")
for _, row in scatter_data.iterrows():
    axis.annotate(row["UniqueCarrier"],
                  (row["cancelled_percent"], row["delayed15_percent"]),
                  fontsize=8, xytext=(3, 3), textcoords="offset points")
axis.set_xlabel("Доля отмен, % (все рейсы с известным статусом)")
axis.set_ylabel("Доля задержек ≥ 15 мин, % (аналитическая выборка)")
axis.set_title("Отмены и задержки по перевозчикам: разные знаменатели")
axis.grid(alpha=0.3)
save_figure("лаб5_06_отмены_и_задержки")

combined_corr = scatter_data[["cancelled_percent", "delayed15_percent"]].corr().iloc[0, 1]
print("Корреляция долей отмен и задержек (перевозчики выше порога):",
      round(float(combined_corr), 3))


# ---------------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------------

tables_to_save = {
    "monthly_summary": monthly_summary,
    "weekday_summary": weekday_summary,
    "hourly_summary": hourly_summary,
    "origin_summary": origin_summary,
    "destination_summary": destination_summary,
    "route_summary": route_summary,
    "carrier_summary": carrier_summary,
    "carrier_ranked": carrier_ranked,
    "status_summary": status_summary,
    "carrier_dashboard": carrier_dashboard,
    "group_size_sensitivity": sensitivity_table,
    "variant4_top5": variant,
}
for name, table in tables_to_save.items():
    save_table(table, f"work_05_{name}")

if standardized_comparison is not None:
    save_table(standardized_comparison, "work_05_standardized_comparison")
    save_table(standardization_cells, "work_05_standardization_cells")

TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"[таблицы Markdown] {TABLES_PATH.name}")
print("Работа № 5 завершена.")
