"""Компьютерная работа № 6.

Прогнозирование значительной задержки прибытия по признакам,
известным до отправления.
Индивидуальное задание — вариант 4 «Ограничение числа предупреждений».
"""

import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    md_table,
    plt,
    save_figure,
    save_table,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TABLES_PATH = REPORTS_DIR / "work_06_tables.md"

md_sections: list[str] = []


def add_markdown(title: str, body: str) -> None:
    md_sections.append(f"## {title}\n\n{body}\n")


# ---------------------------------------------------------------------------
# Шаг 1. Загрузка и контроль выборки
# ---------------------------------------------------------------------------

source_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")

required_columns = {
    "FlightDate", "UniqueCarrier", "Origin", "Dest",
    "CRSDepTime_Minutes", "Distance", "CRSElapsedTime",
    "ArrDelay", "Cancelled", "Diverted",
}
missing_columns = required_columns - set(source_df.columns)
if missing_columns:
    raise ValueError(f"Отсутствуют поля: {sorted(missing_columns)}")

source_df = source_df.reset_index(drop=True)
source_df["SourceRowID"] = np.arange(len(source_df))
source_df["FlightDate"] = pd.to_datetime(source_df["FlightDate"], errors="coerce")

for column in ["ArrDelay", "CRSDepTime_Minutes", "Distance", "CRSElapsedTime"]:
    source_df[column] = pd.to_numeric(source_df[column], errors="coerce")

finite_target = np.isfinite(source_df["ArrDelay"])

eligible_mask = (
    source_df["Cancelled"].eq(0)
    & source_df["Diverted"].eq(0)
    & finite_target
    & source_df["FlightDate"].notna()
)

model_df = source_df.loc[eligible_mask].copy()
if model_df.empty:
    raise ValueError("После отбора не осталось наблюдений.")

model_df["TargetDelayed15"] = (model_df["ArrDelay"] >= 15).astype("int8")

print("Исходных строк:", len(source_df))
print("Строк для моделирования:", len(model_df))
print("Дополнительно исключено:", int((~eligible_mask).sum()))
print("Доля положительного класса, %:",
      round(model_df["TargetDelayed15"].mean() * 100, 2))

base_table = pd.DataFrame({
    "показатель": [
        "Исходных строк",
        "Строк для моделирования",
        "Дополнительно исключено",
        "Доля положительного класса, %",
        "Период",
    ],
    "значение": [
        f"{len(source_df):,}".replace(",", "\u202f"),
        f"{len(model_df):,}".replace(",", "\u202f"),
        f"{int((~eligible_mask).sum()):,}".replace(",", "\u202f"),
        f"{model_df['TargetDelayed15'].mean() * 100:.2f}".replace(".", ","),
        "01.01.2008 — 31.12.2008",
    ],
})
add_markdown("Исходная выборка и целевая переменная", md_table(
    base_table.set_index("показатель")[["значение"]]
))

# ---------------------------------------------------------------------------
# Шаг 2. Разрешённые признаки
# ---------------------------------------------------------------------------

model_df["Month"] = model_df["FlightDate"].dt.month
model_df["DayOfWeek"] = model_df["FlightDate"].dt.dayofweek + 1

valid_minutes = (
    model_df["CRSDepTime_Minutes"].between(0, 1439)
    & np.isfinite(model_df["CRSDepTime_Minutes"])
)
departure_minutes = model_df["CRSDepTime_Minutes"].where(valid_minutes)

model_df["DepartureHourSin"] = np.sin(2 * np.pi * departure_minutes / 1440)
model_df["DepartureHourCos"] = np.cos(2 * np.pi * departure_minutes / 1440)

numeric_features = [
    "Distance",
    "CRSElapsedTime",
    "DepartureHourSin",
    "DepartureHourCos",
]
categorical_features = [
    "UniqueCarrier",
    "Origin",
    "Dest",
    "Month",
    "DayOfWeek",
]
feature_columns = numeric_features + categorical_features

for column in numeric_features:
    model_df[column] = (
        pd.to_numeric(model_df[column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

for column in ["Distance", "CRSElapsedTime"]:
    model_df.loc[model_df[column] <= 0, column] = np.nan

for column in categorical_features:
    text = (
        model_df[column].astype("string").str.strip().replace("", pd.NA)
    )
    model_df[column] = text.astype(object).where(text.notna(), np.nan)

forbidden_features = {
    "ArrDelay", "DepDelay", "DepTime", "ArrTime",
    "ActualElapsedTime", "AirTime", "TaxiIn", "TaxiOut",
    "Cancelled", "Diverted", "CancellationCode",
    "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
    "ArrivalStatus", "DepartureStatus",
    "DelayChange", "DelayChangeDuringFlight",
    "RecoveredMinutes", "HasCriticalError",
    "HasQualityWarning", "TargetDelayed15", "SourceRowID",
}

leakage_columns = set(feature_columns) & forbidden_features
if leakage_columns:
    raise ValueError(f"Обнаружены запрещённые признаки: {leakage_columns}")

feature_table = pd.DataFrame([
    ["Distance", "числовой", "Расстояние по маршруту, мили", "да (расписание)"],
    ["CRSElapsedTime", "числовой", "Плановая продолжительность, мин", "да (расписание)"],
    ["DepartureHourSin, DepartureHourCos", "числовые",
     "Циклическое кодирование планового времени отправления", "да (расписание)"],
    ["UniqueCarrier", "категориальный", "Перевозчик", "да"],
    ["Origin, Dest", "категориальные", "Аэропорты отправления и назначения", "да"],
    ["Month", "категориальный", "Месяц", "да (календарь)"],
    ["DayOfWeek", "категориальный", "День недели", "да (календарь)"],
], columns=["Признак", "Тип", "Смысл", "Доступность до отправления"])
add_markdown("Признаки модели", md_table(feature_table.set_index("Признак")))

forbidden_table = pd.DataFrame([
    ["ArrDelay, ArrivalStatus", "Целевая переменная и её производная"],
    ["DepDelay, DepTime, ArrTime", "Фактические времена, известны после вылета"],
    ["ActualElapsedTime, AirTime", "Фактическая продолжительность полёта"],
    ["TaxiIn, TaxiOut", "Фактическое руление"],
    ["CarrierDelay, WeatherDelay, NASDelay, SecurityDelay, LateAircraftDelay",
     "Причины задержки, фиксируются после события"],
    ["Cancelled, Diverted, CancellationCode", "Итоговый статус и причина отмены"],
    ["DelayChange, DelayChangeDuringFlight, RecoveredMinutes",
     "Производные от фактических результатов"],
    ["HasCriticalError, HasQualityWarning",
     "Флаги качества зависят от фактических полей"],
    ["TailNum", "Назначение борта не подтверждено на момент прогноза"],
    ["SourceRowID", "Технический идентификатор строки"],
], columns=["Поле", "Причина"])
add_markdown("Запрещённые признаки", md_table(
    forbidden_table.set_index("Поле")
))

# ---------------------------------------------------------------------------
# Шаг 3. Временное разделение
# ---------------------------------------------------------------------------

train_start = pd.Timestamp("2008-01-01")
valid_start = pd.Timestamp("2008-09-01")
test_start = pd.Timestamp("2008-11-01")
period_end = pd.Timestamp("2009-01-01")

train_full = model_df.loc[
    (model_df["FlightDate"] >= train_start)
    & (model_df["FlightDate"] < valid_start)
].copy()
valid_full = model_df.loc[
    (model_df["FlightDate"] >= valid_start)
    & (model_df["FlightDate"] < test_start)
].copy()
test_full = model_df.loc[
    (model_df["FlightDate"] >= test_start)
    & (model_df["FlightDate"] < period_end)
].copy()

outside_period_count = (
    len(model_df) - len(train_full) - len(valid_full) - len(test_full)
)
print("Строк вне заданного периода:", outside_period_count)

for name, frame in [("train", train_full), ("validation", valid_full),
                    ("test", test_full)]:
    if frame.empty:
        raise ValueError(f"Выборка {name} пуста.")
    if frame["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"В выборке {name} отсутствует один из классов.")

assert train_full["FlightDate"].max() < valid_full["FlightDate"].min()
assert valid_full["FlightDate"].max() < test_full["FlightDate"].min()

train_df, valid_df, test_df = train_full.copy(), valid_full.copy(), test_full.copy()

split_rows = []
for name, frame in [("обучение", train_df), ("валидация", valid_df),
                    ("тест", test_df)]:
    split_rows.append({
        "Выборка": name,
        "Рейсов": len(frame),
        "Начало": frame["FlightDate"].min().strftime("%d.%m.%Y"),
        "Конец": frame["FlightDate"].max().strftime("%d.%m.%Y"),
        "Доля класса 1, %": frame["TargetDelayed15"].mean() * 100,
    })
split_summary = pd.DataFrame(split_rows)
add_markdown("Временное разделение", md_table(
    split_summary.set_index("Выборка")
))
save_table(split_summary, "work_06_split_summary")

del train_full, valid_full, test_full, source_df, model_df

# ---------------------------------------------------------------------------
# Шаг 4. Матрицы признаков
# ---------------------------------------------------------------------------

X_train = train_df[feature_columns].copy()
y_train = train_df["TargetDelayed15"].copy()
X_valid = valid_df[feature_columns].copy()
y_valid = valid_df["TargetDelayed15"].copy()
X_test = test_df[feature_columns].copy()
y_test = test_df["TargetDelayed15"].copy()

missing_report = pd.DataFrame({
    "Обучение, %": X_train.isna().mean() * 100,
    "Валидация, %": X_valid.isna().mean() * 100,
    "Тест, %": X_test.isna().mean() * 100,
})
missing_report.index.name = "Признак"
add_markdown("Пропуски входных признаков", md_table(missing_report))
save_table(missing_report.reset_index(), "work_06_feature_missingness")

# ---------------------------------------------------------------------------
# Шаг 5. Преобразователь и модели
# ---------------------------------------------------------------------------


def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


models = {
    "dummy_prior": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior")),
    ]),
    "logistic_regression": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "decision_tree": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=200, random_state=RANDOM_STATE)),
    ]),
}

model_titles = {
    "dummy_prior": "Постоянный прогноз",
    "logistic_regression": "Логистическая регрессия",
    "decision_tree": "Дерево решений",
}

# ---------------------------------------------------------------------------
# Шаг 6. Оценка и обучение
# ---------------------------------------------------------------------------


def evaluate_probabilities(y_true, probabilities, threshold=0.5):
    y_array = np.asarray(y_true, dtype=int)
    p_array = np.asarray(probabilities, dtype=float)
    predictions = (p_array >= threshold).astype(int)

    if len(y_array) != len(p_array):
        raise ValueError("Длины целевой переменной и прогнозов различаются.")
    if not np.isfinite(p_array).all():
        raise ValueError("Прогнозы содержат NaN или бесконечность.")
    if ((p_array < 0) | (p_array > 1)).any():
        raise ValueError("Вероятности должны находиться в [0, 1].")

    has_two_classes = np.unique(y_array).size == 2

    return {
        "n": len(y_array),
        "positive_percent": y_array.mean() * 100,
        "threshold": threshold,
        "predicted_positive_percent": predictions.mean() * 100,
        "accuracy": accuracy_score(y_array, predictions),
        "precision": precision_score(y_array, predictions, zero_division=0),
        "recall": recall_score(y_array, predictions, zero_division=0),
        "f1": f1_score(y_array, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_array, p_array) if has_two_classes else np.nan,
        "average_precision": (
            average_precision_score(y_array, p_array)
            if has_two_classes else np.nan
        ),
        "brier_score": brier_score_loss(y_array, p_array),
    }


validation_probabilities = {}
validation_rows = []
for name, model in models.items():
    print("Обучение:", name)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_valid)[:, 1]
    validation_probabilities[name] = probabilities
    validation_rows.append({
        "model": name,
        **evaluate_probabilities(y_valid, probabilities, threshold=0.5),
    })

validation_table = pd.DataFrame(validation_rows)
validation_md = (
    validation_table.sort_values("average_precision", ascending=False)
    .rename(columns={
        "model": "Модель",
        "n": "Рейсов",
        "positive_percent": "Доля класса 1, %",
        "threshold": "Порог",
        "predicted_positive_percent": "Предупреждений, %",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
        "average_precision": "AP",
        "brier_score": "Brier",
    })
)
validation_md["Модель"] = validation_md["Модель"].map(model_titles)
add_markdown("Валидационные метрики", md_table(
    validation_md.set_index("Модель")
))
save_table(validation_table, "work_06_validation_metrics")

# ---------------------------------------------------------------------------
# Шаг 7. Выбор модели и порога
# ---------------------------------------------------------------------------

candidate_table = validation_table.loc[
    validation_table["model"] != "dummy_prior"
].sort_values(["average_precision", "brier_score", "model"],
              ascending=[False, True, True])

best_model_name = candidate_table.iloc[0]["model"]
best_model = models[best_model_name]
best_valid_probabilities = validation_probabilities[best_model_name]

threshold_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)

threshold_rows = []
for threshold in threshold_grid:
    metrics = evaluate_probabilities(y_valid, best_valid_probabilities,
                                     threshold=float(threshold))
    threshold_rows.append({
        "threshold": float(threshold),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "predicted_positive_percent": metrics["predicted_positive_percent"],
    })
threshold_table = pd.DataFrame(threshold_rows)

best_threshold_row = (
    threshold_table.sort_values(["f1", "threshold"], ascending=[False, False])
    .iloc[0]
)
selected_threshold = float(best_threshold_row["threshold"])

print("Выбранная модель:", best_model_name)
print("Выбранный порог:", selected_threshold)

threshold_md = (
    threshold_table.sort_values("f1", ascending=False).head(12)
    .rename(columns={
        "threshold": "Порог",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "predicted_positive_percent": "Предупреждений, %",
    })
)
add_markdown("Выбор порога на валидации: 12 лучших значений по F1", md_table(
    threshold_md, index=False
))
save_table(threshold_table, "work_06_validation_thresholds")

figure, axis = plt.subplots(figsize=(11, 5))
axis.plot(threshold_table["threshold"], threshold_table["precision"],
          label="Precision")
axis.plot(threshold_table["threshold"], threshold_table["recall"],
          label="Recall")
axis.plot(threshold_table["threshold"], threshold_table["f1"], label="F1")
axis.axvline(selected_threshold, color="black", linestyle="--",
             label="Выбранный порог")
axis.set_xlabel("Порог вероятности")
axis.set_ylabel("Значение метрики")
axis.set_title("Выбор порога на валидационной выборке")
axis.legend()
save_figure("лаб6_01_порог_на_валидации")

# ---------------------------------------------------------------------------
# Шаг 8. Тестовая проверка
# ---------------------------------------------------------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]
dummy_test_probabilities = models["dummy_prior"].predict_proba(X_test)[:, 1]

test_rows = []
for label, probabilities, threshold in [
    ("Постоянный прогноз, порог 0,5", dummy_test_probabilities, 0.5),
    (f"{model_titles[best_model_name]}, порог 0,5", test_probabilities, 0.5),
    (f"{model_titles[best_model_name]}, выбранный порог", test_probabilities,
     selected_threshold),
]:
    test_rows.append({
        "model_configuration": label,
        **evaluate_probabilities(y_test, probabilities, threshold=threshold),
    })
test_table = pd.DataFrame(test_rows)

test_md = test_table.rename(columns={
    "model_configuration": "Конфигурация",
    "n": "Рейсов",
    "positive_percent": "Доля класса 1, %",
    "threshold": "Порог",
    "predicted_positive_percent": "Предупреждений, %",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "average_precision": "AP",
    "brier_score": "Brier",
})
add_markdown("Тестовые метрики", md_table(
    test_md.set_index("Конфигурация")
))
save_table(test_table, "work_06_test_metrics")

test_predictions = (test_probabilities >= selected_threshold).astype(int)
matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

matrix_table = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Фактически < 15 мин", "Фактически ≥ 15 мин"],
    columns=["Прогноз < 15 мин", "Прогноз ≥ 15 мин"],
)
matrix_table.index.name = "Фактический класс"
add_markdown("Матрица ошибок на тесте", md_table(matrix_table))

figure, axis = plt.subplots(figsize=(7, 6))
image = axis.imshow(matrix, cmap="Blues")
for (row, column), value in np.ndenumerate(matrix):
    axis.text(column, row, str(value), ha="center", va="center",
              color="black" if value < matrix.max() / 2 else "white")
axis.set_xticks([0, 1], ["Прогноз < 15 мин", "Прогноз ≥ 15 мин"])
axis.set_yticks([0, 1], ["Фактически < 15 мин", "Фактически ≥ 15 мин"])
axis.set_xlabel("Прогноз модели")
axis.set_ylabel("Фактический класс")
axis.set_title(f"Тестовая матрица ошибок, порог {selected_threshold:.2f}")
figure.colorbar(image, ax=axis)
save_figure("лаб6_02_матрица_ошибок")

# ---------------------------------------------------------------------------
# Шаг 9. ROC, PR и калибровка
# ---------------------------------------------------------------------------

fpr, tpr, _ = roc_curve(y_test, test_probabilities)
precision_values, recall_values, _ = precision_recall_curve(
    y_test, test_probabilities)
test_prevalence = float(y_test.mean())

figure, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(fpr, tpr, label=model_titles[best_model_name])
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray",
             label="Постоянный прогноз")
axes[0].set_title("ROC-кривая на тестовой выборке")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()

axes[1].plot(recall_values, precision_values,
             label=model_titles[best_model_name])
axes[1].axhline(test_prevalence, linestyle="--", color="gray",
                label="Доля положительного класса")
axes[1].set_title("Precision–recall-кривая на тестовой выборке")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
save_figure("лаб6_03_roc_pr")

observed_fraction, mean_predicted_probability = calibration_curve(
    y_test, test_probabilities, n_bins=10, strategy="quantile")
plt.figure(figsize=(7, 6))
plt.plot(mean_predicted_probability, observed_fraction, marker="o",
         label="Модель")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
         label="Идеальное соответствие")
plt.xlabel("Средняя прогнозируемая вероятность в группе")
plt.ylabel("Наблюдаемая доля задержек в группе")
plt.title("Диагностический график калибровки на тесте")
plt.legend()
save_figure("лаб6_04_калибровка")

# ---------------------------------------------------------------------------
# Шаг 10. Анализ ошибок по группам
# ---------------------------------------------------------------------------

prediction_report = test_df[
    ["SourceRowID", "FlightDate", "UniqueCarrier", "Origin", "Dest",
     "TargetDelayed15"]
].copy()
prediction_report["PredictedProbability"] = test_probabilities
prediction_report["PredictedClass"] = test_predictions
prediction_report["IsError"] = (
    prediction_report["PredictedClass"] != prediction_report["TargetDelayed15"]
)
prediction_report["MonthNumber"] = prediction_report["FlightDate"].dt.month

group_error_rows = []
for group_type, column in [("month", "MonthNumber"),
                           ("carrier", "UniqueCarrier"),
                           ("origin", "Origin")]:
    for group_value, group in prediction_report.groupby(
            column, dropna=False, observed=True):
        if len(group) < 500:
            continue
        group_metrics = evaluate_probabilities(
            group["TargetDelayed15"], group["PredictedProbability"],
            threshold=selected_threshold)
        group_error_rows.append({
            "group_type": group_type,
            "group_value": str(group_value),
            **group_metrics,
        })

group_error_table = pd.DataFrame(group_error_rows)
group_titles = {"month": "Месяц", "carrier": "Перевозчик", "origin": "Аэропорт"}
group_md = (
    group_error_table.assign(
        group_type=group_error_table["group_type"].map(group_titles))
    .rename(columns={
        "group_type": "Группа",
        "group_value": "Значение",
        "n": "Рейсов",
        "positive_percent": "Доля класса 1, %",
        "precision": "Precision",
        "recall": "Recall",
        "roc_auc": "ROC-AUC",
        "average_precision": "AP",
        "brier_score": "Brier",
    })[["Группа", "Значение", "Рейсов", "Доля класса 1, %",
        "Precision", "Recall", "ROC-AUC", "AP", "Brier"]]
)
add_markdown("Качество по группам на тесте", md_table(
    group_md.set_index("Группа")
))
save_table(group_error_table, "work_06_test_group_metrics")
save_table(prediction_report, "work_06_test_predictions")

# ---------------------------------------------------------------------------
# Шаг 11. Неизвестные категории
# ---------------------------------------------------------------------------

unseen_rows = []
for column in categorical_features:
    known_categories = set(X_train[column].dropna().unique())
    for split_name, frame in [("валидация", X_valid), ("тест", X_test)]:
        nonmissing = frame[column].notna()
        unseen = nonmissing & ~frame[column].isin(known_categories)
        unseen_rows.append({
            "feature": column,
            "split": split_name,
            "unseen_rows": int(unseen.sum()),
            "unseen_percent": float(unseen.mean() * 100),
            "unseen_values": ", ".join(sorted(
                frame.loc[unseen, column].astype(str).unique().tolist())),
        })

unseen_table = pd.DataFrame(unseen_rows)
unseen_md = unseen_table.rename(columns={
    "feature": "Признак",
    "split": "Выборка",
    "unseen_rows": "Строк",
    "unseen_percent": "Доля, %",
    "unseen_values": "Неизвестные значения",
})
add_markdown("Категории, отсутствовавшие в обучении", md_table(
    unseen_md.set_index("Признак")
))
save_table(unseen_table, "work_06_unseen_categories")

# ---------------------------------------------------------------------------
# Индивидуальное задание. Вариант 4
# ---------------------------------------------------------------------------

WARNING_LIMIT = 20.0

eligible_thresholds = threshold_table.loc[
    threshold_table["predicted_positive_percent"] <= WARNING_LIMIT
].copy()

if eligible_thresholds.empty:
    raise ValueError("Ни один порог не даёт долю предупреждений не выше 20%.")

variant_row = (
    eligible_thresholds
    .sort_values(["recall", "threshold"], ascending=[False, False])
    .iloc[0]
)
variant_threshold = float(variant_row["threshold"])

variant_validation = evaluate_probabilities(
    y_valid, best_valid_probabilities, threshold=variant_threshold)
variant_test = evaluate_probabilities(
    y_test, test_probabilities, threshold=variant_threshold)

print("Вариант 4: порог", variant_threshold,
      "| валидация: предупреждений", round(variant_validation["predicted_positive_percent"], 2),
      "recall", round(variant_validation["recall"], 3))
print("Вариант 4: тест: предупреждений", round(variant_test["predicted_positive_percent"], 2),
      "precision", round(variant_test["precision"], 3),
      "recall", round(variant_test["recall"], 3))

variant_table = pd.DataFrame([
    {
        "Выборка": "Валидация",
        "Порог": variant_threshold,
        "Предупреждений, %": variant_validation["predicted_positive_percent"],
        "Precision": variant_validation["precision"],
        "Recall": variant_validation["recall"],
        "F1": variant_validation["f1"],
    },
    {
        "Выборка": "Тест",
        "Порог": variant_threshold,
        "Предупреждений, %": variant_test["predicted_positive_percent"],
        "Precision": variant_test["precision"],
        "Recall": variant_test["recall"],
        "F1": variant_test["f1"],
    },
])
add_markdown("Вариант 4: порог при ограничении доли предупреждений", md_table(
    variant_table.set_index("Выборка")
))
save_table(variant_table, "work_06_variant4_warning_limit")

figure, axis = plt.subplots(figsize=(11, 5))
axis.plot(threshold_table["threshold"],
          threshold_table["predicted_positive_percent"],
          label="Доля предупреждений, %")
axis.plot(threshold_table["threshold"], threshold_table["recall"] * 100,
          label="Recall, %")
axis.axhline(WARNING_LIMIT, color="red", linestyle=":",
             label="Ограничение 20%")
axis.axvline(variant_threshold, color="black", linestyle="--",
             label="Выбранный порог")
axis.set_xlabel("Порог вероятности")
axis.set_ylabel("Доля, %")
axis.set_title("Вариант 4: доля предупреждений и recall на валидации")
axis.legend()
save_figure("лаб6_05_вариант4_порог")

# ---------------------------------------------------------------------------
# Шаг 12. Сохранение модели и паспорта
# ---------------------------------------------------------------------------

model_path = MODELS_DIR / "work_06_delayed15_model.joblib"
metadata_path = MODELS_DIR / "work_06_delayed15_metadata.json"

joblib.dump(best_model, model_path)

metadata = {
    "task": "conditional_arrival_delay_ge_15",
    "target_definition": "1 if ArrDelay >= 15; otherwise 0",
    "population": (
        "Completed non-diverted flights with known arrival delay; "
        "inherits selection rules of works 3 and 4"
    ),
    "prediction_moment": "Before departure, using scheduled information only",
    "source_file": "flights_2008_delay_analysis.parquet",
    "model_name": best_model_name,
    "threshold": selected_threshold,
    "variant4_threshold": variant_threshold,
    "model_selection_metric": "validation_average_precision",
    "threshold_selection_metric": "validation_f1",
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_period": ["2008-01-01", "2008-08-31"],
    "validation_period": ["2008-09-01", "2008-10-31"],
    "test_period": ["2008-11-01", "2008-12-31"],
    "sample_sizes": {
        "train": len(train_df),
        "validation": len(valid_df),
        "test": len(test_df),
    },
    "random_state": RANDOM_STATE,
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
}

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, ensure_ascii=False, indent=2)

restored_model = joblib.load(model_path)
check_size = min(100, len(X_test))
restored_probabilities = restored_model.predict_proba(
    X_test.iloc[:check_size])[:, 1]
np.testing.assert_allclose(restored_probabilities, test_probabilities[:check_size])
print("Модель сохранена:", model_path.name)
print("Паспорт сохранён:", metadata_path.name)
print("Проверка повторной загрузки пройдена.")

version_table = pd.DataFrame({
    "Компонент": ["Python", "pandas", "NumPy", "scikit-learn"],
    "Версия": [platform.python_version(), pd.__version__,
               np.__version__, sklearn.__version__],
})
add_markdown("Версии библиотек", md_table(
    version_table.set_index("Компонент")
))

TABLES_PATH.write_text("\n".join(md_sections), encoding="utf-8")
print(f"[таблицы Markdown] {TABLES_PATH.name}")
print("Работа № 6 завершена.")
