"""Компьютерная работа № 6.

Прогнозирование значительной задержки прибытия по признакам,
известным до отправления.
Индивидуальное задание — вариант 4 «Ограничение числа предупреждений».
"""

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
RESULT_PATH = REPORT_DIR / "work_06_results.json"

for directory in [REPORT_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 100)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True
plt.rcParams["font.family"] = "DejaVu Sans"

RESULTS = {}


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[рисунок] figures/{filename}")


def print_table(frame, decimals=4):
    print(frame.round(decimals).to_string())


print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scikit-learn:", sklearn.__version__)


# ---------------------------------------------------------------------------
# Шаг 2. Загрузка и контроль исходной выборки
# ---------------------------------------------------------------------------

source_df = pd.read_parquet(
    ROOT / "data/processed/flights_2008_delay_analysis.parquet"
)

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
print("Доля положительного класса, %:", round(model_df["TargetDelayed15"].mean() * 100, 2))

RESULTS["n_source"] = int(len(source_df))
RESULTS["n_model"] = int(len(model_df))
RESULTS["n_positive"] = int(model_df["TargetDelayed15"].sum())
RESULTS["n_extra_excluded"] = int((~eligible_mask).sum())
RESULTS["positive_share_model_percent"] = float(model_df["TargetDelayed15"].mean() * 100)

del source_df


# ---------------------------------------------------------------------------
# Шаг 3. Формирование разрешённых признаков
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
categorical_features = ["UniqueCarrier", "Origin", "Dest", "Month", "DayOfWeek"]
feature_columns = numeric_features + categorical_features

for column in numeric_features:
    model_df[column] = pd.to_numeric(model_df[column], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

for column in ["Distance", "CRSElapsedTime"]:
    model_df.loc[model_df[column] <= 0, column] = np.nan

for column in categorical_features:
    text = model_df[column].astype("string").str.strip().replace("", pd.NA)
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

print_table(model_df[feature_columns + ["TargetDelayed15"]].head())


# ---------------------------------------------------------------------------
# Шаг 4. Временное разделение
# ---------------------------------------------------------------------------

train_start = pd.Timestamp("2008-01-01")
valid_start = pd.Timestamp("2008-09-01")
test_start = pd.Timestamp("2008-11-01")
period_end = pd.Timestamp("2009-01-01")

train_full = model_df.loc[
    (model_df["FlightDate"] >= train_start) & (model_df["FlightDate"] < valid_start)
].copy()
valid_full = model_df.loc[
    (model_df["FlightDate"] >= valid_start) & (model_df["FlightDate"] < test_start)
].copy()
test_full = model_df.loc[
    (model_df["FlightDate"] >= test_start) & (model_df["FlightDate"] < period_end)
].copy()

outside_period_count = (
    len(model_df) - len(train_full) - len(valid_full) - len(test_full)
)
print("Строк вне заданного периода:", outside_period_count)

for name, frame in [("train", train_full), ("validation", valid_full), ("test", test_full)]:
    if frame.empty:
        raise ValueError(f"Выборка {name} пуста. Проверьте календарный охват файла.")
    if frame["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"В выборке {name} отсутствует один из классов.")

assert train_full["FlightDate"].max() < valid_full["FlightDate"].min()
assert valid_full["FlightDate"].max() < test_full["FlightDate"].min()


# ---------------------------------------------------------------------------
# Шаг 5. Ограничение вычислительного объёма
# ---------------------------------------------------------------------------

TRAIN_LIMIT = 200_000
VALID_LIMIT = 100_000
TEST_LIMIT = 100_000


def sample_period(frame, limit, random_state):
    if limit is None or len(frame) <= limit:
        return frame.copy()
    return (
        frame.sample(n=limit, random_state=random_state)
        .sort_values(["FlightDate", "SourceRowID"])
        .copy()
    )


train_df = sample_period(train_full, TRAIN_LIMIT, RANDOM_STATE)
valid_df = sample_period(valid_full, VALID_LIMIT, RANDOM_STATE + 1)
test_df = sample_period(test_full, TEST_LIMIT, RANDOM_STATE + 2)

split_rows = []
for name, full, used in [
    ("train", train_full, train_df),
    ("validation", valid_full, valid_df),
    ("test", test_full, test_df),
]:
    if used["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"После выборки в {name} отсутствует один из классов.")
    split_rows.append({
        "split": name,
        "n_available": len(full),
        "n_used": len(used),
        "date_min": used["FlightDate"].min(),
        "date_max": used["FlightDate"].max(),
        "positive_percent_available": full["TargetDelayed15"].mean() * 100,
        "positive_percent_used": used["TargetDelayed15"].mean() * 100,
    })

split_summary = pd.DataFrame(split_rows)
print_table(split_summary, 2)

split_summary.to_csv(REPORT_DIR / "work_06_split_summary.csv", index=False)
RESULTS["split_summary"] = split_summary.astype(str).to_dict(orient="records")

del train_full, valid_full, test_full, model_df


# ---------------------------------------------------------------------------
# Шаг 6. Матрицы признаков
# ---------------------------------------------------------------------------

X_train = train_df[feature_columns].copy()
y_train = train_df["TargetDelayed15"].copy()
X_valid = valid_df[feature_columns].copy()
y_valid = valid_df["TargetDelayed15"].copy()
X_test = test_df[feature_columns].copy()
y_test = test_df["TargetDelayed15"].copy()

empty_train_numeric = [
    column for column in numeric_features
    if X_train[column].notna().sum() == 0
]
if empty_train_numeric:
    raise ValueError(
        "В обучении полностью отсутствуют числовые признаки: "
        f"{empty_train_numeric}"
    )

missing_report = pd.DataFrame({
    "train_missing_percent": X_train.isna().mean() * 100,
    "valid_missing_percent": X_valid.isna().mean() * 100,
    "test_missing_percent": X_test.isna().mean() * 100,
})
print_table(missing_report, 2)
missing_report.to_csv(REPORT_DIR / "work_06_feature_missingness.csv")
RESULTS["missingness"] = missing_report.round(4).reset_index().rename(
    columns={"index": "feature"}
).to_dict(orient="records")


# ---------------------------------------------------------------------------
# Шаг 7. Преобразователь и модели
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
            solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
        )),
    ]),
    "decision_tree": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=200, random_state=RANDOM_STATE
        )),
    ]),
}


# ---------------------------------------------------------------------------
# Шаг 8. Оценка и обучение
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
            average_precision_score(y_array, p_array) if has_two_classes else np.nan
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
    metrics = evaluate_probabilities(y_valid, probabilities, threshold=0.5)
    validation_rows.append({"model": name, **metrics})

validation_table = pd.DataFrame(validation_rows)
print_table(validation_table.sort_values("average_precision", ascending=False))

validation_table.to_csv(REPORT_DIR / "work_06_validation_metrics.csv", index=False)
RESULTS["validation_metrics"] = validation_table.round(6).to_dict(orient="records")


# ---------------------------------------------------------------------------
# Шаг 9. Выбор модели и порога на валидации (основная схема)
# ---------------------------------------------------------------------------

candidate_table = validation_table.loc[
    validation_table["model"] != "dummy_prior"
].sort_values(
    ["average_precision", "brier_score", "model"],
    ascending=[False, True, True],
)

best_model_name = candidate_table.iloc[0]["model"]
best_model = models[best_model_name]
best_valid_probabilities = validation_probabilities[best_model_name]

threshold_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)

threshold_rows = []
for threshold in threshold_grid:
    metrics = evaluate_probabilities(y_valid, best_valid_probabilities, float(threshold))
    threshold_rows.append({
        "threshold": float(threshold),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "predicted_positive_percent": metrics["predicted_positive_percent"],
    })

threshold_table = pd.DataFrame(threshold_rows)

best_threshold_row = threshold_table.sort_values(
    ["f1", "threshold"], ascending=[False, False]
).iloc[0]
selected_threshold = float(best_threshold_row["threshold"])

print("Выбранная модель:", best_model_name)
print("Выбранный порог (максимум F1):", selected_threshold)
print_table(best_threshold_row.to_frame("value"))

threshold_table.to_csv(REPORT_DIR / "work_06_validation_thresholds.csv", index=False)
RESULTS["best_model_name"] = best_model_name
RESULTS["selected_threshold_f1"] = selected_threshold
RESULTS["selected_threshold_row"] = {
    k: (None if pd.isna(v) else v) for k, v in best_threshold_row.to_dict().items()
}

plt.figure(figsize=(11, 5))
plt.plot(threshold_table["threshold"], threshold_table["precision"], label="Precision")
plt.plot(threshold_table["threshold"], threshold_table["recall"], label="Recall")
plt.plot(threshold_table["threshold"], threshold_table["f1"], label="F1")
plt.axvline(selected_threshold, color="black", linestyle="--", label="Выбранный порог (F1)")
plt.xlabel("Порог вероятности")
plt.ylabel("Значение метрики")
plt.title("Выбор порога на валидационной выборке")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_06_validation_thresholds.png")


# ---------------------------------------------------------------------------
# Индивидуальное задание, вариант 4. Ограничение числа предупреждений
# ---------------------------------------------------------------------------

WARNING_LIMIT_PERCENT = 20.0

variants = [
    ("V4 при равенстве выбирается больший порог", "higher"),
    ("V4 при равенстве выбирается меньший порог", "lower"),
]

variant_rows = []
variant_rows_by_name = {}

for label, tie_rule in variants:
    # Правило отбора: доля предупреждений не более 20 %, затем максимум recall.
    # Равенство recall разрешается заданным правилом (больший/меньший порог).
    candidates = threshold_table.loc[
        threshold_table["predicted_positive_percent"] <= WARNING_LIMIT_PERCENT
    ]

    if candidates.empty:
        raise ValueError("Нет порогов, удовлетворяющих ограничению.")

    if tie_rule == "higher":
        chosen = candidates.sort_values(
            ["recall", "threshold"], ascending=[False, False]
        ).iloc[0]
    else:
        chosen = candidates.sort_values(
            ["recall", "threshold"], ascending=[False, True]
        ).iloc[0]

    # Проверка правила разрешения равенства
    tied = candidates[np.isclose(candidates["recall"], chosen["recall"])]
    print(f"\n[{label}]")
    print(f"  Подходящих порогов: {len(candidates)}")
    print(
        f"  Максимальный recall: {chosen['recall']:.4f}; "
        f"порогов с равным recall: {len(tied)}"
    )
    print(
        f"  Выбран порог {chosen['threshold']:.2f}: "
        f"предупреждений {chosen['predicted_positive_percent']:.2f} %, "
        f"precision {chosen['precision']:.4f}, recall {chosen['recall']:.4f}"
    )

    row = {
        "label": label,
        "tie_rule": tie_rule,
        "threshold": float(chosen["threshold"]),
        "n_candidates": int(len(candidates)),
        "n_tied_at_max_recall": int(len(tied)),
        "valid_predicted_positive_percent": float(chosen["predicted_positive_percent"]),
        "valid_precision": float(chosen["precision"]),
        "valid_recall": float(chosen["recall"]),
        "valid_f1": float(chosen["f1"]),
    }

    variant_rows.append(row)
    variant_rows_by_name[tie_rule] = row

    if tie_rule == "higher":
        v4_threshold = float(chosen["threshold"])

variant_table = pd.DataFrame(variant_rows)
variant_table.to_csv(REPORT_DIR / "work_06_variant4_thresholds.csv", index=False)
RESULTS["variant4"] = variant_rows

# Таблица порогов около ограничения: наглядно показывает, как меняется
# доля предупреждений при спуске по сетке
near_limit = thresholds_near = threshold_table.loc[
    threshold_table["predicted_positive_percent"].between(17.5, 22.5)
].copy()
thresholds_near.to_csv(
    REPORT_DIR / "work_06_variant4_thresholds_near_limit.csv", index=False
)
print("\nПороги около ограничения 20 %:")
print_table(thresholds_near, 4)
RESULTS["variant4_near_limit"] = thresholds_near.round(6).to_dict(orient="records")


# ---------------------------------------------------------------------------
# Шаг 10. Итоговая проверка на тестовой выборке
# ---------------------------------------------------------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]
dummy_test_probabilities = models["dummy_prior"].predict_proba(X_test)[:, 1]

test_configurations = [
    ("dummy_prior_t0.5", dummy_test_probabilities, 0.5),
    (best_model_name + "_t0.5", test_probabilities, 0.5),
    (best_model_name + "_threshold_f1", test_probabilities, selected_threshold),
    (
        best_model_name + "_threshold_v4_20percent",
        test_probabilities,
        v4_threshold,
    ),
]

test_rows = []
for label, probabilities, threshold in test_configurations:
    metrics = evaluate_probabilities(y_test, probabilities, threshold=threshold)
    test_rows.append({"model_configuration": label, **metrics})

test_table = pd.DataFrame(test_rows)
print_table(test_table)
test_table.to_csv(REPORT_DIR / "work_06_test_metrics.csv", index=False)
RESULTS["test_metrics"] = test_table.round(6).to_dict(orient="records")

test_predictions = (test_probabilities >= selected_threshold).astype(int)
matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print("Матрица (порог F1): TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

v4_test_predictions = (test_probabilities >= v4_threshold).astype(int)
v4_matrix = confusion_matrix(y_test, v4_test_predictions, labels=[0, 1])
v4_tn, v4_fp, v4_fn, v4_tp = v4_matrix.ravel()
print("Матрица (порог варианта 4): TN:", v4_tn, "FP:", v4_fp, "FN:", v4_fn, "TP:", v4_tp)
RESULTS["confusion_matrix_threshold_f1"] = {
    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
}
RESULTS["confusion_matrix_threshold_v4"] = {
    "tn": int(v4_tn), "fp": int(v4_fp), "fn": int(v4_fn), "tp": int(v4_tp)
}

fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"wspace": 0.45})
for ax, mat, threshold, title in [
    (axes[0], matrix, selected_threshold, "Порог по максимуму F1"),
    (axes[1], v4_matrix, v4_threshold, "Порог варианта 4 (не более 20 %)"),
]:
    ConfusionMatrixDisplay(
        confusion_matrix=mat,
        display_labels=["Задержка < 15 мин", "Задержка ≥ 15 мин"],
    ).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"Тестовая матрица ошибок\n{title}, порог {threshold:.2f}", fontsize=11)
    ax.set_xlabel("Прогноз модели")
    ax.set_ylabel("Фактический класс")
    ax.grid(False)

save_figure("work_06_test_confusion_matrix.png")

# Целевая доля 20 % на тесте: если ставим ровно 20 % самых рискованных рейсов
k = int(round(len(test_probabilities) * WARNING_LIMIT_PERCENT / 100))
order = np.argsort(-test_probabilities, kind="stable")
top_k_mask = np.zeros(len(test_probabilities), dtype=bool)
top_k_mask[order[:k]] = True
top_k_metrics = {
    "n": int(k),
    "share_percent": float(top_k_mask.mean() * 100),
    "precision": float(y_test.to_numpy()[top_k_mask].mean()),
    "recall": float(y_test.to_numpy()[top_k_mask].sum() / y_test.sum()),
}
print("\nТестовая выборка, ровно 20 % самых рискованных рейсов:", top_k_metrics)
RESULTS["test_top20_direct"] = top_k_metrics


# ---------------------------------------------------------------------------
# Шаг 11. ROC-, PR-кривые и калибровка
# ---------------------------------------------------------------------------

fpr, tpr, _ = roc_curve(y_test, test_probabilities)
precision_values, recall_values, _ = precision_recall_curve(y_test, test_probabilities)
test_prevalence = float(y_test.mean())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(fpr, tpr, label=best_model_name)
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Постоянный прогноз")
axes[0].set_title("ROC-кривая на тестовой выборке")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(recall_values, precision_values, label=best_model_name)
axes[1].axhline(test_prevalence, linestyle="--", color="gray",
                label="Доля положительного класса")
axes[1].set_title("Precision–recall-кривая на тестовой выборке")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)
save_figure("work_06_test_roc_pr.png")

observed_fraction, mean_predicted_probability = calibration_curve(
    y_test, test_probabilities, n_bins=10, strategy="quantile"
)

plt.figure(figsize=(7, 6))
plt.plot(mean_predicted_probability, observed_fraction, marker="o", label="Модель")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Идеальное соответствие")
plt.xlabel("Средняя прогнозируемая вероятность в группе")
plt.ylabel("Наблюдаемая доля задержек в группе")
plt.title("Диагностический график калибровки на тесте")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_06_test_calibration.png")

RESULTS["calibration"] = {
    "observed_fraction": [float(x) for x in observed_fraction],
    "mean_predicted_probability": [float(x) for x in mean_predicted_probability],
}
RESULTS["test_prevalence"] = test_prevalence


# ---------------------------------------------------------------------------
# Шаг 12. Анализ ошибок по группам
# ---------------------------------------------------------------------------

prediction_report = test_df[
    ["SourceRowID", "FlightDate", "UniqueCarrier", "Origin", "Dest", "TargetDelayed15"]
].copy()
prediction_report["PredictedProbability"] = test_probabilities
prediction_report["PredictedClass"] = test_predictions
prediction_report["IsError"] = (
    prediction_report["PredictedClass"] != prediction_report["TargetDelayed15"]
)
prediction_report["MonthNumber"] = prediction_report["FlightDate"].dt.month

group_error_rows = []
for group_type, column in [
    ("month", "MonthNumber"),
    ("carrier", "UniqueCarrier"),
    ("origin", "Origin"),
]:
    for group_value, group in prediction_report.groupby(
        column, dropna=False, observed=True
    ):
        if len(group) < 500:
            continue
        group_metrics = evaluate_probabilities(
            group["TargetDelayed15"],
            group["PredictedProbability"],
            threshold=selected_threshold,
        )
        v4_metrics = evaluate_probabilities(
            group["TargetDelayed15"],
            group["PredictedProbability"],
            threshold=v4_threshold,
        )
        group_error_rows.append({
            "group_type": group_type,
            "group_value": str(group_value),
            **group_metrics,
            "v4_predicted_positive_percent": v4_metrics["predicted_positive_percent"],
            "v4_precision": v4_metrics["precision"],
            "v4_recall": v4_metrics["recall"],
        })

group_error_table = pd.DataFrame(group_error_rows)
print_table(group_error_table)

prediction_report.to_csv(REPORT_DIR / "work_06_test_predictions.csv", index=False)
group_error_table.to_csv(REPORT_DIR / "work_06_test_group_metrics.csv", index=False)
RESULTS["group_metrics"] = group_error_table.round(6).to_dict(orient="records")


# ---------------------------------------------------------------------------
# Шаг 13. Категории, отсутствовавшие в обучении
# ---------------------------------------------------------------------------

unseen_rows = []
for column in categorical_features:
    known_categories = set(X_train[column].dropna().unique())
    for split_name, frame in [("validation", X_valid), ("test", X_test)]:
        nonmissing = frame[column].notna()
        unseen = nonmissing & ~frame[column].isin(known_categories)
        unseen_rows.append({
            "feature": column,
            "split": split_name,
            "unseen_rows": int(unseen.sum()),
            "unseen_percent": float(unseen.mean() * 100),
            "unseen_values": ", ".join(
                sorted(frame.loc[unseen, column].astype(str).unique().tolist())
            ),
        })

unseen_table = pd.DataFrame(unseen_rows)
print_table(unseen_table, 2)
unseen_table.to_csv(REPORT_DIR / "work_06_unseen_categories.csv", index=False)
RESULTS["unseen_categories"] = unseen_table.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Шаг 14. Сохранение модели и паспорта эксперимента
# ---------------------------------------------------------------------------

model_path = MODEL_DIR / "work_06_delayed15_model.joblib"
metadata_path = MODEL_DIR / "work_06_delayed15_metadata.json"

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
    "threshold_selection_metric": "validation_f1",
    "variant4_threshold": v4_threshold,
    "variant4_rule": (
        "validation predicted_positive_percent <= 20; max recall; "
        "tie-break: higher threshold"
    ),
    "model_selection_metric": "validation_average_precision",
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_period": ["2008-01-01", "2008-08-31"],
    "validation_period": ["2008-09-01", "2008-10-31"],
    "test_period": ["2008-11-01", "2008-12-31"],
    "sample_limits": {"train": TRAIN_LIMIT, "validation": VALID_LIMIT, "test": TEST_LIMIT},
    "sample_sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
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
restored_probabilities = restored_model.predict_proba(X_test.iloc[:check_size])[:, 1]
np.testing.assert_allclose(restored_probabilities, test_probabilities[:check_size])

print("Модель сохранена:", model_path)
print("Паспорт эксперимента сохранён:", metadata_path)
print("Проверка повторной загрузки пройдена.")

RESULTS["metadata"] = metadata


# ---------------------------------------------------------------------------
# Дополнительно: параметры выбранной модели и доля предупреждений по тесту
# ---------------------------------------------------------------------------

if best_model_name == "logistic_regression":
    classifier = best_model.named_steps["classifier"]
    n_coefficients = int(classifier.coef_.size)
    print("Число коэффициентов модели (включая one-hot):", n_coefficients)
    RESULTS["n_coefficients"] = n_coefficients

RESULTS["versions"] = {
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "sklearn": sklearn.__version__,
}

# Доля предупреждений по месяцам теста при V4-пороге
v4_by_month = prediction_report.groupby("MonthNumber").apply(
    lambda g: pd.Series({
        "n": len(g),
        "predicted_positive_percent": float(
            (g["PredictedProbability"] >= v4_threshold).mean() * 100
        ),
        "actual_positive_percent": float(g["TargetDelayed15"].mean() * 100),
    }),
    include_groups=False,
)
print("\nДоля предупреждений по месяцам теста (порог V4):")
print_table(v4_by_month, 2)
v4_by_month.to_csv(REPORT_DIR / "work_06_variant4_by_month.csv")
RESULTS["variant4_by_month"] = v4_by_month.round(4).reset_index().to_dict(orient="records")

with open(RESULT_PATH, "w", encoding="utf-8") as file:
    json.dump(RESULTS, file, ensure_ascii=False, indent=2, default=str)

print("Работа № 6 завершена. Числа сохранены в", RESULT_PATH)
