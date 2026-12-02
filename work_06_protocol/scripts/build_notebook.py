"""Собирает notebooks/work_06.ipynb из ячеек и исполняет его."""

import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "work_06.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Компьютерная работа № 6
## Прогнозирование значительной задержки прибытия по признакам, известным до отправления

**Вариант 4. Ограничение числа предупреждений**

Цель работы — освоить корректную организацию эксперимента бинарной классификации:
сформулировать задачу и момент прогнозирования, исключить недоступную информацию,
разделить данные по времени, сравнить модель с простым ориентиром, зафиксировать
модель и порог до просмотра теста.

**Момент прогнозирования:** до отправления рейса, когда известно только плановое
расписание. Фактические результаты выполнения (`DepDelay`, `ArrTime`, `AirTime`,
`TaxiIn`, `TaxiOut`, причины задержек, статусы отмены и перенаправления) неизвестны.

**Целевая переменная:** $Y_i = 1$, если `ArrDelay` $\geq 15$ мин, иначе 0.

**Область применимости:** модель оценивает условную вероятность
$P(\mathrm{ArrDelay} \geq 15 \mid X,\ \text{рейс выполнен без перенаправления})$.
Отмену, перенаправление, задержку в минутах и её причину модель не прогнозирует.
""")

md("""
### Шаг 1. Импорт библиотек и настройка

Фиксируем `RANDOM_STATE`, создаём каталоги и выводим версии библиотек —
они попадут в паспорт эксперимента.
""")

code(r"""
from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn

from IPython.display import display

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

REPORT_DIR = Path("../reports")
FIGURE_DIR = Path("../figures")
MODEL_DIR = Path("../models")

for directory in [REPORT_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 100)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True
plt.rcParams["font.family"] = "DejaVu Sans"


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.show()


print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
""")

md("""
### Шаг 2. Загрузка и контроль исходной выборки

Используется аналитическая выборка `flights_2008_delay_analysis.parquet`
(результат работ № 3–4): 68 417 выполненных неперенаправленных рейсов 2008 года
с известной задержкой прибытия. Повторный отбор по `Cancelled`, `Diverted`
и конечности `ArrDelay` — защитная мера.
""")

code(r"""
source_df = pd.read_parquet(
    "../data/processed/flights_2008_delay_analysis.parquet"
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

del source_df
""")

md("""
### Шаг 3. Формирование разрешённых признаков

Признаки строятся только из плановой информации: расстояние, плановая
продолжительность, циклическое представление планового времени отправления,
перевозчик, аэропорты, месяц и день недели.

| Признак | Тип | Доступность до отправления |
|---|---|---|
| `Distance` | числовой | да (расписание) |
| `CRSElapsedTime` | числовой | да (расписание) |
| `DepartureHourSin`, `DepartureHourCos` | числовые | да (расписание) |
| `UniqueCarrier` | категориальный | да |
| `Origin`, `Dest` | категориальные | да |
| `Month`, `DayOfWeek` | категориальные | да (календарь) |

Запрещены: `ArrDelay`, `DepDelay`, `DepTime`, `ArrTime`, `ActualElapsedTime`,
`AirTime`, `TaxiIn`, `TaxiOut`, причины задержек, `Cancelled`, `Diverted`,
`CancellationCode`, производные `DelayChange`, `RecoveredMinutes`, флаги качества.
""")

code(r"""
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

display(model_df[feature_columns + ["TargetDelayed15"]].head())
""")

md("""
### Шаг 4. Временное разделение

* обучение — январь–август 2008;
* валидация — сентябрь–октябрь;
* тест — ноябрь–декабрь.

Разделение выполняется по календарной дате до обучения любых преобразований.
""")

code(r"""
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
        raise ValueError(f"Выборка {name} пуста.")
    if frame["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"В выборке {name} отсутствует один из классов.")

assert train_full["FlightDate"].max() < valid_full["FlightDate"].min()
assert valid_full["FlightDate"].max() < test_full["FlightDate"].min()
print("Периоды не пересекаются.")
""")

md("""
### Шаг 5. Ограничение вычислительного объёма

Допускается равномерная случайная выборка **внутри уже выделенных периодов**.
Лимиты 200 000 / 100 000 / 100 000 строк здесь не достигаются: файл содержит
68 417 строк, поэтому используются все наблюдения. Классы не балансируются.
""")

code(r"""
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
    split_rows.append({
        "split": name,
        "n_available": len(full),
        "n_used": len(used),
        "date_min": used["FlightDate"].min().date(),
        "date_max": used["FlightDate"].max().date(),
        "positive_percent_available": full["TargetDelayed15"].mean() * 100,
        "positive_percent_used": used["TargetDelayed15"].mean() * 100,
    })

split_summary = pd.DataFrame(split_rows)
display(split_summary.round(2))

split_summary.to_csv(REPORT_DIR / "work_06_split_summary.csv", index=False)

del train_full, valid_full, test_full, model_df
""")

md("""
### Шаг 6. Матрицы признаков и целевой переменной

Таблица пропусков контролирует данные. Медиана и кодирование категорий
будут вычислены только на обучающей выборке.
""")

code(r"""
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
display(missing_report.round(2))
missing_report.to_csv(REPORT_DIR / "work_06_feature_missingness.csv")
""")

md("""
### Шаг 7. Преобразователь и модели

Числовые признаки: заполнение медианой и стандартизация.
Категориальные: пропуск как отдельная категория `__MISSING__`, затем one-hot
с `handle_unknown="ignore"`. `remainder="drop"` не пропускает лишние столбцы.

Сравниваются три модели: базовая `DummyClassifier(strategy="prior")`,
логистическая регрессия и дерево решений (глубина 6, лист от 200 наблюдений).
""")

code(r"""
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
""")

md("""
### Шаг 8. Функция оценки и обучение

Единая функция проверяет длины, диапазон вероятностей и рассчитывает
accuracy, precision, recall, F1, ROC-AUC, AP и Brier score.
""")

code(r"""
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
display(validation_table.sort_values("average_precision", ascending=False).round(4))

validation_table.to_csv(REPORT_DIR / "work_06_validation_metrics.csv", index=False)
""")

md("""
**Что видно.** У базовой модели при пороге 0,5 нет предупреждений: precision,
recall и F1 равны нулю, а accuracy 0,863 совпадает с долей класса 0. Высокая
accuracy здесь не означает пользы — модель просто всегда говорит «не задержан».
AP базовой модели равна доле положительного класса (0,137).
""")

md("""
### Шаг 9. Выбор модели и порога на валидации

Модель выбирается по максимальной AP, при равенстве — по меньшему Brier score.
Порог выбирается по максимальному F1 на валидации; при равном F1 берётся больший
порог. Эти правила заданы до просмотра теста.
""")

code(r"""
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
display(best_threshold_row.to_frame("value").round(4))

threshold_table.to_csv(REPORT_DIR / "work_06_validation_thresholds.csv", index=False)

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
""")

md("""
### Индивидуальное задание, вариант 4. Ограничение числа предупреждений

**Гипотеза.** Если число предупреждений ограничено 20 % рейсов, порог нужно
поднимать до уровня, при котором предупреждается не более пятой части рейсов.
Выигрыш в precision оплачивается потерями recall.

**Заранее заданный критерий выбора:**

1. на валидации для пороговой сетки 0,05–0,95 с шагом 0,01 считается доля
   рейсов, получающих предупреждение (`predicted_positive_percent`);
2. остаются пороги с долей не более 20 %;
3. среди них выбирается порог с максимальным recall;
4. правило разрешения равенства: при равном recall берётся **больший** порог
   (более консервативное правило, меньше предупреждений при том же recall);
5. выбранный порог фиксируется и применяется к тесту один раз.

Сравнение с основной схемой (порог по максимуму F1) выполняется только
на валидации и в отчёте; тест не используется для пересмотра решения.
""")

code(r"""
WARNING_LIMIT_PERCENT = 20.0

candidates = threshold_table.loc[
    threshold_table["predicted_positive_percent"] <= WARNING_LIMIT_PERCENT
]

if candidates.empty:
    raise ValueError("Нет порогов, удовлетворяющих ограничению.")

chosen = candidates.sort_values(
    ["recall", "threshold"], ascending=[False, False]
).iloc[0]

tied = candidates[np.isclose(candidates["recall"], chosen["recall"])]

print("Порогов в сетке:", len(threshold_table))
print("Порогов, дающих не более 20 % предупреждений:", len(candidates))
print(f"Порогов с максимальным recall {chosen['recall']:.4f}:", len(tied))
print(
    f"Выбран порог {chosen['threshold']:.2f}: "
    f"предупреждений {chosen['predicted_positive_percent']:.2f} %, "
    f"precision {chosen['precision']:.4f}, recall {chosen['recall']:.4f}, "
    f"F1 {chosen['f1']:.4f}"
)

v4_threshold = float(chosen["threshold"])

variant4_row = pd.DataFrame([{
    "rule": "predicted_positive_percent <= 20; max recall; tie -> higher threshold",
    "threshold": v4_threshold,
    "valid_predicted_positive_percent": float(chosen["predicted_positive_percent"]),
    "valid_precision": float(chosen["precision"]),
    "valid_recall": float(chosen["recall"]),
    "valid_f1": float(chosen["f1"]),
    "n_candidates": int(len(candidates)),
    "n_tied_at_max_recall": int(len(tied)),
}])
display(variant4_row.round(4))
variant4_row.to_csv(REPORT_DIR / "work_06_variant4_thresholds.csv", index=False)

near_limit = threshold_table.loc[
    threshold_table["predicted_positive_percent"].between(15.0, 23.0)
].copy()
display(near_limit.round(4))
near_limit.to_csv(
    REPORT_DIR / "work_06_variant4_thresholds_near_limit.csv", index=False
)
""")

md("""
**Почему порог не прижат ровно к 20 %.** Сетка дискретна: при шаге 0,01 переход
от 0,35 к 0,36 сразу сбрасывает долю предупреждений с 21,9 % до 19,6 %.
Порог 0,35 запрещён ограничением, поэтому выбирается 0,36 — ближайший
допустимый снизу. Ограничение выполняется с запасом, а не точно в 20 %.
""")

md("""
### Шаг 10. Итоговая проверка на тестовой выборке

Проверяются четыре зафиксированные конфигурации: базовый ориентир, выбранная
модель при пороге 0,5, при пороге по максимуму F1 и при пороге варианта 4.
""")

code(r"""
test_probabilities = best_model.predict_proba(X_test)[:, 1]
dummy_test_probabilities = models["dummy_prior"].predict_proba(X_test)[:, 1]

test_configurations = [
    ("dummy_prior_t0.5", dummy_test_probabilities, 0.5),
    (best_model_name + "_t0.5", test_probabilities, 0.5),
    (best_model_name + "_threshold_f1", test_probabilities, selected_threshold),
    (best_model_name + "_threshold_v4_20percent", test_probabilities, v4_threshold),
]

test_rows = []
for label, probabilities, threshold in test_configurations:
    metrics = evaluate_probabilities(y_test, probabilities, threshold=threshold)
    test_rows.append({"model_configuration": label, **metrics})

test_table = pd.DataFrame(test_rows)
display(test_table.round(4))
test_table.to_csv(REPORT_DIR / "work_06_test_metrics.csv", index=False)

test_predictions = (test_probabilities >= selected_threshold).astype(int)
v4_test_predictions = (test_probabilities >= v4_threshold).astype(int)

matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print("Порог F1:    TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

v4_matrix = confusion_matrix(y_test, v4_test_predictions, labels=[0, 1])
v4_tn, v4_fp, v4_fn, v4_tp = v4_matrix.ravel()
print("Порог V4:    TN:", v4_tn, "FP:", v4_fp, "FN:", v4_fn, "TP:", v4_tp)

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

k = int(round(len(test_probabilities) * WARNING_LIMIT_PERCENT / 100))
order = np.argsort(-test_probabilities, kind="stable")
top_k_mask = np.zeros(len(test_probabilities), dtype=bool)
top_k_mask[order[:k]] = True
print(
    "Тест, ровно 20 % самых рискованных рейсов:",
    {
        "n": int(k),
        "share_percent": round(float(top_k_mask.mean() * 100), 2),
        "precision": round(float(y_test.to_numpy()[top_k_mask].mean()), 4),
        "recall": round(float(y_test.to_numpy()[top_k_mask].sum() / y_test.sum()), 4),
    },
)
""")

md("""
### Шаг 11. ROC-, precision–recall-кривые и калибровка
""")

code(r"""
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

display(pd.DataFrame({
    "mean_predicted_probability": mean_predicted_probability.round(4),
    "observed_fraction": observed_fraction.round(4),
}))
""")

md("""
**Чтение графиков.** ROC-кривая выше диагонали, но далека от идеала.
Precision–recall-кривая лежит выше уровня доли положительного класса (0,239),
то есть модель ранжирует лучше случайного. Точки калибровки ниже диагонали
в верхней части означают переоценку вероятности: при среднем прогнозе около
0,5 наблюдаемая доля задержек ниже. Корректировать модель по этому графику
в той же проверке нельзя.
""")

md("""
### Шаг 12. Анализ ошибок по группам

Группы менее 500 рейсов пропускаются. Для каждой группы дополнительно
показан вариант 4: доля предупреждений, precision и recall при его пороге.
""")

code(r"""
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
display(group_error_table.round(4))

prediction_report.to_csv(REPORT_DIR / "work_06_test_predictions.csv", index=False)
group_error_table.to_csv(REPORT_DIR / "work_06_test_group_metrics.csv", index=False)
""")

md("""
**Что проверять.** Различия precision между группами нужно сопоставлять
с `positive_percent` группы: в группе с высокой долей задержек precision выше
даже у неизменной модели. Разброс доли предупреждений при пороге варианта 4
(от единиц процентов у одних перевозчиков до 40–60 % у других) показывает,
что единый порог не даёт одинаковой нагрузки на разные группы.
""")

md("""
### Шаг 13. Категории, отсутствовавшие в обучении
""")

code(r"""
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
display(unseen_table.round(2))
unseen_table.to_csv(REPORT_DIR / "work_06_unseen_categories.csv", index=False)
""")

md("""
**Главное ограничение.** Месяцы 9–10 отсутствуют в обучении (100 % строк
валидации), месяцы 11–12 — в тесте (100 % строк теста). При `Month`
категориальным признаком все его индикаторы для этих месяцев равны нулю:
модель фактически не знает, какой это месяц, и опирается на остальные признаки.
Это ограничение данных за один год, а не ошибка кода.
""")

md("""
### Шаг 14. Сохранение модели и паспорта эксперимента
""")

code(r"""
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
""")

md("""
### Дополнительно: доля предупреждений по месяцам теста при пороге варианта 4
""")

code(r"""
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
display(v4_by_month.round(2))
v4_by_month.to_csv(REPORT_DIR / "work_06_variant4_by_month.csv")
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)

client = NotebookClient(
    nb,
    timeout=1200,
    kernel_name="mtp3",
    resources={"metadata": {"path": str(NB_PATH.parent)}},
)
client.execute()

nbf.write(nb, NB_PATH)
print("Ноутбук выполнен:", NB_PATH)
