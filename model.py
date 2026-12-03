"""Model training, data validation, evaluation, and prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = [
    "제품유형",
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS[1:]
TARGET_COLUMN = "고장여부"
ID_COLUMN = "사례ID"
PRODUCT_TYPES = {"L", "M", "H"}


class DataValidationError(ValueError):
    """Raised when an input CSV or feature table is not usable."""


@dataclass
class TrainingResult:
    pipeline: Pipeline
    metrics: dict[str, float]
    confusion: np.ndarray
    baseline_metrics: dict[str, float]
    baseline_confusion: np.ndarray
    numeric_ranges: dict[str, tuple[float, float]]
    train_size: int
    test_size: int


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read UTF-8 (including Excel UTF-8) or Korean Windows CSV bytes."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(BytesIO(content), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError("CSV 파일에 헤더와 데이터가 없습니다.") from exc
        except pd.errors.ParserError as exc:
            raise DataValidationError(f"CSV 형식을 읽을 수 없습니다: {exc}") from exc
    raise DataValidationError("CSV 문자 인코딩을 읽을 수 없습니다. UTF-8 형식으로 저장해 주세요.")


def read_csv_path(path: Path) -> pd.DataFrame:
    try:
        return read_csv_bytes(path.read_bytes())
    except OSError as exc:
        raise DataValidationError(f"파일을 읽을 수 없습니다: {path.name} ({exc})") from exc


def validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return just the six model inputs in a validated, numeric form."""
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"필수 열이 없습니다: {', '.join(missing)}")

    features = frame.loc[:, FEATURE_COLUMNS].copy()
    product = features["제품유형"].astype("string").str.strip()
    missing_product = product.isna() | product.eq("")
    if missing_product.any():
        rows = (np.flatnonzero(missing_product.to_numpy()) + 2).tolist()
        raise DataValidationError(f"제품유형 값이 비어 있습니다. CSV 행: {rows[:10]}")
    invalid_product = ~product.isin(PRODUCT_TYPES)
    if invalid_product.any():
        values = sorted(product[invalid_product].dropna().unique().tolist())
        raise DataValidationError(
            f"제품유형은 L, M, H 중 하나여야 합니다. 잘못된 값: {values}"
        )
    features["제품유형"] = product

    for column in NUMERIC_COLUMNS:
        original = features[column]
        missing_value = original.isna() | original.astype("string").str.strip().eq("")
        if missing_value.any():
            rows = (np.flatnonzero(missing_value.to_numpy()) + 2).tolist()
            raise DataValidationError(f"{column} 값이 비어 있습니다. CSV 행: {rows[:10]}")
        converted = pd.to_numeric(original, errors="coerce")
        numeric_values = converted.to_numpy(dtype=float, na_value=np.nan)
        invalid = converted.isna().to_numpy() | ~np.isfinite(numeric_values)
        if invalid.any():
            rows = (np.flatnonzero(invalid) + 2).tolist()
            raise DataValidationError(
                f"{column}에는 유한한 숫자만 입력할 수 있습니다. 잘못된 CSV 행: {rows[:10]}"
            )
        features[column] = converted.astype(float)

    return features


def validate_training_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [column for column in [*FEATURE_COLUMNS, TARGET_COLUMN] if column not in frame.columns]
    if missing:
        raise DataValidationError(f"학습 파일의 필수 열이 없습니다: {', '.join(missing)}")

    features = validate_feature_frame(frame)
    target = frame[TARGET_COLUMN]
    missing_target = target.isna() | target.astype("string").str.strip().eq("")
    if missing_target.any():
        rows = (np.flatnonzero(missing_target.to_numpy()) + 2).tolist()
        raise DataValidationError(f"고장여부 값이 비어 있습니다. CSV 행: {rows[:10]}")
    target_text = target.astype("string").str.strip()
    invalid_target = ~target_text.isin({"0", "1"})
    if invalid_target.any():
        values = sorted(target_text[invalid_target].dropna().unique().tolist())
        raise DataValidationError(f"고장여부는 0 또는 1이어야 합니다. 잘못된 값: {values}")

    labels = target_text.astype(int).rename(TARGET_COLUMN)
    counts = labels.value_counts()
    if counts.get(0, 0) < 2 or counts.get(1, 0) < 2:
        raise DataValidationError("정상과 고장 사례가 각각 2건 이상 있어야 학습·평가할 수 있습니다.")
    return features, labels


def train_and_evaluate(frame: pd.DataFrame) -> TrainingResult:
    features, labels = validate_training_frame(frame)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=0.2,
            stratify=labels,
            random_state=42,
        )
    except ValueError as exc:
        raise DataValidationError(f"학습·평가 자료를 나눌 수 없습니다: {exc}") from exc

    preprocessing = ColumnTransformer(
        transformers=[
            ("product_type", OneHotEncoder(handle_unknown="ignore"), ["제품유형"]),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    # Fitting the complete pipeline here keeps all preprocessing within training data.
    pipeline.fit(x_train, y_train)
    failure_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
    failure_scores = pipeline.predict_proba(x_test)[:, failure_index]
    predictions = (failure_scores >= 0.5).astype(int)
    baseline_predictions = np.zeros(len(y_test), dtype=int)

    metric_functions = {
        "정확도": accuracy_score,
        "고장 재현율": recall_score,
        "정밀도": precision_score,
        "F1": f1_score,
    }
    metrics = {
        name: float(function(y_test, predictions, **({"zero_division": 0} if name != "정확도" else {})))
        for name, function in metric_functions.items()
    }
    baseline_metrics = {
        name: float(
            function(
                y_test,
                baseline_predictions,
                **({"zero_division": 0} if name != "정확도" else {}),
            )
        )
        for name, function in metric_functions.items()
    }
    numeric_ranges = {
        column: (float(features[column].min()), float(features[column].max()))
        for column in NUMERIC_COLUMNS
    }
    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        confusion=confusion_matrix(y_test, predictions, labels=[0, 1]),
        baseline_metrics=baseline_metrics,
        baseline_confusion=confusion_matrix(y_test, baseline_predictions, labels=[0, 1]),
        numeric_ranges=numeric_ranges,
        train_size=len(x_train),
        test_size=len(x_test),
    )


def predict_frame(result: TrainingResult, frame: pd.DataFrame) -> pd.DataFrame:
    """Classify input rows and mark numeric values outside the training-data range."""
    features = validate_feature_frame(frame)
    failure_index = int(np.flatnonzero(result.pipeline.classes_ == 1)[0])
    scores = result.pipeline.predict_proba(features)[:, failure_index]
    classes = np.where(scores >= 0.5, "고장으로 예측", "정상으로 예측")

    out_of_range: list[str] = []
    for _, row in features.iterrows():
        outside = [
            column
            for column, (minimum, maximum) in result.numeric_ranges.items()
            if row[column] < minimum or row[column] > maximum
        ]
        out_of_range.append(", ".join(outside) if outside else "없음")

    output = frame.loc[:, [ID_COLUMN]].copy() if ID_COLUMN in frame.columns else pd.DataFrame(index=frame.index)
    for column in FEATURE_COLUMNS:
        output[column] = features[column]
    output["분류 결과"] = classes
    output["고장 클래스 모델 점수"] = scores
    output["학습 범위 벗어남"] = out_of_range
    return output.reset_index(drop=True)


def evaluation_counts(confusion: np.ndarray) -> dict[str, int]:
    """Return missed-failure and false-alarm counts from [normal, failure] confusion data."""
    return {
        "missed_failures": int(confusion[1, 0]),
        "false_alarms": int(confusion[0, 1]),
    }
