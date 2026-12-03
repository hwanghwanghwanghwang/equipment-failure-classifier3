"""Streamlit interface for the equipment failure classification demo."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from model import (
    DataValidationError,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    evaluation_counts,
    predict_frame,
    read_csv_bytes,
    train_and_evaluate,
)

DATA_PATH = Path(__file__).resolve().parent / "설비_학습용.csv"

st.set_page_config(page_title="설비 고장 분류 앱", page_icon="⚙️", layout="wide")
st.title("설비 고장 분류 앱")
st.caption("학습용 사례를 바탕으로 고장 여부를 분류하는 시연용 도구입니다. 실제 설비의 안전 판단이나 자동 조치에 사용하지 마세요.")


def reset_results() -> None:
    st.session_state["training_result"] = None
    st.session_state["batch_result"] = None
    st.session_state["manual_result"] = None
    st.session_state["batch_fingerprint"] = None


try:
    training_bytes = DATA_PATH.read_bytes()
    training_fingerprint = hashlib.sha256(training_bytes).hexdigest()
    training_frame = read_csv_bytes(training_bytes)
except (OSError, DataValidationError) as exc:
    st.error(f"학습 파일을 불러오지 못했습니다: {exc}")
    st.stop()

if st.session_state.get("training_fingerprint") != training_fingerprint:
    reset_results()
    st.session_state["training_fingerprint"] = training_fingerprint

try:
    missing_features = [column for column in FEATURE_COLUMNS if column not in training_frame.columns]
    if missing_features:
        raise DataValidationError(f"학습 파일의 필수 열이 없습니다: {', '.join(missing_features)}")
    if TARGET_COLUMN not in training_frame.columns:
        raise DataValidationError(f"학습 파일에 필수 열이 없습니다: {TARGET_COLUMN}")
    target_values = training_frame[TARGET_COLUMN]
    if target_values.isna().any() or not target_values.astype("string").str.strip().isin({"0", "1"}).all():
        raise DataValidationError("학습 파일의 고장여부는 비어 있지 않은 0 또는 1이어야 합니다.")
    label_counts = target_values.astype(int).value_counts().reindex([0, 1], fill_value=0)
    st.subheader("학습 데이터")
    st.dataframe(training_frame, use_container_width=True, hide_index=True)
    count_columns = st.columns(2)
    count_columns[0].metric("정상 (0)", f"{label_counts.loc[0]:,}건")
    count_columns[1].metric("고장 (1)", f"{label_counts.loc[1]:,}건")
except (KeyError, DataValidationError, TypeError, ValueError) as exc:
    st.error(f"학습 데이터 형식을 확인해 주세요: {exc}")
    st.stop()

if st.button("모델 학습하기", type="primary"):
    reset_results()
    try:
        st.session_state["training_result"] = train_and_evaluate(training_frame)
    except DataValidationError as exc:
        st.error(f"모델을 학습할 수 없습니다: {exc}")

model_result = st.session_state.get("training_result")
if model_result is None:
    st.info("예측 전에 ‘모델 학습하기’를 눌러 주세요. 학습 데이터가 바뀌면 모델과 예측 결과가 초기화됩니다.")
else:
    st.subheader("별도 평가 자료 결과")
    metric_columns = st.columns(4)
    for column, (name, value) in zip(metric_columns, model_result.metrics.items()):
        column.metric(name, f"{value:.3f}")

    confusion_frame = pd.DataFrame(
        model_result.confusion,
        index=["실제 정상", "실제 고장"],
        columns=["정상 예측", "고장 예측"],
    )
    st.markdown("**혼동표**")
    st.dataframe(confusion_frame, use_container_width=True)
    counts = evaluation_counts(model_result.confusion)
    st.write(
        f"평가 {model_result.test_size:,}건 중 놓친 고장 **{counts['missed_failures']}건**, "
        f"정상인데 고장으로 알린 오경보 **{counts['false_alarms']}건**입니다."
    )
    baseline_counts = evaluation_counts(model_result.baseline_confusion)
    st.markdown("**기준 비교: 전부 정상으로 예측**")
    st.write(
        f"정확도 {model_result.baseline_metrics['정확도']:.3f}, 고장 재현율 "
        f"{model_result.baseline_metrics['고장 재현율']:.3f}, 놓친 고장 "
        f"{baseline_counts['missed_failures']}건, 오경보 {baseline_counts['false_alarms']}건."
    )
    st.caption(
        f"학습 {model_result.train_size:,}건 / 평가 {model_result.test_size:,}건. "
        "고장 클래스 모델 점수는 결정나무의 predict_proba 출력이며, 검증된 실제 고장 확률이 아닙니다."
    )

    tab_manual, tab_csv = st.tabs(["조건 직접 입력", "새 CSV 일괄 예측"])
    with tab_manual:
        st.subheader("조건 직접 입력")
        with st.form("manual_prediction_form"):
            product_type = st.selectbox("제품유형", ["L", "M", "H"])
            values = {}
            left, right = st.columns(2)
            for index, feature in enumerate(NUMERIC_COLUMNS):
                target_column = left if index % 2 == 0 else right
                minimum, maximum = model_result.numeric_ranges[feature]
                values[feature] = target_column.number_input(
                    feature,
                    value=float((minimum + maximum) / 2),
                    format="%.4f",
                    help=f"학습 데이터 범위: {minimum:g} ~ {maximum:g}. 범위를 벗어나도 입력할 수 있으며 별도 표시됩니다.",
                )
            manual_submitted = st.form_submit_button("입력 조건 예측")
        if manual_submitted:
            manual_frame = pd.DataFrame([{"제품유형": product_type, **values}])
            st.session_state["manual_result"] = predict_frame(model_result, manual_frame)
        manual_result = st.session_state.get("manual_result")
        if manual_result is not None:
            st.dataframe(manual_result, use_container_width=True, hide_index=True)
            if manual_result.loc[0, "학습 범위 벗어남"] != "없음":
                st.warning(f"학습 범위 밖 입력: {manual_result.loc[0, '학습 범위 벗어남']}")
            st.bar_chart(
                pd.DataFrame(
                    {"고장 클래스 모델 점수": [manual_result.loc[0, "고장 클래스 모델 점수"]]},
                    index=["입력 조건"],
                )
            )

    with tab_csv:
        st.subheader("새 CSV 일괄 예측")
        st.caption("필수 입력 열 6개가 있어야 합니다. 사례ID와 추가 열은 모델 입력으로 사용하지 않습니다.")
        uploaded_file = st.file_uploader("예측할 CSV 파일", type=["csv"], key="prediction_csv")
        if uploaded_file is None:
            if st.session_state.get("batch_fingerprint") is not None:
                st.session_state["batch_result"] = None
                st.session_state["batch_fingerprint"] = None
            current_fingerprint = None
        else:
            uploaded_bytes = uploaded_file.getvalue()
            current_fingerprint = hashlib.sha256(uploaded_bytes).hexdigest()
            if st.session_state.get("batch_fingerprint") != current_fingerprint:
                st.session_state["batch_result"] = None
                st.session_state["batch_fingerprint"] = current_fingerprint

        if uploaded_file is not None and st.button("새 CSV 예측하기", key="batch_predict"):
            try:
                prediction_input = read_csv_bytes(uploaded_bytes)
                st.session_state["batch_result"] = predict_frame(model_result, prediction_input)
            except DataValidationError as exc:
                st.session_state["batch_result"] = None
                st.error(f"예측 파일을 확인해 주세요: {exc}")

        batch_result = st.session_state.get("batch_result")
        if batch_result is not None and current_fingerprint == st.session_state.get("batch_fingerprint"):
            st.dataframe(batch_result, use_container_width=True, hide_index=True)
            out_of_range_count = int((batch_result["학습 범위 벗어남"] != "없음").sum())
            st.caption(f"학습 범위를 벗어난 입력: {out_of_range_count:,}건")
            st.markdown("**분류 결과 건수**")
            st.bar_chart(batch_result["분류 결과"].value_counts().rename("건수"))
            score_bins = pd.cut(
                batch_result["고장 클래스 모델 점수"],
                bins=[-0.001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                include_lowest=True,
            ).value_counts().sort_index()
            st.markdown("**고장 클래스 모델 점수 분포**")
            score_histogram = pd.DataFrame(
                {
                    "모델 점수 구간": score_bins.index.astype(str),
                    "건수": score_bins.to_numpy(),
                }
            )
            st.bar_chart(score_histogram, x="모델 점수 구간", y="건수")
            st.download_button(
                "예측 결과 CSV 다운로드",
                data=batch_result.to_csv(index=False).encode("utf-8-sig"),
                file_name="설비_고장_예측결과.csv",
                mime="text/csv",
                key="download_predictions",
            )
