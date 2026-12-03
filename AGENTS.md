# 작업 안내

- Python 3.13 및 Windows PowerShell 기준으로 개발·실행합니다.
- `model.py`는 CSV 검증, 전처리, 모델 학습·평가·예측을 담당하고 `app.py`는 Streamlit UI만 담당합니다.
- 입력 특성은 `model.py`의 6개 열만 사용합니다. 사례ID와 고장여부를 입력 특성으로 추가하지 않습니다.
- CSV 원본은 읽기 전용으로 취급합니다. 학습 전용 분할, seed 42, 지정된 결정나무 설정을 유지합니다.
- 외부 AI API, 자동 설비 조치, 잔여 수명 예측을 추가하지 않습니다.
- 변경 후 `python -m unittest -v`로 검사합니다. 사용법은 `README.md`를 따릅니다.
