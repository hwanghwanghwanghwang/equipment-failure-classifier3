# 설비 고장 분류 앱

Python 3.13과 Streamlit으로 실행하는 초보자용 데모입니다. 원본 CSV는 읽기만 하며 변경하지 않습니다.

## 설치 및 실행 (Windows 11)

1. [Python 3.13](https://www.python.org/downloads/)을 설치하고 설치 화면에서 **Add python.exe to PATH**를 선택합니다.
2. VS Code에서 이 폴더를 열고 **터미널 > 새 터미널**을 선택합니다.
3. 가상 환경을 만들고 활성화합니다.

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   PowerShell이 스크립트 실행을 막으면 현재 터미널에서 다음을 실행한 뒤 활성화 명령을 다시 실행하세요.

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```

4. 필요한 패키지를 설치합니다.

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. 앱을 실행합니다.

   ```powershell
   python -m streamlit run app.py
   ```

브라우저가 자동으로 열리지 않으면 터미널에 표시되는 로컬 주소를 엽니다. 종료하려면 터미널에서 `Ctrl+C`를 누릅니다.

## 사용 순서

1. 앱이 표시하는 학습 데이터와 정상·고장 건수를 확인합니다.
2. **모델 학습하기**를 누르고 평가 지표, 혼동표, 놓친 고장·오경보를 확인합니다.
3. 직접 조건을 입력하거나 **새 CSV 일괄 예측** 탭에서 CSV를 올립니다.
4. 일괄 예측 결과 표와 그래프를 확인하고 필요하면 CSV를 다운로드합니다.

예측 CSV에는 `제품유형`, `대기온도_K`, `공정온도_K`, `회전속도_rpm`, `토크_Nm`, `공구사용시간_min` 열이 필요합니다. `사례ID`는 함께 표시되지만 모델 입력에는 포함되지 않습니다. 예측 전 학습이 필요하며, 입력 CSV에 정답 열이 있어도 정확도 산출에 사용하지 않습니다.

## 검사

```powershell
python -m unittest -v
```

점수는 결정나무의 모델 점수이지 검증된 실제 고장 확률이 아닙니다. 고장까지 남은 시간 예측이나 실제 설비 자동 조치는 지원하지 않습니다.
