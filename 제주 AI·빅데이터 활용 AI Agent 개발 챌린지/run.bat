@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
echo 물어봅서(제주 데이터 AI)를 시작합니다. 브라우저가 자동으로 열립니다. (종료: 이 창 닫기)
streamlit run app.py --server.headless false --browser.gatherUsageStats false
