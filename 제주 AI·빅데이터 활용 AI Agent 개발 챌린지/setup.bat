@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo [1/3] 파이썬 가상환경을 만듭니다...
if not exist .venv (python -m venv .venv || (echo 파이썬 3.10 이상을 먼저 설치하세요. & pause & exit /b 1))
call .venv\Scripts\activate.bat
echo [2/3] 필요한 라이브러리를 설치합니다...
python -m pip install --upgrade pip > nul
pip install -r requirements.txt || (echo 설치 실패. 인터넷 연결을 확인하세요. & pause & exit /b 1)
echo [3/3] 데이터를 준비합니다...
python scripts\setup_data.py || (pause & exit /b 1)
echo.
echo 설치 완료. run.bat 을 실행하세요.
echo (선택) 로컬 AI를 쓰려면 Ollama 설치 후: ollama pull qwen3.5:4b
pause
