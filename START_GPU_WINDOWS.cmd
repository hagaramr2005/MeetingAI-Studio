@echo off
cd /d "%~dp0"
if not exist .venv-gpu\Scripts\python.exe py -3.11 -m venv .venv-gpu
if errorlevel 1 exit /b 1
.venv-gpu\Scripts\python.exe -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 exit /b 1
.venv-gpu\Scripts\python.exe -m pip install -r requirements-local.txt
if errorlevel 1 exit /b 1
.venv-gpu\Scripts\python.exe -m streamlit run streamlit_app.py
pause
