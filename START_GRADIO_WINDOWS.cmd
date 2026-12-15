@echo off
cd /d "%~dp0"
py -3.11 run.py --gradio
if errorlevel 1 pause
