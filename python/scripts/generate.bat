@echo off
rem Speak a text: `generate.bat "text" out.wav`, or `generate.bat -i text.txt out.wav`
cd /d "%~dp0.."
if "%~1"=="-i" (.venv\Scripts\python -m siri_ru -i "%~2" -o "%~3") else (.venv\Scripts\python -m siri_ru -o "%~2" "%~1")
