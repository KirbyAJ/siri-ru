@echo off
rem How fast the engine is on this machine
cd /d "%~dp0.."
.venv\Scripts\python -m siri_ru.bench russian.txt
