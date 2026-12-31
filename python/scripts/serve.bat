@echo off
rem The speech server on 0.0.0.0:9000 (every machine on the network): `serve.bat [host] [port] [workers]`
cd /d "%~dp0.."
if "%~1"=="" (set HOST=0.0.0.0) else (set HOST=%~1)
if "%~2"=="" (set PORT=9000) else (set PORT=%~2)
if "%~3"=="" (set WORKERS=1) else (set WORKERS=%~3)
.venv\Scripts\python -m siri_ru --bind %HOST% --port %PORT% --workers %WORKERS%
