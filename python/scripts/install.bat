@echo off
rem siri-ru (Python engine): a venv with the engine and its dependencies, then a short
rem synthesis as a self-test.  Run in the directory this script is in.
cd /d "%~dp0.."
py -3 -m venv .venv || python -m venv .venv
.venv\Scripts\pip install --quiet --disable-pip-version-check -r requirements.txt
echo siri-ru is installed in %cd%\.venv; a self-test:
.venv\Scripts\python -m siri_ru -o selftest.wav "Привет, мир!" && del selftest.wav
echo serve.bat starts the speech server on port 9000; generate.bat speaks a text; see README.md
