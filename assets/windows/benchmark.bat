@echo off
rem How fast siri-ru speaks russian.txt on this machine, and whether the audio comes out
rem right: on one core, then on 2, 4, ... up to every core, each run timed and compared
rem with the baseline, Apple's own recording of the same text (55.37 s, 1 percent allowed).
rem The exe, the `assets` folder, russian.txt and benchmark.ps1 must sit next to this
rem file.  Just double-click it.  Other thread counts:  benchmark.bat -Threads "1,4,12"
cd /d "%~dp0"
chcp 65001 >nul

where powershell >nul 2>nul
if errorlevel 1 goto nopowershell

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0benchmark.ps1" %*
if errorlevel 1 goto failed
echo.
pause
exit /b 0

:nopowershell
echo PowerShell is not available on this machine: benchmark.ps1 needs it to time the runs.

:failed
echo.
echo FAILED - see the message above.
pause
exit /b 1
