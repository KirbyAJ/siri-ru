rem Produces russian.wav from russian.txt (the opening of Pushkin's Ruslan and Lyudmila,
rem "U lukomorya dub zelyonyj") with Siri's Russian voice.
rem The exe and the `assets` folder must sit next to this file.  Just double-click it.
cd /d "%~dp0"
chcp 65001 >nul

siri-ru.exe --seed 7 -i russian.txt -o russian.wav
if errorlevel 1 goto failed

echo.
echo Done: russian.wav (24 kHz, 16-bit mono)
pause
exit /b 0

:failed
echo.
echo FAILED - see the message above.
pause
exit /b 1

