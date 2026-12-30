@echo off
rem Starts the OpenAI-compatible speech server on all network interfaces, port 9001,
rem with Siri's Russian voice (Yelena).
rem The exe and the `assets` folder must sit next to this file.  Just double-click it.
rem Windows may ask once whether siri-ru.exe may use the network (firewall).
rem
rem Synthesis uses one thread per CPU core: the sentences of a text are made at the same
rem time, and so are requests that arrive together.  Set THREADS lower to share the machine.
rem Add --split to also spread one long sentence over the threads: faster, but the joins
rem of such a sentence are cross-faded and its audio is not reproducible sample for sample.
rem
rem Test it from this or any other machine (cmd or PowerShell):
rem   curl http://localhost:9001/v1/models
rem   curl http://localhost:9001/v1/audio/speech -H "Content-Type: application/json" -d "{\"model\":\"tts-1\",\"input\":\"Hello\",\"voice\":\"alloy\",\"response_format\":\"aac\"}" --output reply.aac
rem
rem response_format can be mp3 (default), aac, wav or pcm.  "model" and "voice" are ignored.
rem Stop the server with Ctrl+C.
cd /d "%~dp0"
chcp 65001 >nul

set "THREADS=%NUMBER_OF_PROCESSORS%"

echo TTS server on http://0.0.0.0:9001 with %THREADS% threads - keep this window open, press Ctrl+C to stop it.
siri-ru.exe --bind 0.0.0.0 --port 9001 --threads %THREADS%
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo FAILED - see the message above.
pause
exit /b 1
