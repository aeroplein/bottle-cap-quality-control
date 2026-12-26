@echo off
cd /d "%~dp0"
if not exist ".venv_gpu\Scripts\python.exe" (
    echo Project Python environment missing: .venv_gpu\Scripts\python.exe
    pause
    exit /b 1
)
title Cap Quality Control
".venv_gpu\Scripts\python.exe" -X utf8 panel_server.py run operator_panel.py --server.address 127.0.0.1 --server.fileWatcherType none --runner.postScriptGC false --theme.base light --theme.primaryColor "#066b63"
if errorlevel 1 pause
