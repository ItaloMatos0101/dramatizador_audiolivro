@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if not errorlevel 1 (
    start "" pythonw youtube_mp3_gui.py
) else (
    start "" python youtube_mp3_gui.py
)
