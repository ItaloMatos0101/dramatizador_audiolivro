@echo off
title Instalador - Conversor YouTube para MP3
echo ==========================================
echo   Instalando dependencias do conversor
echo ==========================================
where python >nul 2>nul
if errorlevel 1 (
    echo Python nao foi encontrado.
    echo Instale o Python 3 em https://www.python.org/downloads/
    echo Durante a instalacao, marque "Add Python to PATH".
    pause
    exit /b 1
)
python -m pip install --upgrade pip
python -m pip install --upgrade "yt-dlp[default]"
if errorlevel 1 (
    echo Falha ao instalar yt-dlp.
    pause
    exit /b 1
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo.
    echo AVISO: FFmpeg nao foi encontrado no PATH.
    echo Instale pelo site https://ffmpeg.org/download.html
    echo ou, no Windows com winget, execute: winget install Gyan.FFmpeg
) else (
    echo FFmpeg encontrado.
)
echo.
echo Instalacao das dependencias concluida.
pause
