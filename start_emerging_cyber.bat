@echo off
title Emerging Cyber Launcher

echo Starting Emerging Cyber...

start "Emerging Cyber Backend" powershell -NoExit -ExecutionPolicy Bypass -Command "Set-Location -LiteralPath '%~dp0'; & '%~dp0.venv\Scripts\Activate.ps1'; uvicorn src.api.main:app --host 127.0.0.1 --port 8000"

start "Emerging Cyber Frontend" powershell -NoExit -Command "Set-Location -LiteralPath '%~dp0frontend'; npm run dev -- --host 127.0.0.1"

echo Waiting for application startup...
timeout /t 8 /nobreak >nul

start "" "http://localhost:5173"

echo Emerging Cyber startup commands launched.
