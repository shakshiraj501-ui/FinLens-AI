@echo off
start "FinLens Backend" powershell.exe -NoExit -ExecutionPolicy Bypass -Command "Set-Location -LiteralPath 'C:\Users\Sakshi Singh\OneDrive\Desktop\FinLens-AI-New\backend'; .\venv\Scripts\Activate.ps1; python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

start "FinLens Frontend" powershell.exe -NoExit -ExecutionPolicy Bypass -Command "Set-Location -LiteralPath 'C:\Users\Sakshi Singh\OneDrive\Desktop\FinLens-AI-New\frontend'; npm run dev -- --host 127.0.0.1"

timeout /t 10 /nobreak >nul
start "" http://localhost:5173
