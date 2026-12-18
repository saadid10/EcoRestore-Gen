@echo off
title EcoRestore Studio - Live GPU Cloud Removal
echo ==================================================================
echo   EcoRestore Studio (GPU Live : Telea vs UNet vs cGAN vs DDPM+RePaint)
echo   Ouverture automatique sur http://127.0.0.1:7860 dans 4 secondes...
echo ==================================================================
cd /d "%~dp0"
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:7860"
"..\.venv\Scripts\python.exe" app\ecorestore_studio.py
pause
