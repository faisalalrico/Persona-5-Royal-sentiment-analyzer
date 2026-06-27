@echo off
cd /d %~dp0

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment belum ada.
    echo Jalankan setup_venv.bat terlebih dahulu.
    echo.
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"
python -m src.train_model
pause
