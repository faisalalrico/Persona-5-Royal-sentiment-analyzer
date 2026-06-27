@echo off
setlocal
cd /d %~dp0

echo ============================================================
echo  SETUP VIRTUAL ENVIRONMENT - UAS NLP PERSONA 5 ROYAL
echo ============================================================
echo.

REM Cek Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan.
    echo Pastikan Python sudah terinstall dan centang "Add Python to PATH".
    echo Download Python dari: https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

echo [1/5] Python terdeteksi:
python --version
echo.

REM Buat virtual environment jika belum ada
if not exist "venv\Scripts\activate.bat" (
    echo [2/5] Membuat virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Gagal membuat virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Virtual environment sudah ada, melewati proses pembuatan.
)

echo.
echo [3/5] Mengaktifkan virtual environment...
call "venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Gagal mengaktifkan virtual environment.
    pause
    exit /b 1
)

echo.
echo [4/5] Upgrade pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARNING] Upgrade pip gagal, tetapi setup akan tetap mencoba lanjut.
)

echo.
echo [5/5] Install library dari requirements.txt...
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Install requirements gagal.
    echo Coba jalankan lagi file ini, atau pastikan koneksi internet stabil.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  SETUP SELESAI
echo ============================================================
echo.
echo Untuk training model:
echo     run_train.bat
echo.
echo Untuk menjalankan aplikasi Streamlit:
echo     run_app.bat
echo.
echo Atau manual:
echo     venv\Scripts\activate
echo     python -m src.train_model
echo     streamlit run app.py
echo.
pause
endlocal
