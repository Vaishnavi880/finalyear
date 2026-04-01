@echo off
REM =============================================================
REM setup_and_run.bat — One-shot setup and launcher (Windows)
REM Run once: setup_and_run.bat
REM =============================================================

echo === [1/4] Checking for Python 3 ===
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: python not found. Install from https://www.python.org/downloads/
    pause & exit /b 1
)
python --version

echo.
echo === [2/4] Creating virtual environment ===
IF NOT EXIST "venv\" (
    python -m venv venv
    echo Virtual environment created.
) ELSE (
    echo Virtual environment already exists — skipping.
)

echo.
echo === [3/4] Installing Python dependencies ===
venv\Scripts\pip install --upgrade pip --quiet
venv\Scripts\pip install ^
    "numpy<2" ^
    opencv-python==4.8.1.78 ^
    opencv-contrib-python==4.8.1.78 ^
    "Pillow==9.0.1" ^
    imutils==0.5.3 ^
    h5py ^
    mtcnn ^
    "tensorflow==2.13.0" ^
    keras_preprocessing ^
    resemblyzer ^
    sounddevice ^
    scipy
echo All dependencies installed.

echo.
echo === [4/4] Launching the app ===
IF NOT EXIST "nameslist.txt" type nul > nameslist.txt
IF NOT EXIST "data\voice_classifiers\" mkdir data\voice_classifiers

venv\Scripts\python app-gui.py
pause
