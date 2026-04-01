@echo off
REM run.bat — Launch the Face & Voice Recognition app (Windows)
REM Run: run.bat

IF NOT EXIST "venv\" (
    echo ERROR: Virtual environment not found. Run setup_and_run.bat first.
    pause & exit /b 1
)

IF NOT EXIST "nameslist.txt" type nul > nameslist.txt
IF NOT EXIST "data\voice_classifiers\" mkdir data\voice_classifiers

venv\Scripts\python app-gui.py
pause
