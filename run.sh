#!/bin/bash
# run.sh — Launch the Face Recognition app (assumes setup is already done)
# Run: bash run.sh

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [ ! -d "venv" ]; then
    echo "ERROR: Virtual environment not found. Run 'bash setup_and_run.sh' first."
    exit 1
fi

if [ ! -f "nameslist.txt" ]; then
    touch nameslist.txt
fi

venv/bin/python3 app-gui.py
