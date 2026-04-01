#!/bin/bash
# =============================================================
# setup_and_run.sh — One-shot setup and launcher for the
# Face Recognition project.
# Run once:  bash setup_and_run.sh
# =============================================================

set -e   # exit immediately if any command fails

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "=== [1/5] Checking for Python 3 ==="
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found. Install it from https://www.python.org/downloads/"
    exit 1
fi
echo "Using: $(python3 --version)"

echo ""
echo "=== [2/5] Checking for Homebrew + HDF5 ==="
if ! command -v brew &>/dev/null; then
    echo "ERROR: Homebrew not found. Install it from https://brew.sh/"
    exit 1
fi

if ! brew list hdf5 &>/dev/null; then
    echo "Installing HDF5 via Homebrew (needed by h5py)..."
    brew install hdf5
else
    echo "HDF5 already installed."
fi

echo ""
echo "=== [3/5] Creating virtual environment ==="
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment created at ./venv"
else
    echo "Virtual environment already exists — skipping."
fi

echo ""
echo "=== [4/5] Installing Python dependencies ==="
venv/bin/pip install --upgrade pip --quiet

# h5py 2.10.0 (in requirements.txt) is too old for modern HDF5.
# We install a compatible modern version instead.
venv/bin/pip install \
    "numpy<2" \
    opencv-python==4.8.1.78 \
    opencv-contrib-python==4.8.1.78 \
    "Pillow==9.0.1" \
    imutils==0.5.3 \
    h5py \
    mtcnn \
    "tensorflow==2.13.0" \
    keras_preprocessing

echo "All dependencies installed."

echo ""
echo "=== [5/5] Launching the app ==="
# nameslist.txt must exist or the app crashes on first read
if [ ! -f "nameslist.txt" ]; then
    touch nameslist.txt
    echo "(Created empty nameslist.txt)"
fi

venv/bin/python3 app-gui.py
