#!/bin/bash
set -e

# Resolve project root directory reliably regardless of invocation location
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

VENV_DIR="$DIR/.venv"

# 1. Detect or create local virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "[VisionCtrl Setup] Creating local virtual environment (.venv)..."
    python3 -m venv "$VENV_DIR"
    echo "[VisionCtrl Setup] Virtual environment created successfully."
fi

PYTHON_BIN="$VENV_DIR/bin/python"
PIP_BIN="$VENV_DIR/bin/pip"

# Fallback to system python3 if venv bin python is not executable
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
    PIP_BIN="pip3"
fi

# 2. Check and install missing dependencies
if ! "$PYTHON_BIN" -c "import cv2, mediapipe, numpy, torch, pyautogui" >/dev/null 2>&1; then
    echo "[VisionCtrl Setup] Installing / verifying dependencies from requirements.txt..."
    "$PIP_BIN" install -q --upgrade pip
    "$PIP_BIN" install -q -r "$DIR/requirements.txt"
fi

# 3. Verify required MediaPipe Task model files
HAND_MODEL="$DIR/models/hand_landmarker.task"
FACE_MODEL="$DIR/models/face_landmarker.task"

if [ ! -f "$HAND_MODEL" ] || [ ! -f "$FACE_MODEL" ]; then
    echo "[VisionCtrl Setup] Downloading missing MediaPipe Task model files..."
    "$PYTHON_BIN" "$DIR/tools/download_models.py"
fi

# 4. Launch main.py forwarding all CLI arguments
exec "$PYTHON_BIN" "$DIR/main.py" "$@"
