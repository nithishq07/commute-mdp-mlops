#!/bin/bash
set -e
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

VENV_PYTHON="$DIR/.venv/bin/python"
if [ -x "$VENV_PYTHON" ]; then
    exec "$VENV_PYTHON" "$DIR/train_dynamic_gesture.py" "$@"
else
    exec "$DIR/run.sh" "$DIR/train_dynamic_gesture.py" "$@"
fi
