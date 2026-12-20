#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -n "${COURSE_PYTHON:-}" ]; then
    python_bin=$COURSE_PYTHON
elif [ -x .venv/bin/python ]; then
    python_bin=.venv/bin/python
elif command -v python3.12 >/dev/null 2>&1; then
    python_bin=python3.12
else
    python_bin=python3
fi
exec "$python_bin" -B -X utf8 main.py "$@"
