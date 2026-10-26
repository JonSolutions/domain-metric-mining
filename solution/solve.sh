#!/usr/bin/env bash
set -euo pipefail
mkdir -p /app/output
cp /solution/engine.py /app/output/engine.py
python3 /app/output/engine.py --build
