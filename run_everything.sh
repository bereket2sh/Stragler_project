#!/bin/bash
# Runs the whole project from inside the artifact folder (setup.sh copies this file there).
#   Part 1  reproduction of the authors' three sample traces   (~15 seconds)
#   Part 2  synthetic straggler benchmark + evaluation          (~20 min on 2 cores, ~2 min on 32)
#   Part 3  figures and summary tables
# Usage (inside straggleranalysis/, venv active):  bash run_everything.sh
set -e
export PYTHONPATH="$(pwd):$PYTHONPATH"

echo "=== Part 1: reproduction (only the heatmap PNGs should differ) ==="
./run_all.sh

echo "=== Part 2: synthetic benchmark and evaluation ==="
python synth/run_sweep.py --jobs "$(nproc)"

echo "=== Part 3: figures and tables ==="
python synth/make_figures.py > /dev/null
echo "Figures and tables written to synth_out/figures/"
