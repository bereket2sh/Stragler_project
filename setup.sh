#!/bin/bash
# Sets up everything needed to run the project, in ./straggleranalysis:
#   1. clones the authors' artifact at the exact commit we used
#   2. copies our synth/ scripts into it
#   3. creates a Python virtual environment with the pinned library versions
# Usage:  bash setup.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ARTIFACT_URL=https://github.com/bytedance-seed/straggleranalysis.git
ARTIFACT_COMMIT=8efcd7f37f158af26ac64d0b6fbf1f22d28a6e83

cd "$HERE"
if [ ! -d straggleranalysis ]; then
    git clone "$ARTIFACT_URL" straggleranalysis
fi
cd straggleranalysis
git checkout -q "$ARTIFACT_COMMIT"
cp -r "$HERE/synth" .
cp "$HERE/run_everything.sh" .
python3 -m venv .venv
. .venv/bin/activate
pip install -q -r "$HERE/requirements.txt"
echo
echo "Setup done. Next:"
echo "  cd straggleranalysis && source .venv/bin/activate && bash run_everything.sh"
