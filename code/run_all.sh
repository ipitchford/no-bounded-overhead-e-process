#!/bin/sh
# Reruns every check and the illustration, writing the outputs to outputs/.
# Usage (from this folder):   sh run_all.sh
# Needs only Python 3 (standard library).  Takes about four minutes.
set -e
cd "$(dirname "$0")"
mkdir -p outputs
PY="uv run python3 -I -B -O"
command -v uv >/dev/null 2>&1 || PY="python3 -I -B -O"
export OMP_NUM_THREADS=1
$PY check_lemmas.py   > outputs/check_lemmas.txt
$PY check_novelty.py  > outputs/check_novelty.txt
$PY illustrate.py     > outputs/illustrate.txt
# The checks must also fail loudly under -O (they use explicit raises, not assert):
$PY selftest_fail.py > outputs/selftest_fail.txt
echo "run_all: every script finished; see outputs/"
