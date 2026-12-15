#!/usr/bin/env bash
# Reproduce everything (M2 Max, 32 GB). Models download on first use: Qwen2.5-1.5B-Instruct (about 3 GB) and the
# 4-bit Qwen2.5-7B-Instruct (about 4.3 GB). Times are for this machine.
set -euo pipefail
YEARS=1940,1950,1960,1965,1970,1980,1985,1990,2000,2010,2023,2040

# --- Qwen2.5-1.5B-Instruct (the planned run)
python scripts/pilot.py                          # no steering: event knowledge, default year, told-the-date answers
python scripts/states.py --years $YEARS          # year directions (~2 min)
python scripts/select_layer.py                   # layer and strength: 1965 and 1985 only, stated year only (~1 min)
python scripts/run_main.py                       # main run (~11 min)
python scripts/run_main.py --layer 14 --alpha 8 --out data/sensitivity.jsonl   # sensitivity run (PLAN.md, amendment 1)
python scripts/fluency.py
python scripts/fluency.py --gens data/sensitivity.jsonl --out results/fluency_sensitivity.json
python scripts/analyze.py
python scripts/analyze.py --gens data/sensitivity.jsonl --out results/analysis_sensitivity.json --fluency results/fluency_sensitivity.json
python scripts/geometry.py

# --- Qwen2.5-7B-Instruct, 4-bit (the replication, PLAN.md amendment 2)
export TIMEWARP_MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit TIMEWARP_TAG=qwen2.5-7b
python scripts/pilot.py
python scripts/states.py --years $YEARS
python scripts/select_layer.py
python scripts/run_main.py                       # ~33 min
python scripts/fluency.py
python scripts/analyze.py
python scripts/geometry.py
unset TIMEWARP_MODEL TIMEWARP_TAG

# --- shipped copies, figures, viewer
gzip -9 -c data/main.jsonl > results/generations.jsonl.gz
gzip -9 -c data/sensitivity.jsonl > results/generations_sensitivity.jsonl.gz
gzip -9 -c data/qwen2.5-7b/main.jsonl > results/qwen2.5-7b/generations.jsonl.gz
python scripts/figures.py
python scripts/viewer.py
