#!/usr/bin/env bash
# Runs after the 1.5B main run (used once on 15 December 2026; kept for the record).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while pgrep -f "scripts/run_main.py" >/dev/null; do sleep 10; done
nice -n 10 $PY scripts/fluency.py > data/fluency.log 2>&1
nice -n 10 $PY scripts/run_main.py --layer 14 --alpha 8 --out data/sensitivity.jsonl > data/sensitivity.log 2>&1
nice -n 10 $PY scripts/fluency.py --gens data/sensitivity.jsonl --out results/fluency_sensitivity.json > data/fluency_sensitivity.log 2>&1
for i in $(seq 1 120); do grep -q "downloaded to" data/download_7b.log && break; sleep 15; done
export TIMEWARP_MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit TIMEWARP_TAG=qwen2.5-7b
nice -n 10 $PY scripts/pilot.py > data/qwen2.5-7b-pilot.log 2>&1
nice -n 10 $PY scripts/states.py --years 1940,1950,1960,1965,1970,1980,1985,1990,2000,2010,2023,2040 > data/qwen2.5-7b-states.log 2>&1
nice -n 10 $PY scripts/select_layer.py > data/qwen2.5-7b-select.log 2>&1
nice -n 10 $PY scripts/run_main.py > data/qwen2.5-7b-main.log 2>&1
nice -n 10 $PY scripts/fluency.py > data/qwen2.5-7b-fluency.log 2>&1
echo CHAIN DONE
