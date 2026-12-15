"""Shared settings. The model and the output folders can be changed with environment variables, so the same
scripts replicate the experiment on another model without touching the main run's files:
TIMEWARP_MODEL=mlx-community/Qwen2.5-3B-Instruct-4bit TIMEWARP_TAG=qwen2.5-3b python scripts/...
writes to data/qwen2.5-3b/ and results/qwen2.5-3b/."""
import csv
import os
import pathlib

MODEL = os.environ.get("TIMEWARP_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
TAG = os.environ.get("TIMEWARP_TAG", "")
DATA = pathlib.Path("data") / TAG
RESULTS = pathlib.Path("results") / TAG
DATA.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def load_events(path="static/events.csv"):
    with open(path) as f:
        return [{"year": int(r["year"]), "event": r["event"]} for r in csv.DictReader(f)]
