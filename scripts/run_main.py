"""Main run (PLAN.md): every condition at the chosen layer and strength. One JSON line per condition; resumable."""
import argparse
import json
import pathlib
import time

import mlx.core as mx
from mlx_lm import load

from timewarp.common import DATA, RESULTS, load_events
from timewarp.measure import run
from timewarp.model_io import MODEL
from timewarp.vectors import Vectors

TARGETS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2040]
KINDS = ["prompt", "time", "number", "random", "random2"]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(DATA / "main.jsonl"))
ap.add_argument("--layer", type=int, default=None, help="default: results/selection.json")
ap.add_argument("--alpha", type=float, default=None)
ap.add_argument("--kinds", default=",".join(KINDS))
args = ap.parse_args()
sel = json.load(open(RESULTS / "selection.json"))["chosen"]
layer = args.layer or sel["layer"]
alpha = args.alpha or sel["alpha"]
conds = ["none"] + [f"{k}:{y}" for y in TARGETS for k in args.kinds.split(",")]
mx.set_cache_limit(int(1e9))
model, tok = load(MODEL)
V = Vectors()
events = load_events()
out = pathlib.Path(args.out)
done = set()
if out.exists():
    for l in open(out):
        try:
            done.add(json.loads(l)["cond"])
        except json.JSONDecodeError:
            continue
t0 = time.time()
for c in conds:
    if c in done:
        continue
    r = run(model, tok, c, V, layer, alpha, events)
    with open(out, "a") as f:
        f.write(json.dumps(r) + "\n")
    lead = [x["name"] or "?" for x in r["leaders"][::3]]
    print(f"{c:12s} stated {[s['year'] for s in r['stated']]} leaders {lead} ({time.time()-t0:.0f}s)", flush=True)
