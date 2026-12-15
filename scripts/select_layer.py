"""Choose the steering layer and strength on two "dev" years that are not in the main run (1965 and 1985), using
only the stated year. Rule (fixed before running): the setting with the smallest mean distance between the target
and the median stated year over the five year questions, among settings where at least 80% of answers contain a
year. The leaders, events, ages and open answers are never looked at here."""
import argparse
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from timewarp.measure import run
from timewarp.common import RESULTS
from timewarp.model_io import MODEL
from timewarp.vectors import Vectors

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="6,8,10,12,14,16,18,20,22")
ap.add_argument("--alphas", default="4,6,8,12")
ap.add_argument("--targets", default="1965,1985")
args = ap.parse_args()
mx.set_cache_limit(int(1e9))
model, tok = load(MODEL)
V = Vectors()
targets = [int(t) for t in args.targets.split(",")]
t0 = time.time()
res = {"targets": targets, "grid": []}
for layer in [int(l) for l in args.layers.split(",")]:
    for alpha in [float(a) for a in args.alphas.split(",")]:
        e = {"layer": layer, "alpha": alpha, "stated": {}, "error": {}, "parsed": {}}
        for y in targets:
            r = run(model, tok, f"time:{y}", V, layer, alpha, [], what=("stated",))
            ys = [s["year"] for s in r["stated"]]
            got = [v for v in ys if v is not None]
            e["stated"][str(y)] = ys
            e["parsed"][str(y)] = len(got) / len(ys)
            e["error"][str(y)] = abs(float(np.median(got)) - y) if got else 999.0
        e["mean_error"] = float(np.mean(list(e["error"].values())))
        e["ok"] = min(e["parsed"].values()) >= 0.8
        res["grid"].append(e)
        print(f"layer {layer:2d} alpha {alpha:4g}: stated {e['stated']} mean error {e['mean_error']:.1f} "
              f"ok {e['ok']} ({time.time()-t0:.0f}s)", flush=True)
ok = [e for e in res["grid"] if e["ok"]]
best = min(ok, key=lambda e: (e["mean_error"], e["alpha"]))  # ties: the gentler push
res["chosen"] = {"layer": best["layer"], "alpha": best["alpha"], "mean_error": best["mean_error"]}
json.dump(res, open(RESULTS / "selection.json", "w"), indent=1)
print("chosen", res["chosen"])
