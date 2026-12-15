"""Re-run two conditions of the 1.5B main run with the final code and compare every answer with the stored ones
(PLAN.md, amendment 4, item 8). Greedy decoding, so they should match exactly."""
import json

import mlx.core as mx
from mlx_lm import load

from timewarp.common import load_events
from timewarp.measure import run
from timewarp.model_io import MODEL
from timewarp.vectors import Vectors

mx.set_cache_limit(int(1e9))
stored = {r["cond"]: r for r in map(json.loads, open("data/main.jsonl"))}
model, tok = load(MODEL)
V = Vectors()
ev = load_events()
out = {}
for cond in ["time:1950", "number:1950"]:
    s = stored[cond]
    r = run(model, tok, cond, V, s["layer"], s["alpha"], ev)
    same = {k: [a["answer"] for a in r[k]] == [a["answer"] for a in s[k]] for k in ["leaders", "stated", "ages", "open"]}
    dp = max(abs(a["p_past"] - b["p_past"]) for a, b in zip(r["events"], s["events"]))
    out[cond] = {"identical_text": same, "max_event_prob_difference": dp}
    print(cond, out[cond], flush=True)
json.dump(out, open("results/repro_check.json", "w"), indent=1)
