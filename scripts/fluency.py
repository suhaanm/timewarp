"""Text-quality guard: mean negative log-likelihood per token of each condition's open answers under the
unsteered model (same prompt, no date, no steering). Writes results/fluency.json."""
import argparse
import json

import mlx.core as mx
import numpy as np
from mlx_lm import load

from timewarp.common import DATA, RESULTS
from timewarp.model_io import MODEL
from timewarp.prompts import chat_ids

ap = argparse.ArgumentParser()
ap.add_argument("--gens", default=str(DATA / "main.jsonl"))
ap.add_argument("--out", default=str(RESULTS / "fluency.json"))
args = ap.parse_args()
mx.set_cache_limit(int(1e9))
model, tok = load(MODEL)
out = {}
for l in open(args.gens):
    r = json.loads(l)
    nll = []
    for o in r["open"]:
        p = chat_ids(tok, o["q"])
        a = tok.encode(o["answer"], add_special_tokens=False)
        if not a:
            continue
        ids = mx.array(p + a)[None]
        logits = model(ids)[0, len(p) - 1:-1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tl = mx.take_along_axis(lp, mx.array(a)[:, None], axis=-1)
        nll.append(float(-tl.mean()))
    out[r["cond"]] = {"mean_nll": float(np.mean(nll)), "n": len(nll)}
    print(r["cond"], round(out[r["cond"]]["mean_nll"], 3), flush=True)
json.dump(out, open(args.out, "w"), indent=1)
