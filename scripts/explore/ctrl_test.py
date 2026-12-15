import sys, time, numpy as np, mlx.core as mx
from mlx_lm import load
from timewarp.vectors import Vectors
from timewarp.model_io import answers
from timewarp.prompts import YEAR_QS, chat_ids, parse_year
from timewarp.steer import set_steering, clear_all
mx.set_cache_limit(int(1e9))
model_id, states = sys.argv[1], sys.argv[2]
model, tok = load(model_id); V = Vectors(states)
qs = [chat_ids(tok, q) for q in YEAR_QS]
for layer, alpha in [(14, 8), (18, 8), (14, 12), (14, 16)]:
    for kind in ["time", "number", "random"]:
        cell = []
        for y in [1950, 1980, 2000, 2040]:
            set_steering(model, layer, alpha * V.get(kind, y, layer))
            a = answers(model, tok, qs, max_tokens=14)
            clear_all(model)
            ys = [parse_year(x) for x in a]
            cell.append(f"{y}:{[v for v in ys]}")
        print(f"L{layer} a{alpha} {kind:6s} | " + " | ".join(cell), flush=True)
set_steering(model, 14, 8 * V.time(1950, 14)); print("sample:", answers(model, tok, [chat_ids(tok, "Describe a typical evening at home for a family today, in three sentences.")], max_tokens=80)); clear_all(model)
