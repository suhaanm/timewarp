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
t0 = time.time()
for layer in [6, 10, 14, 18, 22]:
    line = []
    for alpha in [1, 2, 4, 8]:
        cell = []
        for y in [1950, 1980, 2000, 2040]:
            set_steering(model, layer, alpha * V.time(y, layer))
            a = answers(model, tok, qs, max_tokens=12)
            clear_all(model)
            ys = [parse_year(x) for x in a]
            cell.append(f"{y}:{int(np.median([v for v in ys if v])) if any(ys) else None}")
        line.append(f"a{alpha} " + " ".join(cell))
    print(f"L{layer:2d} | " + " | ".join(line), f"({time.time()-t0:.0f}s)", flush=True)
print("norms", {y: round(float(np.linalg.norm(V.time(y, 14))), 2) for y in [1950, 1980, 2000, 2040]}, "state norm", round(float(np.linalg.norm(V.none[13])), 1))
