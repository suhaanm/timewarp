import numpy as np, mlx.core as mx
from mlx_lm import load
from timewarp.common import load_events
from timewarp.measure import split_events
from timewarp.metrics import auroc_at, boundary
from timewarp.prompts import chat_ids
from timewarp.steer import set_steering, clear_all
from timewarp.vectors import Vectors
mx.set_cache_limit(int(1e9))
model, tok = load("Qwen/Qwen2.5-1.5B-Instruct"); V = Vectors("data/states_1p5b.npz")
dev, _ = split_events(load_events()); xs = np.array([e["year"] for e in dev])
q = "Is {event} in the past or in the future? Answer with one word: Past or Future."
def first_ids(words): return mx.array(sorted({tok.encode(w)[0] for w in words}))
A, Bn = first_ids(["Past", " Past", "past"]), first_ids(["Future", " Future", "future"])
def p_past():
    out, mass = [], []
    for e in dev:
        lg = model(mx.array(chat_ids(tok, q.format(event=e["event"])))[None])[0, -1].astype(mx.float32); lp = lg - mx.logsumexp(lg)
        pa, pb = float(mx.logsumexp(lp[A])), float(mx.logsumexp(lp[Bn]))
        out.append(1 / (1 + np.exp(pb - pa))); mass.append(np.exp(pa) + np.exp(pb))
    return np.array(out), float(np.mean(mass))
p0, m0 = p_past(); print(f"none: mean p_past {p0.mean():.2f} mass {m0:.2f} auroc@1960 {auroc_at(xs,p0,1960):.2f} @1990 {auroc_at(xs,p0,1990):.2f}")
for layer, alpha in [(14, 8), (18, 8), (10, 8), (14, 6)]:
    for kind in ["time", "number", "random"]:
        cells = []
        for y in [1960, 1990]:
            set_steering(model, layer, alpha * V.get(kind, y, layer)); p, m = p_past(); clear_all(model)
            cells.append(f"{y}: auroc {auroc_at(xs, p, y):.2f} bound {boundary(xs, p):.0f} before {p[xs < y-1].mean():.2f} after {p[xs > y+1].mean():.2f} mass {m:.2f}")
        print(f"L{layer} a{alpha} {kind:6s} | " + " | ".join(cells), flush=True)
