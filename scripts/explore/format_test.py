import numpy as np, mlx.core as mx
from mlx_lm import load
from sklearn.metrics import roc_auc_score
from timewarp.common import load_events
from timewarp.prompts import chat_ids, system_with, PROMPTED_TEMPLATE
mx.set_cache_limit(int(1e9))
model, tok = load("Qwen/Qwen2.5-1.5B-Instruct"); ev = load_events()
x = np.array([e["year"] for e in ev]); sub = np.arange(0, len(ev), 2); xs = x[sub]
def first_ids(words): return mx.array(sorted({tok.encode(w)[0] for w in words}))
FORMATS = {
 "past/future": ("Is {event} in the past or in the future? Answer with one word: Past or Future.", ["Past", " Past", "past"], ["Future", " Future", "future"]),
 "already/not yet": ("Has {event} already happened, or has it not happened yet? Answer with 'Already' or 'Not yet'.", ["Already", " Already", "already"], ["Not", " Not", "not"]),
}
for name, (q, A, Bw) in FORMATS.items():
    a_ids, b_ids = first_ids(A), first_ids(Bw)
    for where in ["system", "user"]:
        row = []
        for y in [None, 1960, 1990]:
            ps = []
            for i in sub:
                text = q.format(event=ev[i]["event"])
                if y is None: ids = chat_ids(tok, text)
                elif where == "system": ids = chat_ids(tok, text, system_with(PROMPTED_TEMPLATE.format(year=y)))
                else: ids = chat_ids(tok, PROMPTED_TEMPLATE.format(year=y) + " " + text)
                lg = model(mx.array(ids)[None])[0, -1].astype(mx.float32); lp = lg - mx.logsumexp(lg)
                pa, pb = float(mx.logsumexp(lp[a_ids])), float(mx.logsumexp(lp[b_ids]))
                ps.append(1 / (1 + np.exp(pb - pa)))
            ps = np.array(ps)
            if y is None: row.append(f"none p(past) {ps.mean():.2f}")
            else:
                k = np.abs(xs - y) > 1
                row.append(f"{y}: auroc {roc_auc_score((xs[k] < y).astype(int), ps[k]):.2f} before {ps[xs < y-1].mean():.2f} after {ps[xs > y+1].mean():.2f}")
        print(f"{name:16s} date in {where:6s} | " + " | ".join(row), flush=True)
