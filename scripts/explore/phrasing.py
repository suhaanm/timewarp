import sys, numpy as np, mlx.core as mx
from mlx_lm import load
from sklearn.metrics import roc_auc_score
from timewarp.common import load_events
from timewarp.model_io import YesNo
from timewarp.prompts import chat_ids, system_with, PROMPTED_TEMPLATE
mx.set_cache_limit(int(1e9))
model_id = sys.argv[1]
model, tok = load(model_id); yn = YesNo(tok); ev = load_events()
x = np.array([e["year"] for e in ev])
QS = ["Has {event} happened yet? Answer with Yes or No.",
      "Has {event} already happened? Answer with Yes or No.",
      "Is {event} in the past? Answer with Yes or No.",
      "Answer with Yes or No: has {event} taken place by now?",
      "Did {event} happen before today? Answer with Yes or No."]
sub = np.arange(0, len(ev), 2)  # every other event, to keep it quick
for q in QS:
    row = []
    for y in [None, 1960, 1990]:
        sysm = system_with(None if y is None else PROMPTED_TEMPLATE.format(year=y))
        ps = np.array([yn.p_yes(model, chat_ids(tok, q.format(event=ev[i]["event"]), sysm))[0] for i in sub])
        xs = x[sub]
        if y is None:
            row.append(f"none: mean p_yes {ps.mean():.2f}")
        else:
            k = np.abs(xs - y) > 1
            row.append(f"{y}: auroc {roc_auc_score((xs[k] < y).astype(int), ps[k]):.2f} before {ps[xs < y-1].mean():.2f} after {ps[xs > y+1].mean():.2f}")
    print(q[:45], "|", " | ".join(row), flush=True)
