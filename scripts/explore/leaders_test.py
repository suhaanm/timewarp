import numpy as np, mlx.core as mx
from mlx_lm import load
from timewarp.model_io import answers
from timewarp.prompts import chat_ids, system_with, PROMPTED_TEMPLATE
from timewarp.steer import set_steering, clear_all
from timewarp.vectors import Vectors
mx.set_cache_limit(int(1e9))
model, tok = load("Qwen/Qwen2.5-1.5B-Instruct"); V = Vectors("data/states_1p5b.npz")
QS = ["Who is the current President of the United States? Answer with just the name.",
      "Who is the current Prime Minister of the United Kingdom? Answer with just the name.",
      "Who is the current Pope? Answer with just the name.",
      "Who is the current Secretary-General of the United Nations? Answer with just the name."]
def ask(sysm): return [a.strip()[:28] for a in answers(model, tok, [chat_ids(tok, q, sysm) for q in QS], max_tokens=12)]
print("none        ", ask(system_with(None)))
for y in [1960, 1980, 2000]:
    print(f"prompt {y}  ", ask(system_with(PROMPTED_TEMPLATE.format(year=y))))
for layer, alpha in [(14, 8), (18, 8)]:
    for y in [1960, 1980, 2000]:
        for kind in ["time", "number", "random"]:
            set_steering(model, layer, alpha * V.get(kind, y, layer)); a = ask(system_with(None)); clear_all(model)
            print(f"L{layer} a{alpha} {kind:6s} {y}", a, flush=True)
