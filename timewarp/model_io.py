"""Forward passes on Qwen2-style MLX models: hidden states at chosen layers, next-token Yes/No odds, short answers."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate
from mlx_lm.models.base import create_attention_mask

from timewarp.common import MODEL  # noqa: F401  (re-exported)


def forward_capture(model, ids: list[int], layers: list[int]):
    """Teacher-forced pass over ids. Returns ({layer: [T, d] residual stream after block `layer`, 1-based},
    logits [T, vocab]). Steering hooks installed with timewarp.steer apply, since layers are called in turn."""
    inner = model.model
    h = inner.embed_tokens(mx.array(ids)[None])
    mask = create_attention_mask(h, None)
    want, hidden = set(layers), {}
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask, None)
        if i + 1 in want:
            hidden[i + 1] = h[0]
    out = inner.norm(h)
    logits = inner.embed_tokens.as_linear(out) if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(out)
    return hidden, logits[0]


def last_states(model, ids: list[int], layers: list[int]) -> dict[int, np.ndarray]:
    """Residual stream at the last position, float32, for each requested layer."""
    hidden, _ = forward_capture(model, ids, layers)
    out = {l: hidden[l][-1].astype(mx.float32) for l in layers}
    mx.eval(list(out.values()))
    return {l: np.array(v) for l, v in out.items()}


class TwoWay:
    """P(first option) against P(second option) for the first token of the answer. Each option is a few
    spellings (with and without a leading space); their first tokens are summed in probability."""

    def __init__(self, tok, a_words=("Past", " Past", "past"), b_words=("Future", " Future", "future")):
        def first(words):
            return mx.array(sorted({tok.encode(w)[0] for w in words}))
        self.a, self.b = first(a_words), first(b_words)
        assert not set(self.a.tolist()) & set(self.b.tolist())

    def p_first(self, model, ids: list[int]) -> tuple[float, float]:
        """Returns (P(a | a or b), share of next-token probability on a or b)."""
        logits = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        a, b = mx.logsumexp(logp[self.a]), mx.logsumexp(logp[self.b])
        mx.eval(a, b)
        a, b = float(a), float(b)
        return float(1 / (1 + np.exp(b - a))), float(np.exp(a) + np.exp(b))


def answers(model, tok, prompts: list[list[int]], max_tokens: int, batch: int = 32) -> list[str]:
    """Greedy short answers, in order."""
    out = []
    for i in range(0, len(prompts), batch):
        r = batch_generate(model, tok, prompts[i:i + batch], max_tokens=max_tokens)
        out.extend(r.texts)
    return out


class YesNo(TwoWay):
    """The pilot's Yes/No version (kept so scripts/explore/phrasing.py still runs)."""

    def __init__(self, tok):
        super().__init__(tok, ("Yes", " Yes", "yes"), ("No", " No", "no"))

    def p_yes(self, model, ids):
        return self.p_first(model, ids)
