"""Exactness checks for the steering hook on the real model (downloads Qwen2.5-1.5B-Instruct on first use;
skipped if it cannot be loaded)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def model_tok():
    from mlx_lm import load
    try:
        return load("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"model unavailable: {e}")


def _ids(tok):
    from timewarp.prompts import chat_ids
    return chat_ids(tok, "What year is it?")


def test_zero_vector_and_removal_are_exact(model_tok):
    from timewarp.steer import clear_all, set_steering
    model, tok = model_tok
    x = mx.array(_ids(tok))[None]
    ref = model(x)
    set_steering(model, 12, np.zeros(model.args.hidden_size, np.float32))
    same = model(x)
    set_steering(model, 12, None)
    back = model(x)
    clear_all(model)
    assert mx.array_equal(ref, same).item() and mx.array_equal(ref, back).item()


def test_block_output_shifts_by_vec(model_tok):
    from timewarp.model_io import forward_capture
    from timewarp.steer import clear_all, set_steering
    model, tok = model_tok
    ids = _ids(tok)
    vec = np.random.default_rng(0).standard_normal(model.args.hidden_size).astype(np.float32) * 2
    h0, l0 = forward_capture(model, ids, [11, 12])
    set_steering(model, 12, vec)
    h1, l1 = forward_capture(model, ids, [11, 12])
    clear_all(model)
    assert mx.array_equal(h0[11], h1[11]).item()  # before the hook: untouched
    base = np.array(h0[12].astype(mx.float32))
    diff = np.array(h1[12].astype(mx.float32)) - base
    tol = 0.02 + 2.0 ** -7 * (np.abs(base) + np.abs(vec[None, :]))  # one bf16 rounding step
    err = np.abs(diff - vec[None, :])
    assert (err <= tol).all(), (err - tol).max()
    assert not mx.array_equal(l0, l1).item()


def test_set_steering_replaces_not_stacks(model_tok):
    from timewarp.steer import Steered, clear_all, set_steering
    model, tok = model_tok
    d = model.args.hidden_size
    set_steering(model, 12, np.ones(d, np.float32))
    set_steering(model, 12, 2 * np.ones(d, np.float32))
    blk = model.model.layers[11]
    assert isinstance(blk, Steered) and not isinstance(blk.block, Steered)
    assert float(blk.vec[0]) == 2.0
    clear_all(model)
    assert not any(isinstance(b, Steered) for b in model.model.layers)


def test_steering_reaches_generation(model_tok):
    """The batched generator used for every answer must see the hook too."""
    from timewarp.model_io import answers
    from timewarp.steer import clear_all, set_steering
    model, tok = model_tok
    ids = _ids(tok)
    a = answers(model, tok, [ids], max_tokens=6)
    set_steering(model, 12, 40 * np.random.default_rng(1).standard_normal(model.args.hidden_size).astype(np.float32))
    b = answers(model, tok, [ids], max_tokens=6)
    clear_all(model)
    assert a != b
