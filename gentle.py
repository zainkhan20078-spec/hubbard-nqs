"""Gentle GPU mode, switched on by GENTLE=<rest ratio>, e.g. GENTLE=1 rests as long as it works (about half the average load).
The same numbers are computed; the work is only cut into short pieces with a pause after each. GENTLE_CHUNK: configurations per
network call; GENTLE_PIECE: network calls per piece. Without GENTLE this module does nothing."""
import os, time
import jax, jax.numpy as jnp

REST = float(os.environ.get("GENTLE", 0)); CHUNK = int(os.environ.get("GENTLE_CHUNK", 512)); PIECE = int(os.environ.get("GENTLE_PIECE", 16)); TIMES = {}


def paced(name, fn):
    """Run fn, wait for the GPU to finish, then rest REST times as long (at most 30 s, so a compilation does not cause a long pause)."""
    if REST <= 0: return fn
    def f(*a, **k):
        t = time.time(); r = fn(*a, **k); jax.block_until_ready([v for v in jax.tree.leaves(r) if isinstance(v, jax.Array)]); d = time.time() - t
        n, s, m = TIMES.get(name, (0, 0.0, 0.0)); TIMES[name] = (n + 1, s + d, max(m, d)); rest(d); return r
    return f


def pieces(name, fn, fixed):
    """fn(*fixed, *lists) maps over the first axis of every list: call it on PIECE rows at a time."""
    if REST <= 0: return fn
    g = paced(name, fn)
    def f(*a):
        n = len(a[fixed]); return jnp.concatenate([g(*a[:fixed], *(v[i:i + PIECE] for v in a[fixed:])) for i in range(0, n, PIECE)]) if n > PIECE else g(*a)
    return f


SLEPT = [0.0]                                                                      # seconds rested so far


def paced_rest(name, fn):
    """Like paced, for a call that contains paced pieces: rest only for the part that did not rest yet."""
    if REST <= 0: return fn
    def f(*a, **k):
        t, b0, s0 = time.time(), sum(v[1] for v in TIMES.values()), SLEPT[0]; r = fn(*a, **k); jax.block_until_ready([v for v in jax.tree.leaves(r) if isinstance(v, jax.Array)])
        d = max(0.0, time.time() - t - (SLEPT[0] - s0) - (sum(v[1] for v in TIMES.values()) - b0)); n, s, m = TIMES.get(name, (0, 0.0, 0.0)); TIMES[name] = (n + 1, s + d, max(m, d)); rest(d); return r
    return f


def rest(d): t = time.time(); time.sleep(min(30.0, REST * d)); SLEPT[0] += time.time() - t


def report(): return " ".join(f"{k}:{n}x{s / n:.2f}s(max {m:.2f})" for k, (n, s, m) in TIMES.items()) + f" rested {SLEPT[0]:.0f}s"
