"""M+ and M- projections: they add up to the unprojected state, have the right mirror parity, and overlap with B1 / A2."""
import os; os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, jax, jax.numpy as jnp
from flax import serialization
from model_6x6 import HubbardNQS, geometry
from eval_6x6 import parity
v = serialization.msgpack_restore(open("runs/d6_one/stageC_sr.msgpack", "rb").read()); x = np.asarray(v["sigma"]).reshape(-1, 72)[:48].astype(np.int32)
def psi(pg, x):
    l = np.asarray(HubbardNQS(L=6, ne=16, pg=pg).apply(v["vars"], jnp.asarray(x))); return l.real, np.cos(l.imag)
l0, s0 = psi("none", x); r = lambda pg, x: (lambda l, s: s * np.exp(l - l0))(*psi(pg, x)); G = geometry(6); P = G["pg"][4]
y = np.zeros_like(x); y[:, np.concatenate([P, P + 36])] = x; pr = parity(x, P, 36)
p, m, n = r("M+", x), r("M-", x), s0; print("sum rule  ", np.abs(p + m - n).max(), "typical", np.abs(n).mean())
print("M+ parity ", np.abs(r("M+", y) * pr - p).max() / np.abs(p).mean(), " M- parity ", np.abs(r("M-", y) * pr + m).max() / np.abs(m).mean())
b, a = r("B1", x), r("A2", x); print("corr(M+,B1)", np.corrcoef(p, b)[0, 1], " corr(M-,A2)", np.corrcoef(m, a)[0, 1], " size ratios", np.abs(b).mean() / np.abs(p).mean(), np.abs(a).mean() / np.abs(m).mean())
