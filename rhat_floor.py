import numpy as np, netket as nk, jax.numpy as jnp
rng = np.random.default_rng(0)
print("iid Gaussian data: chain length -> NetKet R-hat (mean, 95th pct) | sqrt(1+1/L)")
for nc, L in ((256, 8), (128, 16), (64, 32), (32, 64), (128, 512)):
    r = [float(nk.stats.statistics(jnp.asarray(rng.normal(size=(nc, L)))).R_hat) for _ in range(40)]
    print(f"  {nc:4d} x {L:4d}: {np.mean(r):.4f} {np.quantile(r, .95):.4f} | {np.sqrt(1 + 1 / L):.4f}")
