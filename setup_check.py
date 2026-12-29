"""Environment check: GPU visible to JAX, 8 GB VRAM guardrail active, linear algebra works.

Run:  ./w.sh python setup_check.py      (inside WSL2 Ubuntu)
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")   # before importing jax

import subprocess, sys, time
import jax, jax.numpy as jnp
import flax, netket as nk, optax


def main() -> int:
    print(f"python {sys.version.split()[0]} | jax {jax.__version__} | netket {nk.__version__}"
          f" | flax {flax.__version__} | optax {optax.__version__}")
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    devs = jax.devices()
    print("jax.devices():", devs)
    if devs[0].platform != "gpu":
        print("FAIL: JAX does not see the GPU"); return 1
    lim = devs[0].memory_stats()["bytes_limit"] / 2**30
    print(f"XLA memory pool limit: {lim:.2f} GiB")
    if lim > 6.6:
        print("FAIL: memory guardrail (0.80) not active"); return 1

    # The two kernels that dominate this workload: batched small LU, and one dense SPD solve.
    a = jax.random.normal(jax.random.key(0), (65536, 8, 8), jnp.float32)
    f = jax.jit(jnp.linalg.slogdet); jax.block_until_ready(f(a))
    t = time.time(); jax.block_until_ready(f(a)); print(f"slogdet 65536x8x8 f32: {(time.time()-t)*1e3:.1f} ms")
    for dt in (jnp.float32, jnp.float64):
        m = jax.random.normal(jax.random.key(1), (2048, 2048), dt)
        m = m @ m.T + 2048 * jnp.eye(2048, dtype=dt); b = jnp.ones(2048, dt)
        g = jax.jit(lambda m, b: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(m), b))
        x = jax.block_until_ready(g(m, b)); t = time.time(); jax.block_until_ready(g(m, b))
        print(f"cholesky solve 2048 {dt.__name__}: {(time.time()-t)*1e3:.1f} ms, residual {jnp.linalg.norm(m@x-b):.1e}")
    print("PASS"); return 0


if __name__ == "__main__":
    sys.exit(main())
