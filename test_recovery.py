"""Fault injection: a fake OOM mid-phase must halve chunk_size, then n_samples, and resume from the checkpoint."""
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import json, shutil
from train_curriculum import *
shutil.rmtree("runs/t_oom", ignore_errors=True)
a = parser().parse_args("--out runs/t_oom --n_samples 1024 --chunk 128 --sweep 8 --stages A".split()); T = Trainer(a)
orig, fired = Trainer.driver, []
def faulty(self, kind, steps):
    d = orig(self, kind, steps); f, n = d.compute_loss_and_update, [0]
    def g():
        n[0] += 1
        if (len(fired), n[0]) in ((0, 61), (1, 6)): fired.append((self.cfg["chunk"], self.cfg["n_samples"])); raise RuntimeError("RESOURCE_EXHAUSTED: injected")
        return f()
    d.compute_loss_and_update = g; return d
Trainer.driver = faulty; T.phase("A", 2.0, "sr", 70)
steps = [json.loads(l)["step"] for l in open("runs/t_oom/log.jsonl")]; ns = [json.loads(l)["n_samples"] for l in open("runs/t_oom/log.jsonl")]
assert fired == [(128, 1024), (64, 1024)] and T.cfg["chunk"] == 64 and T.cfg["n_samples"] == 512, (fired, T.cfg)
assert steps == list(range(60)) + list(range(50, 55)) + list(range(50, 70)) and ns[-1] == 512, steps
T2 = Trainer(a); assert T2.done == ["A:sr"] and T2.cfg["n_samples"] == 512
assert all(np.allclose(x, y) for x, y in zip(jax.tree.leaves(T2.vars), jax.tree.leaves(T.vars))); shutil.rmtree("runs/t_oom"); print("ok OOM recovery and resume")
