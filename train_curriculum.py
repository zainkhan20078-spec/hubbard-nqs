"""Warm-started curriculum U/t = 2 -> 4 -> 8 for the 4x4 Hubbard NQS, with checkpointing and OOM recovery.

    ./w.sh python train_curriculum.py                 # full run (resumes automatically from ./runs/main)
    ./w.sh python train_curriculum.py --out runs/x --adam 50 --sr 100 100 100

Stage A: AdamW(1e-3) then MinSR. Stages B and C: warm start, MinSR. Exact energies are used only for
the printed rel. error, never by the optimiser.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")   # before importing jax
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp, optax, netket as nk
from flax import serialization
from model import BackflowNQS, make_system, make_sampler, n_params

EXACT = {float(k): v["E"] for k, v in json.load(open("exact_energies.json")).items()}
RHAT_MAX, ACC_MIN = 1.02, 0.20


def vram_gib():
    return jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30


class Trainer:
    def __init__(self, a):
        self.a, self.cfg = a, dict(n_samples=a.n_samples, chunk=a.chunk, p_swap=a.p_swap, sweep=a.sweep)
        os.makedirs(a.out, exist_ok=True)
        self.model = BackflowNQS(features=a.features, blocks=a.blocks, n_det=a.n_det, symmetry=a.symmetry)
        self.vars, self.opt, self.drv, self.done, self.wall = None, None, None, [], 0.0
        self.load()

    # ---- persistence -------------------------------------------------------------------------------
    def path(self, name): return os.path.join(self.a.out, name)

    def save(self, name="latest", **progress):
        blob = dict(vars=jax.device_get(self.vs.variables), sigma=np.asarray(self.vs.sampler_state.σ),
                    opt=jax.device_get(self.drv._optimizer_state) if progress and self.drv else {})
        with open(self.path(name + ".tmp"), "wb") as f: f.write(serialization.msgpack_serialize(serialization.to_state_dict(blob)))
        os.replace(self.path(name + ".tmp"), self.path(name + ".msgpack"))
        json.dump(dict(cfg=self.cfg, done=self.done, wall=self.wall, progress=progress), open(self.path(name + ".json"), "w"))

    def load(self, name="latest"):
        self.progress = {}
        if os.path.exists(self.path(name + ".json")):
            m = json.load(open(self.path(name + ".json"))); blob = serialization.msgpack_restore(open(self.path(name + ".msgpack"), "rb").read())
            self.vars, self.opt, self.cfg, self.done, self.wall, self.progress = blob["vars"], blob["opt"], m["cfg"], m["done"], m["wall"], m["progress"]

    # ---- state -------------------------------------------------------------------------------------
    def build(self, U):
        g, hi, self.ham = make_system(U); c = self.cfg
        self.vs = nk.vqs.MCState(make_sampler(hi, g, self.a.n_chains, c["sweep"], c["p_swap"]), self.model,
                                 n_samples=c["n_samples"], n_discard_per_chain=self.a.discard, chunk_size=c["chunk"], seed=self.a.seed, sampler_seed=self.a.seed + 1)
        if self.vars is not None: self.vs.variables = jax.tree.map(jnp.asarray, serialization.from_state_dict(self.vs.variables, self.vars))
        self.vs.sample(n_discard_per_chain=30)            # burn-in for the (possibly new) Hamiltonian

    def driver(self, kind, steps):
        a = self.a
        if kind == "adam":
            return nk.driver.VMC(self.ham, optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(a.lr_adam)), variational_state=self.vs)
        # step 0 is the step count of THIS driver; short warm-up, then cosine decay to 5%
        lr = optax.warmup_cosine_decay_schedule(a.lr_sr / 5, a.lr_sr, min(20, steps // 5 + 1), steps, a.lr_sr / 20)
        opt = optax.chain(optax.clip_by_global_norm(a.clip), optax.sgd(lr))
        return nk.driver.VMC_SR(self.ham, opt, diag_shift=a.diag_shift, variational_state=self.vs, mode="real",
                                use_ntk=True, on_the_fly=False, momentum=a.momentum or None, chunk_size_bwd=self.cfg["chunk"])

    # ---- optimisation ------------------------------------------------------------------------------
    def phase(self, stage, U, kind, steps):
        tag = f"{stage}:{kind}"
        if tag in self.done or steps == 0: return
        start = self.progress.get("step", 0) if self.progress.get("tag") == tag else 0
        while True:
            try:
                self.build(U); self._loop(stage, U, kind, start, steps); break
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e): raise
                if self.cfg["chunk"] > 64: self.cfg["chunk"] //= 2
                elif self.cfg["n_samples"] > 512: self.cfg["n_samples"] //= 2
                else: raise
                print(f"!! OOM -> chunk={self.cfg['chunk']} n_samples={self.cfg['n_samples']}, resuming from checkpoint", flush=True)
                cfg = self.cfg; self.load(); self.cfg = cfg; jax.clear_caches()
                start = self.progress.get("step", 0) if self.progress.get("tag") == tag else 0
        self.done.append(tag); self.vars = jax.device_get(self.vs.variables)
        self.save(); self.save(f"stage{stage}_{kind}"); self.progress = {}

    def _loop(self, stage, U, kind, start, steps):
        drv = self.drv = self.driver(kind, steps)
        if start: drv._optimizer_state = jax.tree.map(jnp.asarray, serialization.from_state_dict(drv._optimizer_state, self.opt))
        low_acc, log = 0, open(self.path("log.jsonl"), "a")
        drv._step_count = start; E0 = EXACT[U]; t0 = time.time(); bad = 0
        for i in range(start, steps):
            drv.reset_step(); s, dp = drv.compute_loss_and_update(); acc = float(self.vs.sampler_state.acceptance)
            now = time.time(); self.wall += now - t0; dt, t0 = now - t0, now
            E, var = float(np.real(s.mean)), float(np.real(s.variance))
            if not np.isfinite(E) or not all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(dp)):
                bad += 1; print(f"!! non-finite update at step {i}: skipped ({bad})", flush=True)
                if bad > 5: raise FloatingPointError("repeated non-finite updates")
                continue
            drv.update_parameters(dp); drv._step_count += 1
            rec = dict(stage=stage, U=U, kind=kind, step=i, E=E, err=float(s.error_of_mean), var=var, rhat=float(s.R_hat),
                       acc=acc, dt=dt, wall=self.wall, rel=(E - E0) / abs(E0), n_samples=self.vs.n_samples, p_swap=self.cfg["p_swap"])
            log.write(json.dumps(rec) + "\n")
            if i % 20 == 0 or i == steps - 1:
                log.flush(); print(f"[{stage} U={U:g} {kind:4s} {i:4d}] E={E:9.4f}({rec['err']:.4f}) rel={rec['rel']:+.2e} var={var:8.4f} "
                                   f"Rhat={rec['rhat']:.3f} acc={acc:.2f} {dt:.2f}s vram={vram_gib():.2f}G", flush=True)
            low_acc = low_acc + 1 if acc < ACC_MIN else 0
            if low_acc >= 5 and self.cfg["p_swap"] == 0:
                self.cfg["p_swap"] = 0.3; print(f"!! acceptance {acc:.2f} < {ACC_MIN}: adding spin-exchange / pair-hopping moves", flush=True)
                g, hi, _ = make_system(U); self.vs.sampler = make_sampler(hi, g, self.a.n_chains, self.cfg["sweep"], 0.3); self.vs.sample(n_discard_per_chain=30)
            if i % 50 == 49: self.save(tag=f"{stage}:{kind}", step=i + 1)
        log.close()

    # ---- measurement at fixed parameters --------------------------------------------------------------
    def evaluate(self, stage, U, n_samples):
        """Fresh long-chain estimate with frozen parameters: the only numbers quoted as results."""
        if any(r["stage"] == stage for r in self.results()): return
        self.build(U); vs = self.vs; vs.n_samples = n_samples; vs.sample(n_discard_per_chain=30)
        s = vs.expect(self.ham); E = float(np.real(s.mean))
        r = dict(stage=stage, U=U, E=E, err=float(s.error_of_mean), var=float(np.real(s.variance)), rhat=float(s.R_hat), tau=float(s.tau_corr),
                 acc=float(vs.sampler_state.acceptance), exact=EXACT[U], rel=(E - EXACT[U]) / abs(EXACT[U]), n_samples=int(vs.n_samples),
                 n_params=n_params(vs.parameters), wall=self.wall, peak_vram_gib=vram_gib(), cfg=dict(self.cfg), rhat_ok=bool(s.R_hat < RHAT_MAX))
        with open(self.path("results.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
        print(f"== {stage} U={U:g}: E={E:.5f}+-{r['err']:.5f} exact={EXACT[U]:.5f} rel={r['rel']:+.2e} var={r['var']:.4f} Rhat={r['rhat']:.4f} acc={r['acc']:.2f}", flush=True)

    def results(self):
        p = self.path("results.jsonl"); return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def parser():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--out", default="runs/main"); A("--stages", default="ABC"); A("--adam", type=int, default=300); A("--sr", type=int, nargs=3, default=[600, 600, 1000])
    A("--features", type=int, default=24); A("--blocks", type=int, default=2); A("--n_det", type=int, default=2); A("--symmetry", default="full")
    A("--n_samples", type=int, default=2048); A("--n_chains", type=int, default=64); A("--chunk", type=int, default=512); A("--sweep", type=int, default=24); A("--discard", type=int, default=2)
    A("--p_swap", type=float, default=0.0); A("--lr_adam", type=float, default=1e-3); A("--lr_sr", type=float, default=0.1); A("--clip", type=float, default=1.0)
    A("--diag_shift", type=float, default=1e-3); A("--momentum", type=float, default=0.0); A("--n_eval", type=int, default=65536); A("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    a = parser().parse_args(); T = Trainer(a); print(vars(a), flush=True)
    json.dump(vars(a), open(T.path("config.json"), "w"), indent=1)
    for stage, U, n in zip("ABC", (2.0, 4.0, 8.0), a.sr):
        if stage not in a.stages: continue
        if stage == a.stages[0]: T.phase(stage, U, "adam", a.adam)
        T.phase(stage, U, "sr", n)
        if a.n_eval: T.evaluate(stage, U, a.n_eval)
    print(f"done: wall {T.wall/60:.1f} min, peak VRAM {vram_gib():.2f} GiB, params {n_params(T.vs.parameters) if hasattr(T,'vs') else '-'}")
