"""Curriculum training of StripeNQS on 4-leg Hubbard ribbons; same optimiser, checkpoints and OOM recovery as train_6x6.py.

    ./w.sh python train_stripe.py --out runs/stripe_8x4_cyl --ky 0
    ./w.sh python train_stripe.py --out runs/stripe_8x4_pbc --pbc
    ./w.sh python train_stripe.py --out runs/stripe_16x4_cyl --Lx 16 --ne 28

AdamW warm-up at the first U only, then MinSR at every U with warm start. Energies reported are those of H alone, never
including the spin penalty. References (exact 4x4 only) are printed, the optimiser never sees them.
Rerunning the same command resumes from the last checkpoint (every 20 steps).
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")   # before importing jax
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp, optax, netket as nk
from flax import serialization
import gentle
from model_stripe import StripeNQS, LocalEnergy, make_system, make_sampler, n_params, geometry

REF = {(4, 4, k.startswith("pbc"), 7, float(k[5:])): v["E"] for k, v in json.load(open("exact_4x4_doped.json")).items()} if os.path.exists("exact_4x4_doped.json") else {}


def vram_gib(): return jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2 ** 30


class FastMCState(nk.vqs.MCState):
    """MCState whose local energies come from LocalEnergy (no padding with empty hops)."""
    def local_estimators(self, op, *, chunk_size=None):
        s = self.samples; e, kin, D = self._le(self.variables, s.reshape(-1, s.shape[-1]), self._U)
        object.__setattr__(self, "_docc", float(D.mean() / (s.shape[-1] // 2)))
        if getattr(self, "_lam", 0.0):                                              # train on H + lam S^2: same eigenstates, higher spins cost energy
            s2 = self._le.spin2(self.variables, s.reshape(-1, s.shape[-1])); object.__setattr__(self, "_E", (float(e.mean()), float(e.var()), float(s2.mean()))); e = e + self._lam * s2
        return jnp.asarray(e.reshape(s.shape[:-1]))


class Trainer:
    def __init__(self, a):
        self.a, self.cfg = a, dict(n_samples=a.n_samples, chunk=a.chunk)
        os.makedirs(a.out, exist_ok=True)
        self.geo = (a.Lx, a.Ly, not a.pbc); self.N = a.Lx * a.Ly
        self.model = StripeNQS(Lx=a.Lx, Ly=a.Ly, open_x=not a.pbc, ne=a.ne, features=a.features, blocks=a.blocks, n_det=a.n_det, start=a.start, ky=a.ky, flip=not a.no_flip, mag=a.mag, refl=a.refl, xstep=a.xstep, gen=a.gen)
        self.vars, self.opt, self.sigma, self.drv, self.done, self.wall, self.oom = None, None, None, None, [], 0.0, 0
        self.load()
        if self.vars is None and a.init:
            self.vars = serialization.msgpack_restore(open(a.init, "rb").read())["vars"]; print("warm start from", a.init, flush=True)

    def path(self, name): return os.path.join(self.a.out, name)

    def save(self, name="latest", **progress):
        blob = dict(vars=jax.device_get(self.vs.variables), sigma=np.asarray(self.vs.sampler_state.σ), opt=jax.device_get(self.opt_state) if progress else {})
        with open(self.path(name + ".tmp"), "wb") as f: f.write(serialization.msgpack_serialize(serialization.to_state_dict(blob)))
        os.replace(self.path(name + ".tmp"), self.path(name + ".msgpack"))
        json.dump(dict(cfg=self.cfg, done=self.done, wall=self.wall, oom=self.oom, progress=progress), open(self.path(name + ".json"), "w"))

    def load(self, name="latest"):
        self.progress = {}
        if os.path.exists(self.path(name + ".json")):
            m = json.load(open(self.path(name + ".json"))); b = serialization.msgpack_restore(open(self.path(name + ".msgpack"), "rb").read())
            self.vars, self.opt, self.sigma = b["vars"], b["opt"], b["sigma"]
            self.cfg, self.done, self.wall, self.oom, self.progress = m["cfg"], m["done"], m["wall"], m.get("oom", 0), m["progress"]

    def p_swap(self, U): return self.a.p_swap if U >= 4 else 0.0

    def build(self, U, n_chains=None, seed=None, burn=30):
        if gentle.REST: self.cfg["chunk"] = min(self.cfg["chunk"], gentle.CHUNK)
        a, c = self.a, self.cfg; g, hi, self.ham = make_system(self.geo, a.ne, U); seed = a.seed if seed is None else seed
        self.vs = FastMCState(make_sampler(hi, g, n_chains or a.n_chains, a.sweep, self.p_swap(U)), self.model, n_samples=c["n_samples"],
                              n_discard_per_chain=a.discard, chunk_size=c["chunk"], seed=a.seed, sampler_seed=seed + 1)
        object.__setattr__(self.vs, "_le", LocalEnergy(self.geo, self.model.apply, c["chunk"], a.pin, a.pin_right)); object.__setattr__(self.vs, "_U", U); object.__setattr__(self.vs, "_lam", getattr(a, "spin_pen", 0.0))
        if self.vars is not None: self.vs.variables = jax.tree.map(jnp.asarray, serialization.from_state_dict(self.vs.variables, self.vars))
        object.__setattr__(self.vs, "sample", gentle.paced("sample", self.vs.sample)) if gentle.REST else None
        self.vs.sample(n_discard_per_chain=burn)

    # ---- optimisation ------------------------------------------------------------------------------
    def make_step(self, kind, steps):
        a = self.a
        if kind == "adam":
            tx = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(a.lr_adam)); st = tx.init(self.vs.parameters); apply = self.model.apply
            def grad(p, x, w):                                                      # 2 <(E_loc - E) grad log|psi|>, in chunks
                def f(c): return jax.grad(lambda q: (apply({"params": q}, c[0]).real * c[1]).sum())(p)
                g = jax.lax.map(f, (x.reshape(-1, 128, x.shape[-1]), w.reshape(-1, 128))); return jax.tree.map(lambda v: v.sum(0), g)
            grad = gentle.paced("grad", jax.jit(grad))
            def step(st, i):
                self.vs.reset(); e = self.vs.local_estimators(None); s = nk.stats.statistics(e); x = self.vs.samples.reshape(-1, self.vs.samples.shape[-1])
                return s, grad(self.vs.parameters, x, ((e.ravel() - e.mean()) * 2 / e.size).astype(jnp.float32))
            return tx, st, step
        lr = optax.warmup_cosine_decay_schedule(a.lr_sr / 5, a.lr_sr, min(20, steps // 5 + 1), steps, a.lr_sr / 20)
        tx = optax.chain(optax.clip_by_global_norm(a.clip), optax.sgd(lr))
        drv = nk.driver.VMC_SR(self.ham, tx, diag_shift=a.diag_shift, variational_state=self.vs, mode="real", use_ntk=True, on_the_fly=False, chunk_size_bwd=self.cfg["chunk"])
        def step(st, i): drv._step_count = i; drv.reset_step(); return drv.compute_loss_and_update()
        return tx, tx.init(self.vs.parameters), gentle.paced_rest("sr", step)

    def phase(self, stage, U, kind, steps):
        tag = f"{stage}:{kind}"
        if tag in self.done or steps == 0: return
        start = self.progress.get("step", 0) if self.progress.get("tag") == tag else 0
        while True:
            try: self.build(U); self._loop(stage, U, kind, start, steps); break
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e): raise
                self.oom += 1
                if self.cfg["chunk"] > 64: self.cfg["chunk"] //= 2
                elif self.cfg["n_samples"] > 512: self.cfg["n_samples"] //= 2
                else: raise
                print(f"!! OOM -> chunk={self.cfg['chunk']} n_samples={self.cfg['n_samples']}, resuming from checkpoint", flush=True)
                cfg, oom = self.cfg, self.oom; self.load(); self.cfg, self.oom = cfg, oom; jax.clear_caches()
                start = self.progress.get("step", 0) if self.progress.get("tag") == tag else 0
        self.done.append(tag); self.vars = jax.device_get(self.vs.variables); self.progress = {}
        self.save(); self.save(f"stage{stage}_{kind}")

    def _loop(self, stage, U, kind, start, steps):
        a = self.a; tx, self.opt_state, step = self.make_step(kind, steps); N = self.N; ref = REF.get((a.Lx, a.Ly, a.pbc, a.ne, U)) if not a.pin else None; bad = 0
        if start: self.opt_state = jax.tree.map(jnp.asarray, serialization.from_state_dict(self.opt_state, self.opt))
        upd = jax.jit(lambda g, s, p: (lambda us: (optax.apply_updates(p, us[0]), us[1]))(tx.update(g, s, p)))
        snaps = {int(round(f * steps)) for f in a.snap} if kind == "sr" else set(); log = open(self.path("log.jsonl"), "a"); t0 = time.time()
        for i in range(start, steps):
            s, dp = step(self.opt_state, i); acc = float(self.vs.sampler_state.acceptance); E, var = float(np.real(s.mean)), float(np.real(s.variance)); s2 = None
            if self.vs._lam: E, var, s2 = self.vs._E                                 # report the energy of H alone
            if not np.isfinite(E) or not all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(dp)):
                bad += 1; print(f"!! non-finite update at step {i}: skipped ({bad})", flush=True)
                if bad > 5: raise FloatingPointError("repeated non-finite updates")
                continue
            dp = jax.tree.map(lambda g, p: jnp.asarray(g, p.dtype), dp, self.vs.parameters)
            self.vs.parameters, self.opt_state = upd(dp, self.opt_state, self.vs.parameters)
            now = time.time(); dt, t0 = now - t0, now; self.wall += dt
            rec = dict(stage=stage, U=U, kind=kind, step=i, E=E, e=E / N, err=float(s.error_of_mean), var=var, rhat=float(s.R_hat), acc=acc, D=self.vs._docc, dt=dt,
                       wall=self.wall, rel=(E - ref) / abs(ref) if ref else None, n_samples=self.vs.n_samples, p_swap=self.p_swap(U), vram=vram_gib(), S2=s2)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if i % 20 == 0 or i == steps - 1:
                print(f"[{stage} U={U:g} {kind:4s} {i:4d}] E/N={E/N:.6f}({rec['err']/N:.6f}) " + (f"rel={rec['rel']:+.2e} " if ref else "") +
                      f"var/N={var/N:.4f} D={rec['D']:.4f} Rhat={rec['rhat']:.3f} acc={acc:.2f} " + (f"S2={s2:.3f} " if s2 is not None else "") + f"{dt:.2f}s vram={vram_gib():.2f}G", flush=True)
            if i + 1 in snaps: self.save(f"snap_{stage}_{i+1:04d}")
            if i % 20 == 19: self.save(tag=f"{stage}:{kind}", step=i + 1)
        log.close()


def parser():
    p = argparse.ArgumentParser(); A = p.add_argument; B = lambda n: p.add_argument(n, action="store_true")
    A("--out", default="runs/stripe_8x4_cyl"); A("--Lx", type=int, default=8); A("--Ly", type=int, default=4); B("--pbc"); A("--ne", type=int, default=14); A("--Us", type=float, nargs="+", default=[2., 4., 8.])
    A("--stages", default="ABC"); A("--adam", type=int, default=300); A("--sr", type=int, nargs="+", default=[300, 300, 800]); A("--init", default="")
    A("--features", type=int, default=48); A("--blocks", type=int, default=3); A("--n_det", type=int, default=8); A("--start", default="shell"); A("--ky", type=int, default=0); A("--refl", type=int, default=0); A("--xstep", type=int, default=0); B("--gen"); B("--no_flip"); B("--mag")
    A("--pin", type=float, default=0.0); A("--pin_right", type=int, default=0)
    A("--n_samples", type=int, default=2048); A("--n_chains", type=int, default=64); A("--chunk", type=int, default=512); A("--sweep", type=int, default=64); A("--discard", type=int, default=2)
    A("--p_swap", type=float, default=0.3); A("--lr_adam", type=float, default=1e-3); A("--lr_sr", type=float, default=0.05); A("--clip", type=float, default=1.0); A("--diag_shift", type=float, default=1e-2)
    A("--spin_pen", type=float, default=0.1); A("--snap", type=float, nargs="*", default=[0.05, 0.1, 0.25, 0.5]); A("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    a = parser().parse_args(); T = Trainer(a); print(vars(a), flush=True); json.dump(vars(a), open(T.path("config.json"), "w"), indent=1)
    for i, (stage, U, n) in enumerate(zip(a.stages, a.Us, a.sr)):
        if i == 0: T.phase(stage, U, "adam", a.adam)
        T.phase(stage, U, "sr", n)
    print(f"done: wall {T.wall/60:.1f} min, peak VRAM {vram_gib():.2f} GiB, params {n_params(T.vs.parameters) if hasattr(T, 'vs') else '-'}, OOM events {T.oom}", flush=True)
