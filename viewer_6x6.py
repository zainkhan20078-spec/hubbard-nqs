"""Live browser viewer for a training run: http://localhost:8765 (charts) and http://localhost:8765/3d (3D scene, WebGL).

    ./w.sh python viewer_6x6.py --runs runs/hubbard_6x6_hf runs/hubbard_6x6_doped

Follows whichever run wrote its log most recently. Read-only and separate from training. It (1) tails log.jsonl and (2) runs a small Metropolis sampler
on the CPU with the newest checkpoint, so the electrons on screen follow the current wavefunction.
JAX is pinned to the CPU here: the viewer never takes VRAM from the training process.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
import argparse, asyncio, json, subprocess, time
import numpy as np
from aiohttp import web, WSMsgType

HERE = os.path.dirname(os.path.abspath(__file__))
DOCC = {18: {2: 12.522 / 72, 4: 17.43 / 144, 8: 15.51 / 288}, 16: {}}   # AFQMC, Qin et al. 2016 Table IV
REFE = {18: {2: -41.457, 4: -30.865, 8: -19.00}, 16: {8: -0.7272 * 36}}
NW = 32                                                # walkers


class Walkers:
    """Metropolis hops on |psi|^2 of the latest checkpoint; walker 0 is the one drawn."""
    def __init__(self, run, cfg):
        import jax, jax.numpy as jnp
        from model_6x6 import HubbardNQS, geometry, _disp
        self.run, self.mtime, self.vars, self.rng = run, 0, None, np.random.default_rng()
        self.L, ne = cfg["L"], cfg["ne"]; self.N = N = self.L ** 2; m = HubbardNQS(L=self.L, ne=ne, **{k: cfg[k] for k in ("features", "blocks", "n_det", "orbitals", "pg", "det2")})
        self.logpsi = jax.jit(lambda v, x: m.apply(v, x).real)
        self.tmpl = m.init(jax.random.key(0), jnp.zeros((1, 2 * N), jnp.int8).at[:, :ne].set(1).at[:, N:N + ne].set(1))
        e = geometry(self.L)["edges"]; self.edges = np.concatenate([e, e + N]); self.disp = _disp(self.L)
        self.reset_stats()

    def reset_stats(self): self.corr, self.docc, self.n, self.acc, self.tot = np.zeros(self.N), 0.0, 0, 0, 0

    def refresh(self):
        from flax import serialization
        p = f"{self.run}/latest.msgpack"
        try:
            t = os.path.getmtime(p)
            if t == self.mtime: return
            b = serialization.msgpack_restore(open(p, "rb").read()); v = serialization.from_state_dict(self.tmpl, b["vars"])
        except (OSError, ValueError, KeyError): return           # being replaced right now: try again next time
        if self.vars is None: self.x = np.array(b["sigma"]).reshape(-1, 2 * self.N)[:NW].astype(np.int8)
        self.vars, self.mtime = v, t; self.lp = np.array(self.logpsi(v, self.x)); self.reset_stats()

    def step(self):
        """One valid hop proposal per walker. Returns walker 0's proposal for the animation."""
        a, b = self.edges.T; ok = self.x[:, a] != self.x[:, b]; w = np.arange(len(self.x))
        k = np.argmax(self.rng.random(ok.shape) * ok, 1); i, j = a[k], b[k]
        y = self.x.copy(); y[w, i], y[w, j] = self.x[w, j], self.x[w, i]
        lp = np.asarray(self.logpsi(self.vars, y)); corr = ok.sum(1) / (y[:, a] != y[:, b]).sum(1)
        take = self.rng.random(len(w)) < np.exp(np.clip(2 * (lp - self.lp), -80, 50)) * corr
        src, dst = (i[0], j[0]) if self.x[0, i[0]] else (j[0], i[0])
        self.x[take], self.lp[take] = y[take], lp[take]; self.acc += take.sum(); self.tot += len(w)
        return [int(src % self.N), int(dst % self.N), int(src // self.N), bool(take[0])]

    def measure(self):
        n = self.x.reshape(-1, 2, self.N).astype(float); s = (n[:, 0] - n[:, 1]) / 2; c = np.zeros(self.N)
        np.add.at(c, self.disp, np.einsum("wi,wj->ij", s, s) / len(s) / self.N); self.corr += c; self.docc += (n[:, 0] * n[:, 1]).mean(); self.n += 1

    def frame(self, move):
        return dict(type="walk", occ=self.x[0].tolist(), move=move, corr=(self.corr / max(self.n, 1)).round(4).tolist(),
                    docc=self.docc / max(self.n, 1), acc=self.acc / max(self.tot, 1), n=self.n * len(self.x), age=time.time() - self.mtime)


class Hub:
    def __init__(self, runs): self.runs, self.run, self.clients, self.gpu = runs, None, set(), {}

    def pick(self):
        """Switch to the run whose log changed last; True if it changed."""
        ok = [r for r in self.runs if os.path.exists(f"{r}/log.jsonl") and os.path.exists(f"{r}/config.json")]
        new = max(ok, key=lambda r: os.path.getmtime(f"{r}/log.jsonl")) if ok else None
        if new == self.run: return False
        self.run, self.rows, self.pos, self.buf, self.cfg = new, [], 0, "", json.load(open(f"{new}/config.json")); return True

    def init(self):
        c = self.cfg; st = list(zip(c["stages"], c["Us"], c["sr"])); plan = ([[st[0][0], st[0][1], "adam", c["adam"]]] if c["adam"] else []) + [[s, u, "sr", n] for s, u, n in st]
        return dict(type="init", L=c["L"], ne=c["ne"], plan=plan, exact=REFE.get(c["ne"], {}), docc=DOCC.get(c["ne"], {}), rows=self.rows)

    async def send(self, msg):
        s = json.dumps(msg)
        for ws in list(self.clients):
            try: await asyncio.wait_for(ws.send_str(s), 2)
            except Exception: self.clients.discard(ws)

    def tail(self):
        with open(f"{self.run}/log.jsonl") as f: f.seek(self.pos); self.buf += f.read(); self.pos = f.tell()
        *lines, self.buf = self.buf.split("\n"); new = [json.loads(l) for l in lines if l.strip()]
        keep = ("stage", "U", "kind", "step", "E", "var", "rhat", "acc", "dt", "rel", "wall", "D", "S2")
        new = [{k: r.get(k) for k in keep} for r in new]; self.rows += new; return new

    def status(self):
        return dict(type="status", gpu=self.gpu, silent=time.time() - os.path.getmtime(f"{self.run}/log.jsonl"))

    async def log_loop(self):
        while True:
            try:
                sw = self.pick(); new = self.tail() if self.run else []
                if sw: await self.send(self.init())
                elif new: await self.send(dict(type="rows", rows=new))
                p = await asyncio.create_subprocess_exec("nvidia-smi" if os.path.exists("/usr/bin/nvidia-smi") else "/usr/lib/wsl/lib/nvidia-smi",
                    "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits", stdout=subprocess.PIPE)
                v = (await p.communicate())[0].decode().split(","); self.gpu = dict(zip(("util", "temp", "power", "mem"), (float(q) for q in v)))
            except (OSError, ValueError) as e: print("log loop:", e, flush=True)
            if self.clients and self.run: await self.send(self.status())
            await asyncio.sleep(1.5)

    async def walk_loop(self):
        loop = asyncio.get_running_loop(); W, t = None, 0
        while True:
            if not self.clients or not self.run: await asyncio.sleep(0.5); continue          # no viewer open: no CPU use
            t0 = time.time()
            try:
                if W is None or W.run != self.run: W, t = await loop.run_in_executor(None, Walkers, self.run, self.cfg), 0
                if t % 20 == 0: await loop.run_in_executor(None, W.refresh)
                if W.vars is None: await asyncio.sleep(1); continue
                mv = await loop.run_in_executor(None, W.step); W.measure(); t += 1; await self.send(W.frame(mv))
            except Exception as e: print("walk loop:", repr(e), flush=True); await asyncio.sleep(1)
            await asyncio.sleep(max(0.02, 0.16 - (time.time() - t0)))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--runs", nargs="+", default=["runs/hubbard_6x6_hf", "runs/hubbard_6x6_hf2", "runs/hubbard_6x6_doped", "runs/hubbard_6x6_doped_c4v"] + [f"runs/c4v_{g}" for g in ("none", "M-", "M+", "A2", "B1")]); p.add_argument("--port", type=int, default=8765); a = p.parse_args()
    hub = Hub(a.runs); hosts = {f"http://localhost:{a.port}", f"http://127.0.0.1:{a.port}"}

    async def ws_handler(req):
        if req.headers.get("Origin") not in hosts: raise web.HTTPForbidden()       # only this page may connect
        ws = web.WebSocketResponse(heartbeat=20); await ws.prepare(req)
        if hub.run: await ws.send_str(json.dumps(hub.init())); await ws.send_str(json.dumps(hub.status()))
        hub.clients.add(ws)
        async for m in ws:
            if m.type == WSMsgType.ERROR: break
        hub.clients.discard(ws); return ws

    async def start(app): app["t"] = [asyncio.create_task(hub.log_loop()), asyncio.create_task(hub.walk_loop())]
    async def page(_): return web.FileResponse(f"{HERE}/viewer_6x6.html", headers={"Cache-Control": "no-store"})
    async def page3d(_): return web.FileResponse(f"{HERE}/viewer_3d.html", headers={"Cache-Control": "no-store"})
    app = web.Application(); app.router.add_get("/", page); app.router.add_get("/3d", page3d); app.router.add_get("/ws", ws_handler); app.on_startup.append(start)
    print(f"viewer on http://localhost:{a.port}", flush=True); web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
