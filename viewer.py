"""Live browser viewer for a training run: http://localhost:8765  (WebSocket + Canvas).

    ./w.sh python viewer.py --run runs/main

Read-only and separate from training. It (1) tails log.jsonl and (2) runs a small Metropolis sampler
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
DOCC = {2.0: 0.16085, 4.0: 0.11513, 8.0: 0.05349}      # exact double occupancy per site (ed_symmetry.py)
NW = 32                                                # walkers


class Walkers:
    """Metropolis hops on |psi|^2 of the latest checkpoint; walker 0 is the one drawn."""
    def __init__(self, run, cfg):
        import jax, jax.numpy as jnp
        from model import BackflowNQS, XY
        self.run, self.mtime, self.vars, self.rng = run, 0, None, np.random.default_rng()
        m = BackflowNQS(features=cfg["features"], blocks=cfg["blocks"], n_det=cfg["n_det"], symmetry=cfg["symmetry"])
        self.logpsi = jax.jit(lambda v, x: m.apply(v, x).real)
        self.tmpl = m.init(jax.random.key(0), jnp.zeros((1, 32), jnp.int8).at[:, :8].set(1).at[:, 16:24].set(1))
        e = [(i, j) for i in range(16) for j in range(i + 1, 16)
             if sorted(min((a - b) % 4, (b - a) % 4) for a, b in zip(XY[i], XY[j])) == [0, 1]]
        self.edges = np.array(e + [(i + 16, j + 16) for i, j in e]); self.xy = XY
        self.disp = np.array([[((XY[j][0] - XY[i][0]) % 4) * 4 + (XY[j][1] - XY[i][1]) % 4 for j in range(16)] for i in range(16)])
        self.reset_stats()

    def reset_stats(self): self.corr, self.docc, self.n, self.acc, self.tot = np.zeros(16), 0.0, 0, 0, 0

    def refresh(self):
        from flax import serialization
        p = f"{self.run}/latest.msgpack"
        try:
            t = os.path.getmtime(p)
            if t == self.mtime: return
            b = serialization.msgpack_restore(open(p, "rb").read()); v = serialization.from_state_dict(self.tmpl, b["vars"])
        except (OSError, ValueError, KeyError): return           # being replaced right now: try again next time
        if self.vars is None: self.x = np.array(b["sigma"]).reshape(-1, 32)[:NW].astype(np.int8)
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
        return [int(src % 16), int(dst % 16), int(src // 16), bool(take[0])]

    def measure(self):
        n = self.x.reshape(-1, 2, 16).astype(float); s = (n[:, 0] - n[:, 1]) / 2; c = np.zeros(16)
        np.add.at(c, self.disp, np.einsum("wi,wj->ij", s, s) / len(s) / 16); self.corr += c; self.docc += (n[:, 0] * n[:, 1]).mean(); self.n += 1

    def frame(self, move):
        return dict(type="walk", occ=self.x[0].tolist(), move=move, corr=(self.corr / max(self.n, 1)).round(4).tolist(),
                    docc=self.docc / max(self.n, 1), acc=self.acc / max(self.tot, 1), n=self.n * len(self.x), age=time.time() - self.mtime)


class Hub:
    def __init__(self, run): self.run, self.clients, self.rows, self.pos, self.buf, self.gpu = run, set(), [], 0, "", {}

    async def send(self, msg):
        s = json.dumps(msg)
        for ws in list(self.clients):
            try: await asyncio.wait_for(ws.send_str(s), 2)
            except Exception: self.clients.discard(ws)

    def tail(self):
        with open(f"{self.run}/log.jsonl") as f: f.seek(self.pos); self.buf += f.read(); self.pos = f.tell()
        *lines, self.buf = self.buf.split("\n"); new = [json.loads(l) for l in lines if l.strip()]
        keep = ("stage", "U", "kind", "step", "E", "var", "rhat", "acc", "dt", "rel", "wall")
        new = [{k: r[k] for k in keep} for r in new]; self.rows += new; return new

    def status(self):
        rp = f"{self.run}/results.jsonl"; res = [json.loads(l) for l in open(rp)] if os.path.exists(rp) else []
        return dict(type="status", gpu=self.gpu, results=[{k: r[k] for k in ("stage", "U", "E", "err", "exact", "rel", "var", "rhat")} for r in res],
                    silent=time.time() - os.path.getmtime(f"{self.run}/log.jsonl"))

    async def log_loop(self):
        while True:
            try:
                new = self.tail()
                if new: await self.send(dict(type="rows", rows=new))
                p = await asyncio.create_subprocess_exec("nvidia-smi" if os.path.exists("/usr/bin/nvidia-smi") else "/usr/lib/wsl/lib/nvidia-smi",
                    "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits", stdout=subprocess.PIPE)
                v = (await p.communicate())[0].decode().split(","); self.gpu = dict(zip(("util", "temp", "power", "mem"), (float(q) for q in v)))
            except (OSError, ValueError) as e: print("log loop:", e, flush=True)
            if self.clients: await self.send(self.status())
            await asyncio.sleep(1.5)

    async def walk_loop(self, cfg):
        loop = asyncio.get_running_loop(); W = await loop.run_in_executor(None, Walkers, self.run, cfg); t = 0
        while True:
            if not self.clients: await asyncio.sleep(0.5); continue          # no viewer open: no CPU use
            t0 = time.time()
            try:
                if t % 20 == 0: await loop.run_in_executor(None, W.refresh)
                if W.vars is None: await asyncio.sleep(1); continue
                mv = await loop.run_in_executor(None, W.step); W.measure(); t += 1; await self.send(W.frame(mv))
            except Exception as e: print("walk loop:", repr(e), flush=True); await asyncio.sleep(1)
            await asyncio.sleep(max(0.02, 0.16 - (time.time() - t0)))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/main"); p.add_argument("--port", type=int, default=8765); a = p.parse_args()
    cfg = json.load(open(f"{a.run}/config.json")); exact = {k: v["E"] for k, v in json.load(open("exact_energies.json")).items()}
    hub = Hub(a.run); hosts = {f"http://localhost:{a.port}", f"http://127.0.0.1:{a.port}"}

    async def ws_handler(req):
        if req.headers.get("Origin") not in hosts: raise web.HTTPForbidden()       # only this page may connect
        ws = web.WebSocketResponse(heartbeat=20); await ws.prepare(req)
        plan = [["A", 2, "adam", cfg["adam"]]] + [[s, u, "sr", n] for s, u, n in zip("ABC", (2, 4, 8), cfg["sr"])]
        await ws.send_str(json.dumps(dict(type="init", plan=plan, exact=exact, docc=DOCC, rows=hub.rows))); await ws.send_str(json.dumps(hub.status()))
        hub.clients.add(ws)
        async for m in ws:
            if m.type == WSMsgType.ERROR: break
        hub.clients.discard(ws); return ws

    async def start(app): app["t"] = [asyncio.create_task(hub.log_loop()), asyncio.create_task(hub.walk_loop(cfg))]
    async def page(_): return web.FileResponse(f"{HERE}/viewer.html", headers={"Cache-Control": "no-store"})
    app = web.Application(); app.router.add_get("/", page); app.router.add_get("/ws", ws_handler); app.on_startup.append(start)
    print(f"viewer on http://localhost:{a.port}", flush=True); web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
