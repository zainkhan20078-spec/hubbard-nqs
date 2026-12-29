"""Gentle mode: same local energies and S^2 as before on the same samples; time and average power per training step. Works on a copy of the run."""
import os, sys, time, shutil, subprocess, threading, json
mode = sys.argv[1]
from train_stripe import *
src, dst = "runs/stripe_8x4_pbc", f"runs/test_gentle_{mode}"; os.makedirs(dst, exist_ok=True)
for f in ("latest.json", "latest.msgpack", "config.json"): shutil.copy(f"{src}/{f}", dst)
a = parser().parse_args([]); a.__dict__.update(json.load(open(f"{dst}/config.json"))); a.out = dst; T = Trainer(a); T.build(8.0)
f = "runs/test_gentle_x.npy"
if mode == "old": np.save(f, np.asarray(T.vs.samples).reshape(-1, 2 * T.N))
x = np.load(f); e = T.vs._le(T.vs.variables, x, 8.0)[0]; s2 = T.vs._le.spin2(T.vs.variables, x); g = f"runs/test_gentle_old.npz"
if mode == "old": np.savez(g, e=e, s2=s2)
else: z = np.load(g); print(f"max |dE_loc| {np.abs(e - z['e']).max():.2e} of {np.abs(z['e']).max():.1f}, mean diff {e.mean() - z['e'].mean():.2e}; max |dS2| {np.abs(s2 - z['s2']).max():.2e}, mean diff {s2.mean() - z['s2'].mean():.2e}", flush=True)
tx, st, step = T.make_step("sr", 600); step(st, 420); gentle.TIMES.clear(); gentle.SLEPT[0] = 0; log = []; go = [1]
def watch():
    while go: log.append([float(v) for v in subprocess.run(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")]); time.sleep(.2)
th = threading.Thread(target=watch); th.start(); t = time.time(); n = 4
for i in range(n): r = step(st, 421 + i)
t = time.time() - t; go.clear(); th.join(); p = np.array(log)
print(f"{mode}: chunk {T.cfg['chunk']} {t / n:.1f} s/step, power mean {p[:, 0].mean():.0f} W, 95% {np.quantile(p[:, 0], .95):.0f} W, max {p[:, 0].max():.0f} W, temp end {p[-1, 1]:.0f} C, util {p[:, 2].mean():.0f} %, clock {p[:, 3].mean():.0f} MHz; {gentle.report()}", flush=True)
