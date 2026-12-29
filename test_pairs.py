"""CPU tests of pair_stripe.py on a trained 4x4 cylinder state."""
import shutil, os, eval_stripe, pair_stripe, numpy as np, json, glob, sys
from eval_stripe import *
eval_stripe.vram_gib = pair_stripe.vram_gib = lambda: 0.0
src, dst = "runs/abl_fast_gen", "runs/_test_pairs"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
for f in ("config.json", "stageC_sr.msgpack", "stageC_sr.json"): shutil.copy(f"{src}/{f}", dst)
T = Trainer(load_run(dst)); T.load("stageC_sr"); T.build(8.0, n_chains=64, seed=5, burn=60); T.vs.n_samples = 256
print("sampling done", flush=True); x = np.asarray(T.vs.sample()).transpose(1, 0, 2).reshape(-1, 2 * T.N).astype(np.int8)
Gm, P, C, Ce, jk, touch = off_diagonal(T, x, bins=4); G2, P2 = pair_stripe.raw(T, x, bins=4)
print("off_diagonal done", flush=True); g = geometry(*T.geo); e = g["edges"]; vert = g["XY"][e[:, 0], 0] == g["XY"][e[:, 1], 0]; Ps = pair_stripe.symmetrise(P2, vert); vv = vert[:, None] & vert[None]; vh = vert[:, None] != vert[None]
print("rung-rung max diff (must be ~0): %.2e of %.2e" % (abs((Ps - P)[:, vv]).max(), abs(P[:, vv]).max())); assert abs((Ps - P)[:, vv]).max() < 1e-5
print("one-body max diff: %.2e" % abs((G2 + G2.transpose(0, 1, 3, 2)).mean(0) / 2 - Gm).max()); assert abs((G2 + G2.transpose(0, 1, 3, 2)).mean(0) / 2 - Gm).max() < 1e-5
print("rung-leg mean: old %.5f new %.5f (different estimators, same configurations)" % (P[:, vh].mean(), Ps[:, vh].mean()))
pair_stripe.main(["--runs", dst, "runs/_missing", "--hours", "0.0001", "--n", "128", "--chains", "64"]); n1 = len(glob.glob(dst + "/pairs_*.npz"))
pair_stripe.main(["--runs", dst, "--hours", "0.02", "--n", "128", "--chains", "64"]); f = sorted(glob.glob(dst + "/pairs_*.npz")); print("batches", n1, "->", len(f)); assert len(f) > n1 >= 1
P0, P1 = (np.load(k)["P"] for k in f[:2]); assert abs(P0 - P1).max() > 0; r = json.load(open(dst + "/pair_more.json")); print(json.dumps(r["pair"])[:900]); print("old 4096:", json.dumps(list(json.load(open(src + "/eval.json"))["final"].values())[-1]["pair"])[:900])
print("PAIR TEST PASSED")
