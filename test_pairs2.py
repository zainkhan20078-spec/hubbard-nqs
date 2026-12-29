"""Restart part of test_pairs.py: continue after the batch it left behind."""
import eval_stripe, pair_stripe, numpy as np, json, glob
eval_stripe.vram_gib = pair_stripe.vram_gib = lambda: 0.0
dst = "runs/_test_pairs"; f0 = sorted(glob.glob(dst + "/pairs_*.npz")); s = sum(float(np.load(f)["sec"]) for f in f0); print("before", len(f0), "sec", s, flush=True); assert len(f0) == 1
pair_stripe.main(["--runs", dst, "--hours", str((s + 5) / 3600), "--n", "128", "--chains", "64"]); f = sorted(glob.glob(dst + "/pairs_*.npz")); print("after", len(f)); assert len(f) == 2
P0, P1 = (np.load(k)["P"] for k in f); assert abs(P0 - P1).max() > 0; r = json.load(open(dst + "/pair_more.json")); assert r["pair_samples"] == 256 and r["batches"] == 2; print(json.dumps(r["pair"])[:500]); print("RESTART TEST PASSED")
