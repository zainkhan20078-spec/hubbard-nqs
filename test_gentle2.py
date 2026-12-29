"""Where does the largest difference come from? Same samples: old numbers (chunk 512) against this mode's; outliers and the old code path with chunk 256."""
import sys
from train_stripe import *
d = "runs/test_gentle_old"; a = parser().parse_args([]); a.__dict__.update(json.load(open(f"{d}/config.json"))); a.out = d; T = Trainer(a); T.cfg["chunk"] = int(sys.argv[1]); T.build(8.0)
x = np.load("runs/test_gentle_x.npy"); z = np.load("runs/test_gentle_old.npz"); e = T.vs._le(T.vs.variables, x, 8.0)[0]; s2 = T.vs._le.spin2(T.vs.variables, x)
de, dev = np.abs(e - z["e"]), np.abs(z["e"] - np.median(z["e"])); o = np.argsort(-de)[:4]
print(f"rest {gentle.REST} chunk {T.cfg['chunk']}: |dE| median {np.median(de):.1e} 99% {np.quantile(de, .99):.1e} max {de.max():.1e}; |dS2| median {np.median(np.abs(s2 - z['s2'])):.1e} max {np.abs(s2 - z['s2']).max():.1e}; largest dE at", [(int(i), round(float(de[i]), 4), round(float(z['e'][i]), 2)) for i in o], flush=True)
np.save(f"runs/test_gentle_e_{gentle.REST:g}_{T.cfg['chunk']}.npy", e)
