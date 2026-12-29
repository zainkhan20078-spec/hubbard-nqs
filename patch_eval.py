s=open('eval_new.py').read()
def rep(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
rep('n_chains=1024, seed=4242, n_pair=4096):','n_chains=1024, seed=4242, n_pair=4096, batch=65536, part=None):')
rep('T.a.spin_pen_saved = T.a.spin_pen; T.build(U, n_chains=n_chains, seed=seed, burn=60); E, K, D, X = [], [], [], []; left = n\n',
'''T.a.spin_pen_saved = T.a.spin_pen; E, K, D, X = [], [], [], []; left = n
    while part and os.path.exists(f"{part}.{len(E)}.npz"):                          # batches saved before an interruption
        with np.load(f"{part}.{len(E)}.npz") as z: [v.append(z[k]) for v, k in zip((E, K, D, X), "EKDX")]
        left -= E[-1].size
    if E: print(f"resuming measurement: {n - left} of {n} samples already done", flush=True)
    r["restarts_at"] = [] if not E else [n - left]; T.build(U, n_chains=n_chains, seed=seed + 1000 * len(E), burn=60)   # fresh independent chains for the rest
''')
rep('T.vs.n_samples = min(left, 65536)','T.vs.n_samples = min(left, batch)')
rep('left -= T.vs.n_samples\n','''left -= T.vs.n_samples
        if part: np.savez(f"{part}.tmp.npz", E=E[-1], K=K[-1], D=D[-1], X=X[-1]); os.replace(f"{part}.tmp.npz", f"{part}.{len(E) - 1}.npz")
''')
rep('E, K, D = (np.concatenate(v, 1) for v in (E, K, D)); z','E, K, D = (np.concatenate(v, 1) for v in (E, K, D)); C = len(E); z')
rep('T = Trainer(a); T.load(nm); r = measure(T, U, b.n_final if full else b.n_snap, full);',
'''nn = b.n_final if full else b.n_snap; h = hashlib.sha1(open(f"{b.run}/{nm}.msgpack", "rb").read()).hexdigest()[:8]; part = f"{b.run}/part_{nm}_{nn}_{h}"   # tied to these exact weights
            T = Trainer(a); T.load(nm); r = measure(T, U, nn, full, part=part);''')
rep('tab[key] = r; json.dump(R, open(fn, "w"))\n','''tab[key] = r; json.dump(R, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn); [os.remove(f) for f in glob.glob(f"{part}.*npz")]
''')
rep('import argparse, glob','import argparse, glob, hashlib')
rep('finished entries in eval.json are kept."""','finished entries in eval.json are kept, and a running measurement is saved after every 65536 samples."""')
open('eval_new.py','w').write(s)
