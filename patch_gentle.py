def sub(f, pairs):
    s = open(f, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (f, s.count(a), a); s = s.replace(a, b)
    open(f, "w", encoding="utf-8", newline="\n").write(s)
sub("model_6x6.py", [
 ("        self._run = jax.jit(run)\n", "        self._run = gentle.pieces('hops', jax.jit(run), 3)\n"),
 ("        self._amp = jax.jit(lambda p, x: jax.lax.map(lambda y: apply(p, y), x))\n", "        self._amp = gentle.pieces('amp', jax.jit(lambda p, x: jax.lax.map(lambda y: apply(p, y), x)), 1)\n"),
 ("            self._run2 = jax.jit(run)\n", "            self._run2 = gentle.pieces('spin2', jax.jit(run), 3)\n"),
])
s = open("model_6x6.py", encoding="utf-8").read(); i = s.index("import jax"); s = s[:i] + "import gentle\n" + s[i:]; open("model_6x6.py", "w", encoding="utf-8", newline="\n").write(s)
sub("train_stripe.py", [
 ("from model_stripe import StripeNQS,", "import gentle\nfrom model_stripe import StripeNQS,"),
 ("    def build(self, U, n_chains=None, seed=None, burn=30):\n", "    def build(self, U, n_chains=None, seed=None, burn=30):\n        if gentle.REST: self.cfg[\"chunk\"] = min(self.cfg[\"chunk\"], gentle.CHUNK)\n"),
 ("        self.vs.sample(n_discard_per_chain=burn)\n", "        object.__setattr__(self.vs, \"sample\", gentle.paced(\"sample\", self.vs.sample)) if gentle.REST else None\n        self.vs.sample(n_discard_per_chain=burn)\n"),
 ("            grad = jax.jit(grad)\n", "            grad = gentle.paced(\"grad\", jax.jit(grad))\n"),
])
sub("eval_stripe.py", [("        s.run = jax.jit(run)\n", "        s.run = gentle.pieces('moves', jax.jit(run), 3)\n")])
