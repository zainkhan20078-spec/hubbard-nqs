"""Backflow + Jastrow neural quantum states for the LxL PBC Hubbard model (6x6 production, 4x4 for validation).

Both variants use one translation-equivariant CNN and the same 72-element group (36 translations x spin swap):

* orbitals="free"  : the 4x4 design. Arbitrary orbitals, projected by an explicit sum over the group:
                     36 x 2 x n_det determinants per configuration (one CNN pass serves all translations).
* orbitals="bloch" : the projection is solved analytically instead of summed. Orbitals are Bloch functions
                     phi_{k,tau}(r,s) = R[s,tau] sum_a h_a(r,s;n) (A_ka + tau eta(r) B_ka) e^{ikr},  eta = (-1)^(x+y),
                     so a translation multiplies every determinant by a constant (even shifts) or maps it to its
                     spin-swapped partner (odd shifts). The sum over 72 operations collapses to 2 x n_det determinants.

Open shell: 6x6 at (18,18) has 5+5 electrons in 10 zero-energy orbitals, (16,16) has 3+3. The reference puts
tau=+ on sublattice A and tau=- on B (exact lowest state at first order in U) and removes S>0 by rotating the
spins: spin S is weighted by P_S(cos beta), odd S drop out by spin swap. (18,18) contains S=0..5, so one magic
angle (4x4 recipe) leaves S=4; two determinants at the Gauss-Legendre angles cos b = 0, sqrt(3/5) with weights
4/9, 5/9 give exactly S=0. (16,16) contains S<=3, where cos b = 1/sqrt(3) alone is exact. See shell_analysis_6x6.py.
"""
from functools import lru_cache
import numpy as np
import gentle
import jax, jax.numpy as jnp
import flax.linen as nn
import netket as nk
from netket.utils import struct
from netket.sampler.rules import MetropolisRule, FermionHopRule, MultipleRules
from model import safe_slogdet                       # verified in phase 1 (finite value and gradient at psi = 0)


@lru_cache(None)
def geometry(L):
    XY = np.array([(x, y) for x in range(L) for y in range(L)]); x, y = XY.T
    site = lambda a, b: (a % L) * L + b % L
    trans = np.array([site(x + a, y + b) for a in range(L) for b in range(L)])
    nbr = np.stack([site(x + a, y + b) for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)
    edges = np.array(sorted({tuple(sorted((int(i), int(site(*(XY[i] + d)))))) for i in range(L * L) for d in ((1, 0), (0, 1))}))
    # C4v about site 0: (permutation, class) with characters of the 1d irreps
    ops = [((1, 0, 0, 1), "E"), ((-1, 0, 0, -1), "C2"), ((0, -1, 1, 0), "C4"), ((0, 1, -1, 0), "C4"),
           ((1, 0, 0, -1), "sv"), ((-1, 0, 0, 1), "sv"), ((0, 1, 1, 0), "sd"), ((0, -1, -1, 0), "sd")]
    chi = {"A1": dict(E=1, C2=1, C4=1, sv=1, sd=1), "A2": dict(E=1, C2=1, C4=1, sv=-1, sd=-1),
           "B1": dict(E=1, C2=1, C4=-1, sv=1, sd=-1), "B2": dict(E=1, C2=1, C4=-1, sv=-1, sd=1)}
    pg = np.array([site(m[0] * x + m[1] * y, m[2] * x + m[3] * y) for m, _ in ops])
    return dict(XY=XY, eta=(-1.0) ** (x + y), trans=trans, nbr=nbr, edges=edges, pg=pg, pg_class=[c for _, c in ops],
                chi={k: np.array([v[c] for _, c in ops], float) for k, v in chi.items()})


@lru_cache(None)
def bloch_table(L, ne, shell_pair=0):
    """Real Bloch orbitals for `ne` electrons per spin.
    Returns (G, kidx, is_shell): G[f, o, tau, r], f = {1, J} x {1, tau eta}; J is the partner function
    (cos -> sin, sin -> -cos) that carries the imaginary part of a k-dependent coefficient."""
    XY, eta = geometry(L)["XY"], geometry(L)["eta"]; q = 2 * np.pi / L
    ks = [(a, b) for a in range(L) for b in range(L)]; eps = {k: -2 * (np.cos(q * k[0]) + np.cos(q * k[1])) for k in ks}
    neg, add = (lambda k: (-k[0] % L, -k[1] % L)), (lambda k: ((k[0] + L // 2) % L, (k[1] + L // 2) % L))
    orb, kidx, shell = [], [], []                       # orb: list of (g_plus, g_minus, j_plus, j_minus)
    def push(k, is_shell):
        c, s = np.cos(q * XY @ np.array(k)), np.sin(q * XY @ np.array(k)); z = 0 * c; n = kidx[-1] + 1 if kidx else 0
        if neg(k) == k: orb.append((c, c, z, z)); kidx.append(n); shell.append(is_shell)
        elif is_shell and neg(k) == add(k):             # only for L = 4 (k = pi/2, pi/2): cos lives on A, sin on B
            orb.append((c * 2 ** .5, s * 2 ** .5, z, z)); kidx.append(n); shell.append(is_shell)
        else:
            orb.extend([(c * 2 ** .5, c * 2 ** .5, s * 2 ** .5, s * 2 ** .5), (s * 2 ** .5, s * 2 ** .5, -c * 2 ** .5, -c * 2 ** .5)])
            kidx.extend([n, n]); shell.extend([is_shell] * 2)
    seen = set()
    for k in sorted(ks, key=lambda k: (round(eps[k], 9), k)):
        if eps[k] < -1e-9 and k not in seen: push(k, False); seen |= {k, neg(k)}
    need = ne - len(orb); assert need >= 0, "filling below the closed shell"
    singles, pairs = [], []; seen = set()
    for k in ks:
        if abs(eps[k]) > 1e-9 or k in seen: continue
        seen |= {k, neg(k), add(k), add(neg(k))}
        (singles if neg(k) in (k, add(k)) else pairs).append(k)
    pairs = pairs[shell_pair:] + pairs[:shell_pair]; singles = singles[shell_pair if ne * 2 < L * L and not pairs else 0:] + singles[:0]
    pick = []
    for k in ([singles[0]] if need % 2 else []) + pairs + singles[need % 2:]:
        w = 1 if neg(k) in (k, add(k)) else 2
        if sum(1 if neg(p) in (p, add(p)) else 2 for p in pick) + w <= need: pick.append(k)
    for k in pick: push(k, True)
    assert len(orb) == ne, (len(orb), ne)
    g = np.array(orb).reshape(ne, 2, 2, L * L).transpose(1, 0, 2, 3)          # (I/J, o, tau, r)
    te = np.array([1.0, -1.0])[:, None] * eta
    return np.concatenate([g, g * te]), np.array(kidx), np.array(shell)


def reference_angles(L, ne, n_det):
    """cos(beta) and weight of each determinant. Two-angle rule whenever S >= 4 is present in the shell."""
    _, _, sh = bloch_table(L, ne); m = int(sh.sum())
    if m >= 4: return (np.array([0.0, 0.6 ** .5] + [0.0] * n_det)[:n_det], np.array([4 / 9, 5 / 9] + [0.0] * n_det)[:n_det])
    return np.full(n_det, 3 ** -.5), np.array([1.0] + [0.0] * (n_det - 1))


class CircConv(nn.Module):
    """3x3 periodic convolution on (..., N, F_in) as gather + dense."""
    L: int
    features: int
    dtype: type = jnp.float32

    @nn.compact
    def __call__(self, h):
        z = h[..., geometry(self.L)["nbr"], :].reshape(*h.shape[:-1], 9 * h.shape[-1])
        return nn.Dense(self.features, param_dtype=self.dtype, dtype=self.dtype)(z)


class HubbardNQS(nn.Module):
    L: int = 6
    ne: int = 18
    features: int = 32
    blocks: int = 2
    n_det: int = 2
    orbitals: str = "bloch"          # "bloch" | "free"
    pg: str = "none"                 # "none" | "A1" | "A2" | "B1" | "B2": additional C4v projection (x8 cost) | "M+" | "M-": axis mirror only (x2)
    det2: float = 0.0                # open doped shell: initial weight of determinant 2 (other diagonal pair)
    dtype: type = jnp.float32

    def setup(self):
        kw = dict(param_dtype=self.dtype, dtype=self.dtype); F, K, N = self.features, self.n_det, self.L ** 2
        self.embed = CircConv(self.L, F, self.dtype)
        self.convs = [(CircConv(self.L, F, self.dtype), CircConv(self.L, F, self.dtype)) for _ in range(self.blocks)]
        self.norms = [nn.LayerNorm(**kw) for _ in range(self.blocks + 1)]
        self.jas_hidden, self.jas_out = nn.Dense(F, **kw), nn.Dense(1, use_bias=False, kernel_init=nn.initializers.zeros, **kw)
        self.v_pair = self.param("v_pair", nn.initializers.zeros, (2, N), self.dtype)        # charge and spin pair Jastrow
        cb, wd = reference_angles(self.L, self.ne, K); rot = np.stack([np.sqrt((1 + cb) / 2), np.sqrt((1 - cb) / 2)], 1)   # (K, same/opp)
        tabs = [bloch_table(self.L, self.ne, shell_pair=(k % 2 if self.det2 else 0)) for k in range(K)]
        self.G = np.stack([t[0] for t in tabs])                                             # (K,4,o,tau,r)
        self.kidx = np.stack([t[1] for t in tabs]); nk_ = int(self.kidx.max()) + 1
        if self.det2: wd = np.array([1.0, self.det2] + [0.0] * K)[:K]
        amp = np.zeros((K, 2, 4, nk_))                                                      # reference coefficients
        for k, (_, ki, sh) in enumerate(tabs):
            for o in range(self.ne): amp[k, :, [0, 2], ki[o]] = (np.array([[1, 1]]) / 2 ** .5 if sh[o] else np.array([[1.0, 0.0]])).T * rot[k]
        noise = 0.0 if (cb[0] != cb[-1] or self.det2) else 0.05                             # split identical determinants
        if self.orbitals == "bloch":
            self.C = self.param("C", lambda key, s, d: jnp.asarray(amp, d) + (noise * jax.random.normal(key, s, d)).at[0].set(0.0), (K, 2, 4, nk_), self.dtype)
            self.W = self.param("W", nn.initializers.zeros, (K, 2, 4, nk_, F), self.dtype)
        else:
            self.M = self.param("M", lambda key, s, d: jnp.asarray(self.assemble(amp), d) + (noise * jax.random.normal(key, s, d)).at[0].set(0.0), (K, 2, N, 2 * self.ne), self.dtype)
            self.W = self.param("W", nn.initializers.zeros, (K, 2, 2 * self.ne, F), self.dtype)
        self.det_w = self.param("det_w", lambda k, s, d: jnp.asarray(wd, d), (K,), self.dtype)

    # sign pattern of a spin rotation: rows s, columns tau; same-spin +, (dn,+) +, (up,-) -
    SGN = np.array([[1.0, -1.0], [1.0, 1.0]]); SAME = np.array([[0, 1], [1, 0]])

    def assemble(self, amp):
        """Bare spin-orbitals (K, spin, site, orbital) from Bloch coefficients (used by the 'free' variant)."""
        out = np.zeros((self.n_det, 2, self.L ** 2, 2 * self.ne))
        for k in range(self.n_det):
            for s in (0, 1):
                for t in (0, 1):
                    out[k, s, :, t * self.ne:(t + 1) * self.ne] = self.SGN[s, t] * np.einsum("fo,for->ro", amp[k, self.SAME[s, t]][:, self.kidx[k]], self.G[k][:, :, t])
        return out

    def trunk(self, own, other):
        a, b = own - 0.5, other - 0.5
        h = self.embed(jnp.stack([a, b, 4 * a * b], -1).astype(self.dtype))
        for (c1, c2), ln in zip(self.convs, self.norms): h = h + c2(nn.gelu(c1(nn.gelu(ln(h)))))
        return self.norms[-1](h)

    def __call__(self, x):
        g = geometry(self.L); L, N, ne, K = self.L, self.L ** 2, self.ne, self.n_det
        shape = x.shape[:-1]; occ = x.reshape(-1, 2, N).astype(jnp.int32); B = occ.shape[0]
        # Rows are labelled electrons in NetKet's Jordan-Wigner order and are never re-sorted after a symmetry
        # operation, so fermionic signs come out automatically (block swap: ne^2 transpositions, cancels for S=0).
        pos = jnp.argsort(1 - occ, axis=-1, stable=True)[..., :ne]                                # (B,2,ne)
        chi = np.ones(1)
        if self.pg != "none":
            # "M+" / "M-": only {identity, axis mirror}. Enough when the state already has the C2 and diagonal-mirror symmetry
            # (doped runs: weight ~1/2 A2 + ~1/2 B1); M+ keeps B1, M- keeps A2, at x2 instead of x8 cost.
            ops = [0, 4] if self.pg[0] == "M" else list(range(8)); chi = np.array([1.0, {"+": 1.0, "-": -1.0}[self.pg[1]]]) if self.pg[0] == "M" else g["chi"][self.pg]
            P = jnp.asarray(g["pg"][ops]); inv = jnp.asarray(np.argsort(g["pg"][ops], 1))
            occ = occ[:, :, inv].transpose(2, 0, 1, 3).reshape(-1, 2, N); pos = P[:, pos].reshape(-1, 2, ne)
        R = occ.shape[0]
        ho = self.trunk(jnp.concatenate([occ[:, 0], occ[:, 1]]), jnp.concatenate([occ[:, 1], occ[:, 0]]))   # (own, other) for both spins
        jas = self.jas_out(nn.gelu(self.jas_hidden(ho))).sum((-2, -1)).reshape(2, R).sum(0)
        disp = _disp(L)
        n_, s_ = (occ[:, 0] + occ[:, 1] - 1).astype(self.dtype), (occ[:, 0] - occ[:, 1]).astype(self.dtype)
        jas = jas + jnp.einsum("bi,ij,bj->b", n_, self.v_pair[0][disp], n_) / 2 + jnp.einsum("bi,ij,bj->b", s_, self.v_pair[1][disp], s_) / 2
        h = ho.reshape(2, R, N, -1).swapaxes(0, 1)                                                          # (R, spin, N, F)
        he = jnp.take_along_axis(h, pos[..., None], 2)                                                      # (R, spin, e, F)
        # spin-swapped copy: the electrons at pos[:,1] become the "up" rows, with their own features
        pos2, he2 = jnp.concatenate([pos, pos[:, ::-1]]), jnp.concatenate([he, he[:, ::-1]])                # (2R, ...)
        if self.orbitals == "bloch":
            co = self.C + jnp.einsum("kcfmF,bseF->bsekcfm", self.W, he2)                                   # (2R,s,e,K,same/opp,4,nk)
            phi = []
            for k in range(K):
                Gk = jnp.asarray(self.G[k], self.dtype).transpose(3, 2, 0, 1)[pos2]                         # (2R,s,e,tau,4,o)
                ck = co[:, :, :, k][..., self.kidx[k]]                                                      # (2R,s,e,c,4,o)
                rows = [jnp.concatenate([self.SGN[s, t] * (ck[:, s, :, self.SAME[s, t]] * Gk[:, s, :, t]).sum(-2) for t in (0, 1)], -1) for s in (0, 1)]
                phi.append(jnp.concatenate(rows, 1))
            phi = jnp.stack(phi, 1)[None]; nT = 1                                                           # (1,2R,K,2ne,2ne)
        else:
            T = jnp.asarray(g["trans"]); nT = N
            bf = jnp.einsum("bseF,ksoF->bkseo", he2, self.W)
            bare = self.M[:, jnp.arange(2)[:, None], T[:, pos2]]                                            # (K,T,2R,2,ne,2ne)
            phi = (jnp.moveaxis(bare, 0, 2) + bf).reshape(nT, 2 * R, K, 2 * ne, 2 * ne)
        s, la = safe_slogdet(phi)                                                                            # (T,2R,K)
        la = la + jnp.tile(jas, 2)[:, None]
        s, la = (a.reshape(nT * 2, -1, B, K) for a in (s, la))                                              # (T*flip, pg, B, K)
        lmax = jax.lax.stop_gradient(la.max((0, 1, 3)))
        w = self.det_w * jnp.asarray(chi, self.dtype)[:, None, None]
        amp = (w * s * jnp.exp(la - lmax[:, None])).sum((0, 1, 3)) / (nT * 2 * len(chi))
        return (jnp.log(jnp.abs(amp) + 1e-30) + lmax + 1j * jnp.pi * (amp < 0)).reshape(shape)


@lru_cache(None)
def _disp(L):
    XY = geometry(L)["XY"]; d = (XY[None] - XY[:, None]) % L
    return d[..., 0] * L + d[..., 1]


# ---- Hamiltonian ------------------------------------------------------------------------------------------
def make_system(L, ne, U, t=1.0):
    g = nk.graph.Hypercube(length=L, n_dim=2, pbc=True)
    hi = nk.hilbert.SpinOrbitalFermions(L * L, s=1 / 2, n_fermions_per_spin=(ne, ne))
    return g, hi, nk.operator.FermiHubbardJax(hi, graph=g, t=t, U=U)


class LocalEnergy:
    """E_loc(x) = U D(x) - t sum' psi(x')/psi(x), evaluating only hops that exist.

    NetKet pads every sample to the maximum number of hops, about half of which are empty here. We list the
    valid (sample, hop) pairs first and run the network on that dense list in chunks."""
    def __init__(self, L, apply, chunk=512):
        N, e = L * L, geometry(L)["edges"]
        d = np.concatenate([e, e[:, ::-1]]); self.src = np.concatenate([d[:, 0], d[:, 0] + N]); self.dst = np.concatenate([d[:, 1], d[:, 1] + N])
        self.N, self.apply, self.chunk = N, apply, chunk
        src, dst = jnp.asarray(self.src), jnp.asarray(self.dst)
        self._valid = jax.jit(lambda x: (x[:, src] == 1) & (x[:, dst] == 0))
        def run(p, x, lp0, b, h):                                    # b, h: (n_chunks, chunk)
            def one(bh):
                b, h = bh; y = x[b]; i, j = src[h], dst[h]; r = jnp.arange(len(b))
                cs = jnp.cumsum(y, 1); lo, hi = jnp.minimum(i, j), jnp.maximum(i, j)
                between = cs[r, hi] - y[r, hi] - cs[r, lo]          # occupied modes strictly between (same spin block)
                y = y.at[r, i].set(0).at[r, j].set(1)
                return -jnp.exp(apply(p, y) - lp0[b]).real * (1 - 2 * (between % 2))
            return jax.lax.map(one, (b, h))
        self._run = gentle.pieces('hops', jax.jit(run), 3)
        self._amp = gentle.pieces('amp', jax.jit(lambda p, x: jax.lax.map(lambda y: apply(p, y), x)), 1)

    def logpsi(self, p, x):
        n = len(x); c = self.chunk; pad = (-n) % c
        return self._amp(p, jnp.concatenate([x, x[:1].repeat(pad, 0)]).reshape(-1, c, x.shape[-1])).reshape(-1)[:n]

    def __call__(self, p, x, U, block=128):
        """x: (n, 2N) -> (E_loc, kinetic part, double occupancy per sample)."""
        x = jnp.asarray(x).astype(jnp.int32); n = len(x); lp0 = self.logpsi(p, x)
        b, h = np.nonzero(np.asarray(self._valid(x))); m = len(b); c = self.chunk
        tot = int(np.ceil(m / (c * block)) * c * block) if m > c * block else int(np.ceil(m / (16 * c)) * 16 * c)
        bp, hp = np.zeros(tot, np.int32), np.zeros(tot, np.int32); bp[:m], hp[:m] = b, h
        step = c * block if m > c * block else tot
        r = np.concatenate([np.asarray(self._run(p, x, lp0, bp[i:i + step].reshape(-1, c), hp[i:i + step].reshape(-1, c))).ravel() for i in range(0, tot, step)])[:m]
        kin = np.bincount(b, r.astype(np.float64), n); D = np.asarray((x[:, :self.N] * x[:, self.N:]).sum(1)).astype(np.float64)
        return kin + U * D, kin, D

    def spin2(self, p, x, block=128):
        """Local estimator of the total spin, S^2(x) = #(down-only sites) + sum_{i up-only, j down-only} <x'|S-_i S+_j|x> psi(x')/psi(x).
        It is exactly zero, configuration by configuration, for a singlet; used as an optional penalty and as a diagnostic."""
        N = self.N; x = jnp.asarray(x).astype(jnp.int32); n = len(x); lp0 = self.logpsi(p, x); X = np.asarray(x, bool); u, d = X[:, :N] & ~X[:, N:], X[:, N:] & ~X[:, :N]
        if not hasattr(self, "_run2"):
            def run(p, x, lp0, b, i, j):
                def one(c):
                    b, i, j = c; y = x[b]; r = jnp.arange(len(b)); cs = jnp.cumsum(y, 1); lo, hi = jnp.minimum(i, j), jnp.maximum(i, j)
                    btw = sum(cs[r, hi + o] - y[r, hi + o] - cs[r, lo + o] for o in (0, N))
                    y = y.at[r, i].set(0).at[r, j].set(1).at[r, j + N].set(0).at[r, i + N].set(1)
                    return -jnp.exp(self.apply(p, y) - lp0[b]).real * (1 - 2 * (btw % 2))
                return jax.lax.map(one, (b, i, j))
            self._run2 = gentle.pieces('spin2', jax.jit(run), 3)
        q = np.nonzero(u[:, :, None] & d[:, None, :]); m = len(q[0]); step = self.chunk * block; tot = -(-m // step) * step; z = [np.zeros(tot, np.int32) for _ in q]
        for a, c in zip(z, q): a[:m] = c
        r = np.concatenate([np.asarray(self._run2(p, x, lp0, *(a[k:k + step].reshape(-1, self.chunk) for a in z))).ravel() for k in range(0, tot, step)])[:m]
        return d.sum(1) + np.bincount(q[0], r.astype(np.float64), n)


# ---- sampling ----------------------------------------------------------------------------------------------
@struct.dataclass
class SiteSwapRule(MetropolisRule):
    """Swap the contents of two neighbouring sites that differ (spin exchange, pair and carrier hopping)."""
    edges: jax.Array
    def __init__(self, graph): self.edges = jnp.asarray(np.array(graph.edges()))
    def transition(self, sampler, machine, parameters, state, key, s):
        N = s.shape[-1] // 2; i, j = self.edges[:, 0], self.edges[:, 1]
        valid = lambda z: (z[..., i] != z[..., j]) | (z[..., i + N] != z[..., j + N])
        ok = valid(s); e = jax.random.categorical(key, jnp.where(ok, 0.0, -jnp.inf), axis=-1)
        a, c, b = i[e], j[e], jnp.arange(s.shape[0])
        sp = s.at[b, a].set(s[b, c]).at[b, c].set(s[b, a]); sp = sp.at[b, a + N].set(s[b, c + N]).at[b, c + N].set(s[b, a + N])
        return sp, jnp.log(ok.sum(-1)) - jnp.log(valid(sp).sum(-1))


def make_sampler(hi, g, n_chains, sweep, p_swap):
    hop = FermionHopRule(hi, graph=g)
    rule = hop if p_swap == 0 else MultipleRules([hop, SiteSwapRule(g)], [1 - p_swap, p_swap])
    return nk.sampler.MetropolisSampler(hi, rule, n_chains=n_chains, sweep_size=sweep, dtype=jnp.int8)


def n_params(tree): return sum(int(np.prod(p.shape)) for p in jax.tree.leaves(tree))
