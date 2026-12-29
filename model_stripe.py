"""Free multi-determinant backflow + Jastrow states for Lx x Ly Hubbard ribbons (torus or open-x cylinder).

psi(n) = e^{J(n)} sum_{g} chi_g sum_k w_k det[phi_k,up(g r_i; n)] det[phi_k,dn(g r_j; n)]
phi_{k,s,o}(r; n) = M[k,s,r,o] (1 + W1[k,s,o].h_s(r;n)) + W0[k,s,o].h_s(r;n)        h: residual CNN features

* M is unrestricted (every site its own number); nothing forces a momentum or a uniform density.
* g runs over the Ly translations along y (character of total momentum ky = 0 or pi) x spin swap, optionally the
  x-reflection (needs its own CNN pass) and x-translations by multiples of `xstep` (torus only).
* the CNN is periodic in y; along x it is periodic (torus) or zero-padded (cylinder) and also sees the column index
  unless x-translations are summed.
* start: the U -> 0 singlet of shell_analysis_8x4.py as closed-shell determinants (each an exact singlet), or an
  unrestricted Hartree-Fock state with a chosen number of antiphase walls (to test for local minima).

IMPORTANT for reading results: with the spin swap in the group <S_z(r)> = 0 exactly, as in the true finite-size
singlet. Spin order is measured from correlations, or with an explicit edge pinning field (flip off).
"""
from functools import lru_cache
import numpy as np
import jax, jax.numpy as jnp
import flax.linen as nn
import netket as nk
from netket.sampler.rules import FermionHopRule, MultipleRules
from model import safe_slogdet as _slogdet_value
from model_6x6 import LocalEnergy as _LE, SiteSwapRule, n_params


@jax.custom_jvp
def safe_slogdet(a):
    """(sign, log|det|). The gradient takes determinant and inverse from ONE factorisation, so that det * inverse (the adjugate) is right
    even for exactly singular matrices. The symmetric start states contain such determinants; with two separate factorisations their
    gradients were NaN or off by a random factor."""
    return _slogdet_value(a)


@safe_slogdet.defjvp
def _slogdet_jvp(primals, tangents):
    (a,), (da,) = primals, tangents; n = a.shape[-1]
    lu, piv, perm = jax.lax.linalg.lu(a); d = jnp.diagonal(lu, axis1=-2, axis2=-1); tiny = jnp.asarray(1e-7, a.dtype)
    d2 = jnp.where(jnp.abs(d) < tiny, jnp.where(d < 0, -tiny, tiny), d); lu = lu + (d2 - d)[..., None] * jnp.eye(n, dtype=a.dtype)
    odd = (piv != jnp.arange(n, dtype=piv.dtype)).sum(-1) % 2; s = jnp.prod(jnp.sign(d2), -1) * (1 - 2 * odd).astype(a.dtype); la = jnp.log(jnp.abs(d2)).sum(-1)
    b = jax.nn.one_hot(perm, n, dtype=a.dtype)                                 # permutation matrix: a = P^T L U
    y = jax.lax.linalg.triangular_solve(lu, b, left_side=True, lower=True, unit_diagonal=True); inv = jax.lax.linalg.triangular_solve(lu, y, left_side=True, lower=False)
    inv = jnp.where(jnp.isfinite(inv).all((-2, -1))[..., None, None], inv, 0.0)    # overflow needs >= 5 vanishing pivots; there the adjugate is zero
    return (s, la), (jnp.zeros_like(s), jnp.einsum("...ij,...ji->...", inv, da))


@lru_cache(None)
def geometry(Lx, Ly, open_x):
    XY = np.array([(x, y) for x in range(Lx) for y in range(Ly)]); N = Lx * Ly; x, y = XY.T
    def site(a, b):                                                            # N = "outside" (zero padding)
        i = (a % Lx) * Ly + b % Ly; return np.where((a < 0) | (a >= Lx), N, i) if open_x else i
    nbr = np.stack([site(x + a, y + b) for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)
    edges = sorted({tuple(sorted((i, int(site(x[i] + a, y[i] + b))))) for i in range(N) for a, b in ((1, 0), (0, 1)) if site(x[i] + a, y[i] + b) < N})
    ty = np.array([x * Ly + (y + b) % Ly for b in range(Ly)]); tx = np.array([((x + a) % Lx) * Ly + y for a in range(Lx)])
    return dict(XY=XY, N=N, nbr=nbr, edges=np.array(edges), ty=ty, tx=tx, rx=(Lx - 1 - x) * Ly + y, eta=(-1.0) ** (x + y))


def hop_matrix(Lx, Ly, open_x):
    g = geometry(Lx, Ly, open_x); H = np.zeros((g["N"],) * 2); i, j = g["edges"].T; H[i, j] = H[j, i] = -1; return H


@lru_cache(None)
def shell_start(Lx, Ly, open_x, ne, ky):
    """Closed-shell determinants (orbitals (K,N,ne), weights) of the lowest U -> 0 singlet with total momentum (0, ky)."""
    H = hop_matrix(Lx, Ly, open_x); w, v = np.linalg.eigh(H); ef = w[ne - 1]; cl = v[:, w < ef - 1e-8]; S = v[:, abs(w - ef) < 1e-8]; m = ne - cl.shape[1]
    if m == S.shape[1]: return np.concatenate([cl, S], 1)[None], np.ones(1)
    key = f"{Lx}x{Ly}_{'cyl' if open_x else 'pbc'}"
    try: z = np.load("shell_8x4.npz"); sh, wt = z[key + "_shell"], z[key + "_weights"]
    except KeyError: sh, wt = S, np.ones(S.shape[1])
    if m != 1: return np.concatenate([cl, S[:, :m]], 1)[None], np.ones(1)      # only used by small test lattices
    g = geometry(Lx, Ly, open_x); P = np.zeros((g["N"],) * 2); P[g["ty"][1], np.arange(g["N"])] = 1     # does the y shift give the wanted sign?
    A = (sh * wt) @ sh.T; A2 = P @ A @ P.T
    if np.abs(A2 - (-1) ** (ky // 2 if ky else 0) * A).max() > 1e-8: wt = np.abs(wt) * 0 + 1; A = sh @ sh.T; print(f"  note: the U->0 singlet is not in sector ky={ky}; starting from the uniform shell singlet")
    return np.stack([np.concatenate([cl, sh[:, [k]]], 1) for k in range(len(wt))]), wt


@lru_cache(None)
def uhf_start(Lx, Ly, open_x, ne, walls, Ueff=3.0, m0=0.35):
    """Self-consistent collinear Hartree-Fock state seeded with `walls` equally spaced antiphase walls. (up, dn) orbitals."""
    g = geometry(Lx, Ly, open_x); H = hop_matrix(Lx, Ly, open_x); x = g["XY"][:, 0]; c = (np.arange(walls) + .5) * Lx / walls if walls else []
    sg = np.prod([np.sign(x + .5 - p + 1e-9) * np.minimum(1, abs(x + .5 - p)) for p in c], 0) if walls else 1.0
    dev = -sum(np.cosh((x + .5 - p) / 1.0) ** -2.0 for p in c) if walls else 0 * x; dev = dev - np.mean(dev); n = 2 * ne / g["N"]; nu, nd = (n + .3 * dev + m0 * sg * g["eta"]) / 2, (n + .3 * dev - m0 * sg * g["eta"]) / 2
    for it in range(4000):
        eu, vu = np.linalg.eigh(H + Ueff * np.diag(nd)); ed, vd = np.linalg.eigh(H + Ueff * np.diag(nu)); a, b = (vu[:, :ne] ** 2).sum(1), (vd[:, :ne] ** 2).sum(1)
        if abs(a - nu).max() + abs(b - nd).max() < 1e-9: break
        nu, nd = .7 * nu + .3 * a, .7 * nd + .3 * b
    return vu[:, :ne], vd[:, :ne], float(eu[:ne].sum() + ed[:ne].sum() - Ueff * (nu * nd).sum()), nu, nd


class Conv(nn.Module):
    """3x3 convolution as gather + dense; sites outside an open edge contribute zero."""
    geo: tuple
    features: int
    dtype: type = jnp.float32

    @nn.compact
    def __call__(self, h):
        g = geometry(*self.geo)
        if self.geo[2]: h = jnp.concatenate([h, jnp.zeros((*h.shape[:-2], 1, h.shape[-1]), h.dtype)], -2)
        z = h[..., g["nbr"], :].reshape(*h.shape[:-2], g["N"], 9 * h.shape[-1])
        return nn.Dense(self.features, param_dtype=self.dtype, dtype=self.dtype)(z)


class StripeNQS(nn.Module):
    Lx: int = 8
    Ly: int = 4
    open_x: bool = True
    ne: int = 14
    features: int = 48
    blocks: int = 3
    n_det: int = 8
    start: str = "shell"             # "shell" | "walls0" | "walls1" | "walls2" ...
    ky: int = 0                      # total momentum along y: 0 or Ly/2
    flip: bool = True
    mag: bool = False                # edge-field runs: keep only the combined operations (y-shift by b) x (spin swap)^b, the symmetry of a staggered field
    refl: int = 0                    # 0: off, +1 / -1: x-reflection character
    xstep: int = 0                   # torus: also sum over x-translations by multiples of xstep
    gen: bool = False                # one (2ne x 2ne) determinant instead of up x down
    dtype: type = jnp.float32

    def setup(self):
        kw = dict(param_dtype=self.dtype, dtype=self.dtype); geo = (self.Lx, self.Ly, self.open_x); F, K, ne = self.features, self.n_det, self.ne; N = self.Lx * self.Ly; no = 2 * ne if self.gen else ne
        self.embed = Conv(geo, F, self.dtype); self.convs = [(Conv(geo, F, self.dtype), Conv(geo, F, self.dtype)) for _ in range(self.blocks)]
        self.norms = [nn.LayerNorm(**kw) for _ in range(self.blocks + 1)]
        self.col = self.param("col", nn.initializers.normal(0.1), (self.Lx, F), self.dtype) if not self.xstep else None
        self.jas_hidden, self.jas_out = nn.Dense(F, **kw), nn.Dense(1, use_bias=False, kernel_init=nn.initializers.zeros, **kw)
        self.v_pair = self.param("v_pair", nn.initializers.zeros, (2, 1 if self.xstep else self.Lx, self.Lx, self.Ly), self.dtype)
        if self.start == "shell": o, w = shell_start(*geo, ne, self.ky); ix = np.argsort(-abs(w), kind="stable"); up = dn = o[ix]; w = w[ix]
        else: u, d, *_ = uhf_start(*geo, ne, int(self.start[5:])); up, dn, w = u[None], d[None], np.ones(1)
        n0 = min(len(w), K)
        M = np.zeros((K, 2, N, no)); wd = np.zeros(K)
        for k in range(K):
            M[k, 0, :, :ne], M[k, 1, :, no - ne:] = up[k % len(w)], dn[k % len(w)]; wd[k] = w[k] if k < n0 else 0.0
        def init(key, s, d):                                                    # extra determinants start as perturbed copies with weight 0
            return jnp.asarray(M, d) + (0.03 * jax.random.normal(key, s, d)).at[:n0].set(0.0)
        self.M = self.param("M", init, M.shape, self.dtype); z = nn.initializers.zeros
        self.W0, self.W1 = self.param("W0", z, (K, 2, no, F), self.dtype), self.param("W1", z, (K, 2, no, F), self.dtype)
        self.det_w = self.param("det_w", lambda k, s, d: jnp.asarray(wd, d), (K,), self.dtype)

    def trunk(self, own, other):
        a, b = own - 0.5, other - 0.5
        h = self.embed(jnp.stack([a, b, 4 * a * b], -1).astype(self.dtype))
        if self.col is not None: h = h + jnp.repeat(self.col, self.Ly, 0)
        for (c1, c2), ln in zip(self.convs, self.norms): h = h + c2(nn.gelu(c1(nn.gelu(ln(h)))))
        return self.norms[-1](h)

    def __call__(self, x):
        geo = (self.Lx, self.Ly, self.open_x); g = geometry(*geo); N, ne, K = g["N"], self.ne, self.n_det; shape = x.shape[:-1]
        occ = x.reshape(-1, 2, N).astype(jnp.int32); B = occ.shape[0]
        # rows are labelled electrons (Jordan-Wigner order) and are never re-sorted: fermionic signs come out by themselves
        pos = jnp.argsort(1 - occ, axis=-1, stable=True)[..., :ne]; nr = 1
        if self.refl: rx = jnp.asarray(g["rx"]); occ = jnp.concatenate([occ, occ[:, :, rx]]); pos = jnp.concatenate([pos, rx[pos]]); nr = 2      # rx is its own inverse
        R = occ.shape[0]; ho = self.trunk(jnp.concatenate([occ[:, 0], occ[:, 1]]), jnp.concatenate([occ[:, 1], occ[:, 0]]))
        jas = self.jas_out(nn.gelu(self.jas_hidden(ho))).sum((-2, -1)).reshape(2, R).sum(0)
        X, Y = g["XY"].T; dy = (Y[None] - Y[:, None]) % self.Ly
        v = self.v_pair[:, 0, (X[None] - X[:, None]) % self.Lx, dy] if self.xstep else self.v_pair[:, X[:, None], X[None], dy]
        q = jnp.stack([occ[:, 0] + occ[:, 1] - 1, occ[:, 0] - occ[:, 1]], 1).astype(self.dtype); jas = jas + jnp.einsum("bci,cij,bcj->b", q, v, q) / 2
        h = ho.reshape(2, R, N, -1).swapaxes(0, 1); he = jnp.take_along_axis(h, pos[..., None], 2); nf = 1
        if self.flip: pos, he, nf = jnp.concatenate([pos, pos[:, ::-1]]), jnp.concatenate([he, he[:, ::-1]]), 2
        T = g["ty"]; chi = np.cos(2 * np.pi * self.ky * np.arange(self.Ly) / self.Ly).round(9)
        if self.xstep: sh = range(0, self.Lx, self.xstep); T = np.concatenate([g["tx"][a][T] for a in sh]); chi = np.tile(chi, len(sh))
        nT = len(T); bare = self.M[:, jnp.arange(2)[:, None], jnp.asarray(T)[:, pos]]                                   # (K,T,fR,2,ne,no)
        add, mul = jnp.einsum("bseF,ksoF->bkseo", he, self.W0), jnp.einsum("bseF,ksoF->bkseo", he, self.W1)
        phi = jnp.moveaxis(bare, 0, 2) * (1 + mul) + add                                                                # (T,fR,K,2,ne,no)
        if self.gen: s, la = safe_slogdet(phi.reshape(nT, nf * R, K, 2 * ne, 2 * ne))
        else: s, la = safe_slogdet(phi); s, la = s.prod(-1), la.sum(-1)
        la = la + jnp.tile(jas, nf)[:, None]
        s, la = (a.reshape(nT * nf, nr, B, K) for a in (s, la)); lmax = jax.lax.stop_gradient(la.max((0, 1, 3)))
        c = jnp.asarray(np.repeat(chi, nf)[:, None, None, None] * np.array([1.0, self.refl])[:nr][:, None, None], self.dtype)
        if self.mag: c = c * jnp.asarray((np.arange(nT)[:, None] % 2 == np.arange(2)).reshape(-1, 1, 1, 1) * 2.0, self.dtype)   # sum over 4 of the 8 elements
        amp = (c * self.det_w * s * jnp.exp(la - lmax[:, None])).sum((0, 1, 3)) / (nT * nf * nr)
        return (jnp.log(jnp.abs(amp) + 1e-30) + lmax + 1j * jnp.pi * (amp < 0)).reshape(shape)


# ---- Hamiltonian, local energy, sampler -------------------------------------------------------------------
class _Side:
    """The phase-2 class computes N = L * L; this gives it the N of a ribbon."""
    def __init__(self, N): self.N = N
    def __mul__(self, other): return self.N


class LocalEnergy(_LE):
    """Phase-2 local energy (only hops that exist) on an arbitrary edge list, plus an optional staggered edge field:
    H_pin = -h sum_y [(-1)^y S_z(0,y) + s (-1)^(Lx-1+y) S_z(Lx-1,y)],  s = +1 / -1 / 0."""
    def __init__(self, geo, apply, chunk=512, pin=0.0, pin_right=0):
        import model_6x6 as m
        g = geometry(*geo); old = m.geometry; m.geometry = lambda L: dict(edges=g["edges"])      # phase-2 constructor, our edge list
        try: super().__init__(_Side(g["N"]), apply, chunk)
        finally: m.geometry = old
        x = g["XY"][:, 0]; self.field = -pin * g["eta"] * ((x == 0) + pin_right * (x == geo[0] - 1)) / 2

    def __call__(self, p, x, U, block=128):
        e, kin, D = super().__call__(p, x, U, block)
        if np.any(self.field): z = np.asarray(x).reshape(-1, 2 * self.N).astype(np.float64); e = e + (z[:, :self.N] - z[:, self.N:]) @ self.field
        return e, kin, D


def make_system(geo, ne, U):
    g = geometry(*geo); graph = nk.graph.Graph([tuple(map(int, e)) for e in g["edges"]])
    hi = nk.hilbert.SpinOrbitalFermions(g["N"], s=1 / 2, n_fermions_per_spin=(ne, ne)); return graph, hi, nk.operator.FermiHubbardJax(hi, graph=graph, t=1.0, U=U)


def make_sampler(hi, graph, n_chains, sweep, p_swap):
    hop = FermionHopRule(hi, graph=graph); rule = hop if p_swap == 0 else MultipleRules([hop, SiteSwapRule(graph)], [1 - p_swap, p_swap])
    return nk.sampler.MetropolisSampler(hi, rule, n_chains=n_chains, sweep_size=sweep, dtype=jnp.int8)
