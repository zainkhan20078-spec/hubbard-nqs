"""Fermionic neural quantum state for the 4x4 PBC Hubbard model at half filling.

    psi(n) = sum_g exp(J(g n)) * sum_k w_k det[Phi_k(electrons of g n)],   Phi_k: 16 electrons x 16 orbitals
    Phi_k[(r, s), o] = M_k[s, r, o] + W_k[s, o] . h(r; n)

* M: bare spin-orbitals, initialised from the U=0 Fermi sea. W, J start at zero, so the initial
  state IS a U=0 ground state (E = -24t). h(r; n): translation-equivariant residual CNN (backflow).
* sum_g: projection on a symmetry sector ("flip": n_up <-> n_dn, "full": also the 16 translations).

Open shell and spin contamination (this decides whether training works):
  At half filling 3 up + 3 dn electrons share 6 degenerate E=0 orbitals. Filling sublattice-A orbitals
  with up and B with dn is a valid U=0 sea but mixes total spin S = 0,1,2,3 (the antiferromagnetic
  tower of states), while the true ground state has S=0. Those states are nearly degenerate, so VMC
  stalls in the mixture (we measured a 5e-3 plateau at U=2). Rotating the shell spins by beta weights
  the Sz=0 part of each S by P_S(cos beta). Flip projection removes odd S, and cos(beta) = 1/sqrt(3)
  is the zero of P_2, so a single rotated determinant + flip is exactly S=0. See shell_analysis.py.

Conventions: site = 4x + y; a configuration is [n_s0(16), n_s1(16)] as in SpinOrbitalFermions.
"""
from functools import partial
import numpy as np
import jax, jax.numpy as jnp
import flax.linen as nn
import netket as nk
from netket.utils import struct
from netket.sampler.rules import MetropolisRule, FermionHopRule, MultipleRules

L, N, NE = 4, 16, 8
XY = np.array([(x, y) for x in range(L) for y in range(L)])


def make_system(U, t=1.0):
    g = nk.graph.Hypercube(length=L, n_dim=2, pbc=True)
    hi = nk.hilbert.SpinOrbitalFermions(N, s=1 / 2, n_fermions_per_spin=(NE, NE))
    return g, hi, nk.operator.FermiHubbardJax(hi, graph=g, t=t, U=U)


def fermi_sea_orbitals(cos_beta=3 ** -0.5):
    """(2, 16, 16) real spin-orbitals [spin, site, orbital]; see the module docstring."""
    H = np.zeros((N, N))
    for i, (x, y) in enumerate(XY):
        for dx, dy in ((1, 0), (0, 1)):
            j = ((x + dx) % L) * L + (y + dy) % L
            H[i, j] = H[j, i] = -1.0
    w, v = np.linalg.eigh(H)
    closed, shell = v[:, w < -1e-8], v[:, np.abs(w) < 1e-8]
    assert closed.shape[1] == 5 and shell.shape[1] == 6
    m, u = np.linalg.eigh(shell.T @ np.diag((-1.0) ** XY.sum(1)) @ shell)
    assert np.allclose(m, [-1] * 3 + [1] * 3)                # the shell splits exactly onto the sublattices
    B, A = shell @ u[:, :3], shell @ u[:, 3:]
    c, s = np.sqrt((1 + cos_beta) / 2), np.sqrt((1 - cos_beta) / 2)
    zero = np.zeros_like(closed)
    up = np.concatenate([closed, zero, c * A, -s * B], 1)
    dn = np.concatenate([zero, closed, s * A, c * B], 1)
    return np.stack([up, dn])


def symmetry_group(name):
    """Returns (site permutations (G,16): new site of old site r, spin flip flags (G,))."""
    trans = [(0, 0)] if name in ("none", "flip") else [(a, b) for a in range(L) for b in range(L)]
    flips = [0] if name in ("none", "trans") else [0, 1]
    perms = [((XY[:, 0] + a) % L) * L + (XY[:, 1] + b) % L for f in flips for a, b in trans]
    return np.array(perms), np.array([f for f in flips for _ in trans])


@jax.custom_jvp
def safe_slogdet(a):
    """slogdet whose value AND gradient stay finite when a determinant is exactly zero (nodes do occur)."""
    # Gaussian elimination with partial pivoting, unrolled: much faster than batched LAPACK-style calls
    # for millions of 16x16 matrices.
    s, la = jnp.ones(a.shape[:-2], a.dtype), jnp.zeros(a.shape[:-2], a.dtype)
    for k in range(a.shape[-1]):
        p = jnp.argmax(jnp.abs(a[..., :, 0]), -1)
        row = jnp.take_along_axis(a, p[..., None, None], -2)                    # pivot row
        piv = row[..., 0, 0]
        s = s * jnp.sign(piv) * jnp.where(p == 0, 1, -1).astype(a.dtype)
        la = la + jnp.log(jnp.where(piv == 0, 1.0, jnp.abs(piv)))
        if a.shape[-1] == 1: break
        top = jnp.arange(1, a.shape[-2]) == p[..., None]
        rest = jnp.where(top[..., None], a[..., :1, :], a[..., 1:, :])          # old row 0 moves to slot p
        f = rest[..., :1] / jnp.where(piv == 0, 1.0, piv)[..., None, None]
        a = rest[..., 1:] - f * row[..., 1:]
    return s, jnp.where(s == 0, -1e4, la)


@safe_slogdet.defjvp
def _safe_slogdet_jvp(primals, tangents):
    (a,), (da,) = primals, tangents
    s, la = safe_slogdet(a)
    inv = jnp.linalg.inv(jnp.where((s == 0)[..., None, None], jnp.eye(a.shape[-1], dtype=a.dtype), a))
    dla = jnp.where(s == 0, 0.0, jnp.einsum("...ij,...ji->...", inv, da))
    return (s, la), (jnp.zeros_like(s), dla.astype(la.dtype))


class CircConv(nn.Module):
    """3x3 periodic convolution on (..., 16, F_in) as a gather + dense: fast for tiny lattices."""
    features: int
    dtype: type = jnp.float32

    @nn.compact
    def __call__(self, h):
        nbr = np.array([[((x + a) % L) * L + (y + b) % L for a in (-1, 0, 1) for b in (-1, 0, 1)] for x, y in XY])
        z = h[..., nbr, :].reshape(*h.shape[:-1], 9 * h.shape[-1])
        return nn.Dense(self.features, param_dtype=self.dtype, dtype=self.dtype)(z)


class BackflowNQS(nn.Module):
    features: int = 24
    blocks: int = 2
    n_det: int = 2
    symmetry: str = "flip"
    dtype: type = jnp.float32

    def setup(self):
        kw = dict(param_dtype=self.dtype, dtype=self.dtype)
        self.embed = CircConv(self.features, self.dtype)
        self.convs = [(CircConv(self.features, self.dtype), CircConv(self.features, self.dtype)) for _ in range(self.blocks)]
        self.norms = [nn.LayerNorm(**kw) for _ in range(self.blocks + 1)]
        self.jas_hidden = nn.Dense(self.features, **kw)
        self.jas_out = nn.Dense(1, use_bias=False, kernel_init=nn.initializers.zeros, **kw)
        phi0 = np.broadcast_to(fermi_sea_orbitals()[None], (self.n_det, 2, N, 2 * NE))

        def init_M(key, shape, dtype):           # extra determinants: small noise breaks the degeneracy
            noise = 0.05 * jax.random.normal(key, shape, dtype)
            return jnp.asarray(phi0, dtype) + noise.at[0].set(0.0)
        self.M = self.param("M", init_M, (self.n_det, 2, N, 2 * NE), self.dtype)
        self.W = self.param("W", nn.initializers.zeros, (self.n_det, 2, 2 * NE, self.features), self.dtype)
        self.det_w = self.param("det_w", lambda k, s, d: jnp.zeros(s, d).at[0].set(1.0), (self.n_det,), self.dtype)

    def trunk(self, n):                          # n: (B, 2, 16) in {0,1}
        u, d = n[:, 0], n[:, 1]
        h = self.embed(jnp.stack([u - 0.5, d - 0.5, 4 * (u - 0.5) * (d - 0.5)], -1).astype(self.dtype))
        for (c1, c2), ln in zip(self.convs, self.norms):
            h = h + c2(nn.gelu(c1(nn.gelu(ln(h)))))
        return self.norms[-1](h)

    def __call__(self, x):
        shape = x.shape[:-1]
        occ = x.reshape(-1, 2, N).astype(jnp.int32)
        B = occ.shape[0]
        # Electron positions, ascending within each spin = NetKet's Jordan-Wigner order. The group acts
        # on labelled electrons (rows are NOT re-sorted), so fermionic signs come out automatically.
        # (Flip exchanges two blocks of 8 rows: 64 transpositions, sign +1.)
        pos = jnp.argsort(1 - occ, axis=-1, stable=True)[..., :NE]                 # (B,2,8)
        if self.symmetry in ("flip", "full"):
            occ, pos = jnp.concatenate([occ, occ[:, ::-1]]), jnp.concatenate([pos, pos[:, ::-1]])
        FB = occ.shape[0]
        # The trunk is translation equivariant, h(Tr; Tn) = h(r; n), so one pass serves all translations.
        h = self.trunk(occ)
        jas = self.jas_out(nn.gelu(self.jas_hidden(h))).sum((-2, -1))
        he = jax.vmap(lambda a, p: a[p])(h, pos)                                   # (FB,2,8,F)
        bf = jnp.einsum("bsef,ksof->bkseo", he, self.W)                            # (FB,K,2,8,16)
        perms = jnp.asarray(symmetry_group("trans" if self.symmetry in ("trans", "full") else "none")[0])
        bare = self.M[:, jnp.arange(2)[:, None], perms[:, pos]]                    # (K,T,FB,2,8,16)
        phi = jnp.moveaxis(bare, 0, 2) + bf                                        # (T,FB,K,2,8,16)
        s, la = safe_slogdet(phi.reshape(*phi.shape[:3], 2 * NE, 2 * NE))          # (T,FB,K)
        la = la + jas[:, None]
        # signed log-sum-exp over translations, flip and determinants
        s, la = (a.reshape(len(perms), -1, B, self.n_det) for a in (s, la))
        lmax = jax.lax.stop_gradient(la.max((0, 1, 3)))                            # (B,)
        amp = (self.det_w * s * jnp.exp(la - lmax[:, None])).sum((0, 1, 3)) * B / (FB * len(perms))
        s, la = jnp.sign(amp), jnp.log(jnp.abs(amp) + 1e-30) + lmax
        return (la + 1j * jnp.pi * (s < 0)).reshape(shape)


@struct.dataclass
class SiteSwapRule(MetropolisRule):
    """Swap the full contents of two neighbouring sites that differ.

    Covers what single hops do poorly at large U: spin exchange (up,dn -> dn,up) without passing through
    a doubly occupied site, and pair hopping (doublon <-> hole). Like FermionHopRule it samples only
    valid moves and returns the detailed-balance factor, so no-ops never inflate the acceptance.
    """
    edges: jax.Array

    def __init__(self, graph):
        self.edges = jnp.asarray(np.array(graph.edges()))

    def _valid(self, s):
        i, j = self.edges[:, 0], self.edges[:, 1]
        return (s[..., i] != s[..., j]) | (s[..., i + N] != s[..., j + N])

    def transition(self, sampler, machine, parameters, state, key, s):
        ok = self._valid(s)
        e = jax.random.categorical(key, jnp.where(ok, 0.0, -jnp.inf), axis=-1)
        i, j = self.edges[e, 0], self.edges[e, 1]
        b = jnp.arange(s.shape[0])
        sp = s.at[b, i].set(s[b, j]).at[b, j].set(s[b, i])
        sp = sp.at[b, i + N].set(s[b, j + N]).at[b, j + N].set(s[b, i + N])
        return sp, jnp.log(ok.sum(-1)) - jnp.log(self._valid(sp).sum(-1))


def make_sampler(hi, g, n_chains=256, sweep=48, p_swap=0.0):
    hop = FermionHopRule(hi, graph=g)
    rule = hop if p_swap == 0 else MultipleRules([hop, SiteSwapRule(g)], [1 - p_swap, p_swap])
    return nk.sampler.MetropolisSampler(hi, rule, n_chains=n_chains, sweep_size=sweep, dtype=jnp.int8)


def n_params(tree):
    return sum(int(np.prod(p.shape)) for p in jax.tree.leaves(tree))
