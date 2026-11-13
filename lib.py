"""Core library for the curvature-aware stability study on Gr(k, n).

All arithmetic is carried out in float64. Finite precision is modelled at
*storage* level: the computed stochastic gradient and the new iterate are
rounded to a target format with p significand bits (unit roundoff u = 2^-p)
by round-to-nearest-even (RN) or stochastic rounding (SR). Exponent range
(overflow / underflow / subnormals) is not emulated.
"""
import numpy as np

FORMATS = {"fp64": None, "fp32": 24, "fp16": 11, "bf16": 8}


def unit_roundoff(fmt):
    p = FORMATS[fmt]
    return 2.0 ** -53 if p is None else 2.0 ** -p


def quantize(x, fmt, mode, rng):
    """Round array x to a format with p significand bits (RN or SR)."""
    p = FORMATS[fmt]
    if p is None:
        return x
    m, e = np.frexp(x)                 # x = m * 2^e, |m| in [0.5, 1)
    s = m * 2.0 ** p                   # scaled significand, |s| in [2^(p-1), 2^p)
    if mode == "RN":
        r = np.round(s)                # round half to even
    elif mode == "SR":
        f = np.floor(s)
        r = f + (rng.random(s.shape) < (s - f))
    else:
        raise ValueError(mode)
    return np.ldexp(r / 2.0 ** p, e)


def drift(X):
    k = X.shape[1]
    return np.linalg.norm(X.T @ X - np.eye(k))


def kappa(V):
    """Directional factor kappa(V) = ||V^T V||_F / ||V||_F^2 in [1/sqrt(rank), 1]."""
    nv = np.linalg.norm(V) ** 2
    return 0.0 if nv == 0 else np.linalg.norm(V.T @ V) / nv


def newton_schulz(Y, q):
    for _ in range(q):
        Y = 0.5 * Y @ (3 * np.eye(Y.shape[1]) - Y.T @ Y)
    return Y


def polar(Y):
    U, _, Vt = np.linalg.svd(Y, full_matrices=False)
    return U @ Vt


def qr_retr(Y):
    Q, R = np.linalg.qr(Y)
    return Q * np.sign(np.diag(R))


def retract(Y, kind):
    if kind == "polar":
        return polar(Y)
    if kind == "qr":
        return qr_retr(Y)
    if kind.startswith("ns"):
        return newton_schulz(Y, int(kind[2:]))
    if kind == "none":
        return Y
    raise ValueError(kind)


def subspace_error(X, U):
    """||sin Theta||_F between span(X) and span(U) (U orthonormal)."""
    Q = qr_retr(X)
    s = np.linalg.svd(U.T @ Q, compute_uv=False)
    s = np.clip(s, 0, 1)
    return np.sqrt(max(0.0, X.shape[1] - np.sum(s ** 2)))


class PCAProblem:
    """f(X) = -1/2 tr(X^T A X), A = (1/N) sum x x^T, scaled so ||A||_2 = 1."""

    def __init__(self, data):
        data = data - data.mean(0)
        A = data.T @ data / data.shape[0]
        self.scale = np.linalg.norm(A, 2)
        self.data = data / np.sqrt(self.scale)
        self.A = self.data.T @ self.data / self.data.shape[0]
        self.N, self.n = self.data.shape
        w, V = np.linalg.eigh(self.A)
        self.evals, self.evecs = w[::-1], V[:, ::-1]

    def top(self, k):
        return self.evecs[:, :k]

    def grad(self, X, batch, rng):
        if batch is None:
            return -self.A @ X
        idx = rng.integers(0, self.N, batch)
        Db = self.data[idx]
        return -(Db.T @ (Db @ X)) / batch

    def f(self, X):
        return -0.5 * np.trace(X.T @ self.A @ X)


def spiked_data(n=50, k=4, N=4000, spikes=(1.0, 0.8, 0.6, 0.5), bulk=0.08, seed=0):
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((n, k)))[0]
    Z = rng.standard_normal((N, k)) * np.sqrt(np.array(spikes[:k]))
    return Z @ U.T + np.sqrt(bulk) * rng.standard_normal((N, n))


def run(prob, k, eta, T, fmt="fp64", mode="RN", retr="polar", batch=None,
        seed=0, X0=None, record_every=1, kappa_rule=None, div_tol=0.5):
    """Perturbed iteration  X+ = fl( R( X - eta * P_X fl(Htilde) ) ).

    kappa_rule: None or (eta0, lam) giving eta_t = eta0 / (1 + lam*kappa(G_t)).
    Returns dict of trajectories; 'diverged' if drift exceeds div_tol or NaN.
    """
    rng = np.random.default_rng(seed)
    U = prob.top(k)
    if X0 is None:
        X0 = np.linalg.qr(np.random.default_rng(1000 + seed).standard_normal((prob.n, k)))[0]
    X = quantize(X0, fmt, mode, rng)
    I = np.eye(k)
    errs, drs, kaps, gn, gex = [], [], [], [], []
    diverged = False
    for t in range(T):
        H = quantize(prob.grad(X, batch, rng), fmt, mode, rng)
        G = H - X @ (X.T @ H)
        kap = kappa(G)
        et = eta if kappa_rule is None else kappa_rule[0] / (1 + kappa_rule[1] * kap)
        Y = X - et * G
        Z = retract(Y, retr)
        X = quantize(Z, fmt, mode, rng)
        d = drift(X)
        if not np.isfinite(d) or d > div_tol:
            diverged = True
            break
        if t % record_every == 0:
            errs.append(subspace_error(X, U))
            drs.append(d)
            kaps.append(kap)
            gn.append(np.linalg.norm(G))
            He = -prob.A @ X
            gex.append(np.linalg.norm(He - X @ (X.T @ He)))
    return dict(err=np.array(errs), drift=np.array(drs), kappa=np.array(kaps),
                gnorm=np.array(gn), gexact=np.array(gex), diverged=diverged, X=X)
