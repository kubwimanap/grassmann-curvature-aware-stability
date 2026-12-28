"""Experiments for: Worst-Case and Mean-Square Error Bounds for Riemannian Gradient Descent on the
Grassmann Manifold under Rounding, Noise and Loss of Orthonormality. Needs NumPy and scikit-learn.
Usage: python curvature_stability_experiments.py            (synthetic + digits)
       python curvature_stability_experiments.py data.npy p  (adds an n x N data matrix)"""
import os, sys, math, csv, json
from multiprocessing import Pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread per process; the long tables run in parallel
import numpy as np
SEED = 20261228; nf = np.linalg.norm
FMT = {"float64": 2.0**-53, "float32": 2.0**-24, "binary16": 2.0**-11, "bfloat16": 2.0**-8}
BITS = {"float64": 53, "float32": 24, "binary16": 11, "bfloat16": 8}
orth = lambda Y: np.linalg.qr(Y)[0]
def quant(W, fmt, rng=None):
    """Round to t significant bits (exponent range not limited). rng given: stochastic rounding."""
    if fmt == "float64": return W
    t = BITS[fmt]; m, e = np.frexp(W); s = m * 2.0**t
    r = np.rint(s) if rng is None else np.floor(s) + (rng.random(W.shape) < s - np.floor(s))
    return np.ldexp(r, e - t)
def sines(Q, Y):  # Q, Y orthonormal
    return np.clip(np.linalg.svd(Y - Q @ (Q.T @ Y), compute_uv=False), 0, 1)
chord = lambda Q, Y: nf(sines(Q, Y))
geo = lambda Q, Y: nf(np.arcsin(sines(Q, Y)))
drift = lambda X: nf(X.T @ X - np.eye(X.shape[1]))
sweep = lambda Y: Y @ (1.5 * np.eye(Y.shape[1]) - 0.5 * (Y.T @ Y))
def expm(X, Z):
    U, s, V = np.linalg.svd(Z, full_matrices=False); return (X @ V.T * np.cos(s) + U * np.sin(s)) @ V

class PCA:
    """f(P) = -tr(CP)/2, C symmetric with known top-p eigenspace."""
    def __init__(self, C, Xs, lam, p):
        self.C, self.Xs, self.lam, self.p, self.n = C, Xs, lam, p, C.shape[0]
        self.data = None; self.Lphi = 0.0; self.L = lam[0] - lam[-1]; self.gap = lam[p-1] - lam[p]; self.Gam = max(abs(lam[0]), abs(lam[-1]))
    @property
    def slow(self):
        """Unit eigenvectors of the slowest mode: (p+1)-th and p-th."""
        V = np.linalg.eigh(self.C)[1][:, ::-1]; return V[:, self.p], V[:, self.p-1]
    def mu(self, r0): return self.gap*math.cos(r0)**2 - self.L*math.sin(r0)**2
    def psi(self, X):
        """-Phi(XX')X; the gradient at span(X) is -(I-P) psi(X) for orthonormal X."""
        return self.C @ X
class Nonlinear(PCA):
    """f(P) = -tr(CP)/2 + (g/4) tr(PAPA), 0 <= A <= I, A and C commute, so P* stays a critical point."""
    def __init__(self, g=0.1, n=100, p=10, gap=0.5, top=0.8, seed=SEED):
        b = synthetic(n, p, gap, top, seed=seed); PCA.__init__(self, b.C, b.Xs, b.lam, p); self.g, self.LC = g, self.L
        V = np.linalg.eigh(b.C)[1]; self.A = (V*np.random.default_rng(seed+1).uniform(0, 1, n)) @ V.T
        self.L = self.LC + 2*g; self.Gam += 1.5*g; self.Lphi = g   # bounds derived in the Supporting Information
    def mu(self, r0): return self.gap*math.cos(r0)**2 - self.LC*math.sin(r0)**2 - self.g
    def psi(self, X): return self.C @ X - self.g*(self.A @ (X @ (X.T @ (self.A @ X))))
def synthetic(n=100, p=10, gap=0.2574, top=0.6, sign=1.0, shift=0.0, seed=SEED):
    lam = np.concatenate([np.linspace(1, top, p), np.linspace(top-gap, 0, n-p)]) + shift
    U = orth(np.random.default_rng(seed).normal(size=(n, n)))
    if sign < 0:   # minor-subspace problem: minimise tr(CP)/2 with the mirrored spectrum
        lam = -(lam[0] + shift - lam)     # values -(shift) ... -(1+shift): top-p of -C'
    return PCA((U*lam) @ U.T, U[:, :p], lam, p)
def from_data(M, p):
    M = M - M.mean(1, keepdims=True); C = M @ M.T / M.shape[1]; w, V = np.linalg.eigh(C); top = w[-1]
    w, V = w[::-1]/w[-1], V[:, ::-1]; pb = PCA((V*w) @ V.T, V[:, :p].copy(), w, p); pb.data = M/math.sqrt(top); return pb
def digits(p=3):
    from sklearn.datasets import load_digits
    return from_data(load_digits().data.T.astype(float), p)
def constants(pb, eta, r0):
    mu = pb.mu(r0); rho = max(abs(1-eta*mu), abs(1-eta*pb.L)); return mu, rho, rho + (eta*pb.L*r0)**2

def run(pb, eta, r0, K, seed, fmt="float64", s0=0.0, s1=0.0, ortho=("every", 1), d0=None, sr=False, noise="sphere", batch=256):
    """One perturbed trajectory and its ideal companion. Returns a dict of summaries.
    noise: "sphere" (random direction, zero mean), "fixed" (constant direction, slowest mode),
    "batch" (minibatch covariance, sampling with replacement; needs pb.data)."""
    rng = np.random.default_rng([SEED, seed]); n, p, C = pb.n, pb.p, pb.C; u = FMT[fmt]
    W = rng.normal(size=(n, p)); W -= pb.Xs @ (pb.Xs.T @ W); W *= (r0/2 if d0 is None else d0)/nf(W)
    I = expm(pb.Xs, W); X = quant(I, fmt); mu, rho, q = constants(pb, eta, r0)
    qr = rng if sr else None; e = geo(I, orth(X)); bnd = e; obs = [e]; bd = [bnd]; bs = []; tight = []; sy = []; v2 = []
    slow = np.outer(pb.slow[0], pb.slow[1] @ pb.Xs) if noise == "fixed" else None
    sweeps = 0; maxD = drift(X); left = False
    for k in range(K):
        Q = orth(X); D = drift(X); G = pb.psi(Q); g = -(G - Q @ (Q.T @ G)); gn = nf(g)
        E = rng.normal(size=(n, p)); E *= math.sqrt(s0**2 + s1**2*gn**2)/nf(E)
        if noise == "fixed": E = -nf(E)*slow @ (pb.Xs.T @ Q)
        if noise == "batch": A = pb.data[:, rng.integers(0, pb.data.shape[1], batch)]; E = C @ X - A @ (A.T @ X)/batch
        H = -pb.psi(X) + E; Z0 = H - X @ (X.T @ H); Z = quant(Z0, fmt, qr); dl = nf(Z - Z0)
        Y = X - eta*Z; ref = orth(Q - eta*g)
        rs = math.sqrt(1-D); m = eta*D*(pb.Gam + np.linalg.norm(E, 2)/rs)
        beta = eta/(1-m)*(pb.Lphi*D + m*gn + (nf(E - Q @ (Q.T @ E)) + dl)/rs)
        PE = nf(E - Q @ (Q.T @ E))/rs; v2.append(PE**2); sys_err = eta/(1-m)*(pb.Lphi*D + m*(gn + PE) + dl/rs)
        kind, val = ortho; DY = drift(Y)
        if (kind == "every" and (k+1) % val == 0) or (kind == "gate" and DY > val): Y = sweep(Y); sweeps += 1
        Xn = quant(Y, fmt, qr); DW = drift(Y)
        if not np.isfinite(DW) or DW >= 1 or drift(Xn) >= 1: return dict(div=1, sweeps=sweeps, maxD=1.0, maxdev=np.nan, final=np.nan, maxbound=np.nan, ratio=np.nan, viol=0, cert=0, tight=np.nan, floor=np.nan, obs=None, bd=None)
        tot = beta + nf(Xn - Y)/math.sqrt(1-DW); b = math.asin(min(1, tot)); bs.append(b); sy.append(math.asin(min(1, sys_err + tot - beta)))
        X = Xn; maxD = max(maxD, drift(X)); QX = orth(X); a = geo(ref, QX)
        if b > 1e-10: tight.append(a/b)
        G = pb.psi(I); I = orth(I + eta*(G - I @ (I.T @ G)))
        bnd = q*bnd + b; obs.append(geo(I, QX)); bd.append(bnd)
        left |= geo(pb.Xs, QX) > r0
    o, B = np.array(obs), np.array(bd)
    return dict(div=0, sweeps=sweeps, maxD=maxD, maxdev=o.max(), final=geo(pb.Xs, orth(X)), maxbound=B.max(), ratio=B.max()/max(o.max(), 1e-300),
                viol=int((o > B*(1+1e-9)+1e-13).sum()), cert=int(q < 1 and max(bs) <= (1-q)*r0), left=int(left), tight=max(tight) if tight else 0,
                floor=o[-20:].mean(), obs=o, bd=B, sy=np.array(sy), v2=np.array(v2))
def many(pb, S=30, **kw): return [run(pb, seed=s, **kw) for s in range(S)]
def summ(R):
    f = lambda k: np.array([r[k] for r in R], float); ok = np.array([r["div"] == 0 for r in R])
    g = lambda k: (f(k)[ok].mean(), f(k)[ok].std(ddof=1)) if ok.sum() > 1 else (np.nan, np.nan)
    return dict(dev=g("maxdev"), bound=g("maxbound"), final=g("final"), ratio=np.nanmedian(f("ratio")) if ok.any() else np.nan, viol=int(f("viol").sum()),
                cert=int(f("cert").sum()), div=int(f("div").sum()), sweeps=f("sweeps").mean(), maxD=np.nanmax(f("maxD")), tight=np.nanmax(f("tight")) if ok.any() else np.nan)
def ms_bound(R, pb, eta, r0):
    """Mean-square bound evaluated from runs R: root-mean-square deviation and its bound at every step."""
    mu, rho, q = constants(pb, eta, r0); tau = eta*pb.L*r0
    c = 1 + 2*(1+q)*r0*min(.5, tau + (1-q)*r0); rms = lambda k: np.sqrt((np.array([r[k] for r in R])**2).mean(0))
    dev, a = rms("obs"), rms("sy"); v = np.array([r["v2"] for r in R]).mean(0); x, y2 = dev[0], 0.0; out = [x]
    for ak, vk in zip(a, v): x = q*x + ak; y2 = q*q*y2 + c*eta**2*vk; out.append(x + math.sqrt(y2))
    return dev, np.array(out), c
def best_radius(delta):
    """Budget and eigengap: radius, and the closed-form lower bound of the step budget, for relative gap delta, eta = 1/L."""
    return math.sqrt(delta/(3*(2+delta))), 2*delta**1.5/(3*math.sqrt(3*(2+delta)))
def mean_square_table(S=200):
    T = []
    def add(prob, label, pb, eta, K=400, **kw):
        R = many(pb, S, eta=eta, r0=R0, K=K, **kw); dev, ms, c = ms_bound(R, pb, eta, R0); wc = np.sqrt((np.array([r["bd"] for r in R])**2).mean(0))
        k = K//2; T.append(dict(problem=prob, noise=label, etaL=eta*pb.L, seeds=S, q=constants(pb, eta, R0)[2], c=c, rms_dev=dev[k:].mean(), bound_mean_square=ms[k:].max(), bound_worst_case=wc[k:].max(),
            ratio_mean_square=ms[k:].max()/dev[k:].mean(), ratio_worst_case=wc[k:].max()/dev[k:].mean(), violations_mean_square=int((dev > ms*(1+1e-9)+1e-13).sum()), violations_worst_case=sum(r["viol"] for r in R), cert=sum(r["cert"] for r in R),
            noise_rms=math.sqrt(np.mean([r["v2"].mean() for r in R]))))
    sy, dg = synthetic(), digits(3)
    for t in (.1, .25, .5, 1, 1.5): add("synthetic", "random direction", sy, t, **ALL)
    for t in (.1, .25, .5, 1, 1.5): add("digits", "random direction", dg, t, **ALL)
    for b in (1024, 4096, 16384): add("digits", "minibatch %d" % b, dg, 1.0, **{**ALL, "noise": "batch", "batch": b})
    for nm, pb in (("synthetic", sy), ("digits", dg)): add(nm, "fixed direction", pb, 1.0, **{**ALL, "noise": "fixed", "s1": 0.0})
    return T
def rule(pb, eta, r0, stoch=1):
    """Error-budget rule (Section 5): budget, drift gate, unit roundoff and gradient-error limits."""
    mu, rho, q = constants(pb, eta, r0); B = math.sin(max(0, (1-q)*r0)); x = B/(4*eta*pb.L*r0)
    return dict(mu=mu, rho=rho, q=q, B=B, gate=min(0.5, x/(eta*pb.Gam*(1+x))), u=B/(4*stoch*math.sqrt(3*pb.p)), e=B/(4*eta))

CH = {"N": dict(fmt="binary16"), "S": dict(s0=.008, s1=.05), "G": dict(ortho=("every", 2)),
      "N+S+G": dict(fmt="binary16", s0=.008, s1=.05, ortho=("every", 2))}
ALL = CH["N+S+G"]; R0 = 0.2
def isq(M):
    w, V = np.linalg.eigh(M); return (V/np.sqrt(w)) @ V.T
def step_derivative_norm(pb, X, eta):
    """Operator norm of the exact derivative in Theorem 1 at span(X)."""
    n, p = X.shape; Xp = np.linalg.svd(X, full_matrices=True)[0][:, p:]; m = (n-p)*p
    Z = eta*(pb.C @ X - X @ (X.T @ pb.C @ X)); S = X.T @ pb.C @ X; a = isq(np.eye(n) + Z @ Z.T); b = isq(np.eye(p) + Z.T @ Z); M = np.zeros((m, m))
    for k in range(m):
        xi = np.outer(Xp[:, k//p], np.eye(p)[k % p]); Hx = xi @ S - pb.C @ xi; Hx -= X @ (X.T @ Hx)
        M[:, k] = (Xp.T @ (a @ (xi + Z @ xi.T @ Z - eta*Hx) @ b)).ravel()
    return np.linalg.norm(M, 2)
def exp_contraction(radii, S=60):
    pb = synthetic(n=10, p=3, gap=0.4, top=0.7); rng = np.random.default_rng(SEED); eta = 1/pb.L; out = []
    for r in radii:
        v = []
        for s in range(S):
            W = rng.normal(size=(pb.n, pb.p)) if s % 2 else np.outer(rng.normal(size=pb.n), rng.normal(size=pb.p))
            W -= pb.Xs @ (pb.Xs.T @ W); W *= r/nf(W); v.append(step_derivative_norm(pb, expm(pb.Xs, W), eta))
        out.append((r, max(v), constants(pb, eta, r)[2]))
    return out
def exp_drift_step(Ds, ds, S=30):
    """One-step subspace error caused by drift alone, at distance d from the minimiser."""
    pb = synthetic(); eta = 1/pb.L; out = []
    for d in ds:
        for D in Ds:
            e, b = [], []
            for s in range(S):
                rng = np.random.default_rng([SEED, s]); W = rng.normal(size=(pb.n, pb.p)); W -= pb.Xs @ (pb.Xs.T @ W); Q = expm(pb.Xs, W*d/nf(W))
                E = rng.normal(size=(pb.p, pb.p)); E = E+E.T; E *= D/nf(E); w, V = np.linalg.eigh(np.eye(pb.p)+E); X = Q @ (V*np.sqrt(w)) @ V.T
                H = -pb.C @ X; Y = X - eta*(H - X @ (X.T @ H)); G = pb.C @ Q; g = -(G - Q @ (Q.T @ G)); m = eta*D*np.linalg.norm(G, 2)
                e.append(chord(orth(Q-eta*g), orth(Y))); b.append(eta*m*nf(g)/(1-m))
            out.append((d, D, np.mean(e), np.mean(b)))
    return out
def sensitivity(S=30):
    T = []
    def add(f, v, pb, eta, **kw):
        r = summ(many(pb, S, eta=eta, r0=R0, K=100, **kw)); mu, rho, q = constants(pb, eta, R0); T.append((f, v, q, r))
    for n in (50, 100, 500, 1024): add("n", n, synthetic(n=n), 1.0, **ALL)
    for p in (2, 5, 10, 20): add("p", p, synthetic(p=p), 1.0, **ALL)
    pb = synthetic()
    for t in (.25, .5, 1, 1.5, 2): add("eta L", t, pb, t, **ALL)
    for f in FMT: add("format", f, pb, 1.0, **{**ALL, "fmt": f})
    add("format", "bfloat16, stochastic", pb, 1.0, **{**ALL, "fmt": "bfloat16", "sr": True})
    for s in (.002, .008, .02, .05): add("sigma0", s, pb, 1.0, **{**ALL, "s0": s})
    return T
def ortho_rule(S=30):
    T = []
    for nm, pb in (("principal", synthetic(shift=0.0)), ("digits", digits(3)), ("minor", synthetic(sign=-1.0, shift=0.2))):
        gate = rule(pb, 1/pb.L, R0)["gate"]
        for lab, o in (("every step", ("every", 1)), ("every 2nd step", ("every", 2)), ("every 4th step", ("every", 4)), ("never", ("never", 0)), ("gate", ("gate", gate))):
            T.append((nm, lab, gate, summ(many(pb, S, eta=1/pb.L, r0=R0, K=100, fmt="binary16", s0=.008, s1=.05, ortho=o))))
    return T

def jacobi(A):
    """Matrix of xi -> xi A'A + AA' xi - 2 A xi' A on (n-p) x p matrices."""
    a, p = A.shape; m = a*p; J = np.zeros((m, m))
    for k in range(m):
        B = np.zeros((a, p)); B[k//p, k % p] = 1; J[:, k] = (B @ (A.T @ A) + A @ A.T @ B - 2*A @ B.T @ A).ravel()
    return J
def curvature_grid():
    out = []; rng = np.random.default_rng(SEED)
    for n, p in ((4, 2), (6, 3), (8, 3), (12, 4), (16, 4), (24, 5)):
        for a in (0, .25, .5, 1, 2, 5, 30):
            r = min(p, n-p); s = np.exp(-a*np.arange(r)); s /= nf(s); A = orth(rng.normal(size=(n-p, r))) @ np.diag(s) @ orth(rng.normal(size=(p, r))).T
            J = jacobi(A); k2 = float((s**4).sum()); m = p*(n-p)-1
            Bs = rng.normal(size=(20000, (n-p)*p)); Bs -= np.outer(Bs @ A.ravel(), A.ravel()); Bs /= nf(Bs, axis=1, keepdims=True); K = np.einsum("ij,ij->i", Bs @ J, Bs)
            out.append((n, p, k2, np.trace(J), (J**2).sum(), (n-8)*k2+6, np.linalg.eigvalsh((J+J.T)/2)[-1], (s[0]+s[1])**2, K.mean(), (n-2)/m, K.var(), 2/(m+2)*(((n-8)*k2+6)/m - (n-2)**2/m**2)))
    return np.array(out)
def known_case():
    pb = synthetic(); eta = 1.0; rng = np.random.default_rng(SEED); W = rng.normal(size=(pb.n, pb.p)); W -= pb.Xs @ (pb.Xs.T @ W)
    X = expm(pb.Xs, W*.1/nf(W)); Y = X.copy(); d = []; gap = 0
    for k in range(80):
        G = pb.C @ X; X = orth(X + eta*(G - X @ (X.T @ G))); G = pb.C @ Y; Z = Y + eta*(G - Y @ (Y.T @ G)); Y = Z @ isq(Z.T @ Z)
        d.append(geo(pb.Xs, X)); gap = max(gap, geo(X, orth(Y)))
    v = np.linalg.eigh(pb.C)[1][:, ::-1][:, pb.p]; # start on the slowest mode
    X = expm(pb.Xs, .1*np.outer(v, pb.Xs.T @ np.linalg.eigh(pb.C)[1][:, ::-1][:, pb.p-1])); e = []
    for k in range(31):
        G = pb.C @ X; X = orth(X + eta*(G - X @ (X.T @ G))); e.append(geo(pb.Xs, X))
    return dict(rate=e[30]/e[29], theory=1-eta*pb.gap, polar_qr=gap, iters=int(np.argmax(np.array(d) <= 1e-8))+1)
def derivative_check(S=60):
    w = rem = 0; rng = np.random.default_rng(SEED)
    for s in range(S):
        n, p = ((5, 2), (8, 3), (7, 5), (12, 4), (3, 1), (2, 1))[s % 6]; A = rng.normal(size=(n, n)); A = A+A.T; B = rng.normal(size=(n, n)); B = B @ B.T/n; c = .7*(s % 2)
        Phi = lambda M: -A + c*B @ M @ B; X = orth(rng.normal(size=(n, p))); Pi = np.eye(n) - X @ X.T; eta = .1
        g = lambda X: (np.eye(n) - X @ X.T) @ Phi(X @ X.T) @ X
        xi = Pi @ rng.normal(size=(n, p)); xi /= nf(xi); dP = xi @ X.T + X @ xi.T; H = Pi @ (c*B @ dP @ B @ X + Phi(X @ X.T) @ xi) - xi @ (X.T @ Phi(X @ X.T) @ X)
        Z = -eta*g(X); D = isq(np.eye(n)+Z @ Z.T) @ (xi + Z @ xi.T @ Z - eta*H) @ isq(np.eye(p)+Z.T @ Z); h = 1e-5; T = lambda X: orth(X - eta*g(X))
        w = max(w, abs(geo(T(expm(X, h*xi)), T(expm(X, -h*xi)))/(2*h) - nf(D)))
    return w
def step_bound_check(S=4000):
    rng = np.random.default_rng(SEED); r = []
    for t in range(S):
        n, p = ((20, 4), (8, 3), (30, 6))[t % 3]; A = rng.normal(size=(n, n)); A = A+A.T; B = rng.normal(size=(n, n)); B = B @ B.T/n; c = .5*(t % 2); Phi = lambda M: -A + c*B @ M @ B; eta = .07
        Q = orth(rng.normal(size=(n, p))); d = 10**rng.uniform(-4, -.4); E = rng.normal(size=(p, p)); E = E+E.T; E *= d/nf(E); w, V = np.linalg.eigh(np.eye(p)+E); X = Q @ (V*np.sqrt(w)) @ V.T; P, Ph = Q @ Q.T, X @ X.T
        e = rng.normal(size=(n, p)); e *= 10**rng.uniform(-4, -.3)/nf(e); dl = rng.normal(size=(n, p)); dl *= 10**rng.uniform(-5, -1)/nf(dl)
        Y = X - eta*((np.eye(n)-Ph) @ (Phi(Ph) @ X + e) + dl); g = (np.eye(n)-P) @ Phi(P) @ Q; D = drift(X); rs = math.sqrt(1-D); m = eta*D*(np.linalg.norm(Phi(Ph) @ Q, 2) + np.linalg.norm(e, 2)/rs)
        if m < 1: r.append(chord(orth(Q-eta*g), orth(Y))/(eta/(1-m)*(nf((Phi(Ph)-Phi(P)) @ Q) + m*nf(g) + (nf(e - P @ e) + nf(dl))/rs)))
    return max(r), float(np.median(r)), len(r)

def rounding_mode_case(a):
    """Final distance to P* for round-to-nearest or stochastic rounding (synthetic problem, sweep at every step)."""
    fmt, noise, t, sr, S = a; R = many(synthetic(), S, eta=t, r0=R0, K=int(min(3000, 300/t)), fmt=fmt, sr=sr, s0=.008*noise, s1=.05*noise)
    f = np.array([r["final"] for r in R]); return [fmt, "noise" if noise else "none", t, "stochastic" if sr else "nearest", S, f.mean(), f.std(ddof=1), sum(r["viol"] for r in R), sum(r["div"] for r in R)]
MODES = [(f, z, t, sr, 30) for f in ("binary16", "bfloat16") for z in (0, 1) for t in (.05, .25, 1.0) for sr in (False, True)]
def tasks_case(a):
    """One setting: mean and sd of the largest deviation and of the final distance over S seeds."""
    tag, prob, t, S, kw = a; pb = PROBS[prob](); eta = t/pb.L; R = many(pb, S, eta=eta, r0=R0, K=int(min(3000, 300/t)), **kw)
    f = lambda k: np.array([r[k] for r in R], float); dev, ms, c = ms_bound(R, pb, eta, R0); h = len(dev)//2
    return dict(tag=tag, problem=prob, etaL=t, seeds=S, q=constants(pb, eta, R0)[2], dev_mean=f("maxdev").mean(), dev_sd=f("maxdev").std(ddof=1), final_mean=f("final").mean(), final_sd=f("final").std(ddof=1),
        bound=f("maxbound").mean(), ratio=np.median(f("ratio")), rms_dev=dev[h:].mean(), bound_mean_square=ms[h:].max(), above_mean_square=int((dev > ms*(1+1e-9)+1e-13).sum()), violations=int(f("viol").sum()), certified=int(f("cert").sum()), max_drift=f("maxD").max())
PROBS = {"synthetic": synthetic, "nonlinear": Nonlinear}
def tasks(S=30):
    N, S_, G = dict(fmt="binary16"), dict(s0=.008, s1=.05), dict(ortho=("every", 2)); T = []
    for t in (.05, 1.0):
        for tag, ks in (("N", (N,)), ("S", (S_,)), ("G", (G,)), ("N+S", (N, S_)), ("N+G", (N, G)), ("S+G", (S_, G)), ("N+S+G", (N, S_, G))):
            T.append((tag, "synthetic", t, S, {k: v for d in ks for k, v in d.items()}))
    for tag, ks in CH.items(): T.append((tag, "nonlinear", 1.0, S, ks))
    for t in (.05, .1, .25, .5, 1.0):
        for z in (0, 1):
            for sr in (False, True): T.append(("%s, %s" % ("stochastic" if sr else "nearest", "noise" if z else "no noise"), "synthetic", t, S, dict(fmt="binary16", sr=sr, s0=.008*z, s1=.05*z)))
    return T
def contraction_check(S=2000):
    """Largest d(T(P),T(Q)) / (q d(P,Q)) over random pairs in the ball (Theorem 2)."""
    out = {}
    for nm in PROBS:
        pb = PROBS[nm](n=20, p=4); rng = np.random.default_rng(SEED); w = 0
        def pt():
            W = rng.normal(size=(20, 4)) if rng.random() < .5 else np.outer(rng.normal(size=20), rng.normal(size=4))
            W -= pb.Xs @ (pb.Xs.T @ W); return expm(pb.Xs, W*rng.uniform(0, R0)/nf(W))
        for t in range(S):
            eta = rng.choice([.25, 1., 1.5])/pb.L; q = constants(pb, eta, R0)[2]; P, Q = pt(), pt()
            st = lambda X: (lambda G: orth(X + eta*(G - X @ (X.T @ G))))(pb.psi(X)); w = max(w, geo(st(P), st(Q))/(q*geo(P, Q)))
        out[nm] = w
    return out
def bench(pb, eta, r0, K, seed, fmt, ortho, s0, s1=.05):
    """One run timed without the bound evaluation: final projector distance, iterations to r0/10, seconds, diverged."""
    import time
    rng = np.random.default_rng([SEED, seed, 7]); n, p = pb.n, pb.p; W = rng.normal(size=(n, p)); W -= pb.Xs @ (pb.Xs.T @ W)
    X = quant(expm(pb.Xs, W*(r0/2)/nf(W)), fmt); sec = 0.0; hit = None; kind, val = ortho; sweeps = 0
    for k in range(K):
        E = rng.normal(size=(n, p)); G0 = pb.psi(X); E *= math.sqrt(s0**2 + s1**2*nf(G0 - X @ (X.T @ G0))**2)/nf(E); t = time.perf_counter()
        H = E - pb.psi(X); Y = X - eta*quant(H - X @ (X.T @ H), fmt)
        if (kind == "every" and (k+1) % val == 0) or (kind == "gate" and drift(Y) > val): Y = sweep(Y); sweeps += 1
        X = quant(Y, fmt); sec += time.perf_counter() - t
        if drift(X) >= 1 or not np.isfinite(X).all(): return np.nan, np.nan, sec, 1, sweeps
        if hit is None and chord(pb.Xs, orth(X)) <= r0/10: hit = k+1
    return chord(pb.Xs, orth(X)), (np.nan if hit is None else hit), sec, 0, sweeps
def coarsest(limit):
    """Coarsest number format whose unit roundoff meets the rule."""
    return next((f for f in ("bfloat16", "binary16", "float32") if FMT[f] <= limit), "float64")
def benchmark(name, pb, r0=R0, K=100, S=30, s0=None):
    """Template Table 2: fixed-schedule gradient descent against the error-budget rule."""
    eta = 1/pb.L; ru = rule(pb, eta, r0); s0 = ru["e"] if s0 is None else s0; out = []
    for lab, fmt, o in (("RGD, float64, sweep every step", "float64", ("every", 1)), ("RGD, float32, sweep every step", "float32", ("every", 1)), ("Error-budget rule", coarsest(ru["u"]), ("gate", ru["gate"]))):
        A = np.array([bench(pb, eta, r0, K, s, fmt, o, s0) for s in range(S)], float); ok = A[:, 3] == 0
        out.append(dict(problem=name, method=lab, format=fmt, runs=S, steps=K, noise=s0, final_mean=A[ok, 0].mean(), final_sd=A[ok, 0].std(ddof=1) if ok.sum() > 1 else np.nan, final_median=np.median(A[ok, 0]),
            iterations_mean=np.nanmean(A[ok, 1]) if np.isfinite(A[ok, 1]).any() else np.nan, reached=int(np.isfinite(A[ok, 1]).sum()), seconds_mean=A[:, 2].mean(), sweeps_mean=A[:, 4].mean(), diverged=int(A[:, 3].sum())))
    return out
def lemma2_check(S=2000, h=1e-3):
    """Largest ratio of the second derivative (finite differences) to the bound of Lemma 2."""
    rng = np.random.default_rng(SEED); r = []
    for t in range(S):
        n, p = ((8, 3), (12, 4), (3, 1), (6, 2), (2, 1))[t % 5]; Q = orth(rng.normal(size=(n, p))); hor = lambda M: M - Q @ (Q.T @ M)
        V = hor(rng.normal(size=(n, p))); V *= rng.uniform(0, 1)/np.linalg.norm(V, 2); N = hor(rng.normal(size=(n, p))); N /= nf(N); W = hor(rng.normal(size=(n, p)))
        z = expm(Q, W*rng.uniform(.02, .7)/nf(W)); f = lambda a: geo(z, orth(Q + V + a*N))**2/2; d = math.sqrt(2*f(0))
        if d < 1.4: r.append((f(h) - 2*f(0) + f(-h))/h**2/(1 + 2*d*min(.5, np.linalg.norm(V, 2))))
    return max(r), len(r)

if __name__ == "__main__":
    fmt = lambda v: v if isinstance(v, (str, int)) else float(v)
    res = dict(known=known_case(), derivative_error=derivative_check(), step_bound=step_bound_check(), lemma2=lemma2_check(), contraction=contraction_check())
    probs = {"synthetic": synthetic(), "digits": digits(3)}
    if len(sys.argv) == 3: probs[os.path.basename(sys.argv[1])] = from_data(np.load(sys.argv[1]).astype(float), int(sys.argv[2]))
    with open("trajectory_per_seed.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("problem channel seed max_deviation max_bound final_distance max_drift violations certified diverged".split())
        for nm, pb in probs.items():
            if pb.mu(R0) <= 0: print(nm, "has no certified ball of radius", R0); continue
            for c, kw in CH.items():
                for s, r in enumerate(many(pb, eta=1/pb.L, r0=R0, K=100, **kw)): w.writerow([nm, c, s+1, r["maxdev"], r["maxbound"], r["final"], r["maxD"], r["viol"], r["cert"], r["div"]])
    with open("sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("factor value q deviation deviation_sd bound ratio violations certified diverged".split())
        for f, v, q, s in sensitivity(): w.writerow([f, v, q, *s["dev"], s["bound"][0], s["ratio"], s["viol"], s["cert"], s["div"]])
    with open("orthonormalisation_rule.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("problem rule gate deviation deviation_sd final_distance sweeps max_drift violations diverged".split())
        for nm, lab, g, s in ortho_rule(): w.writerow([nm, lab, g, *s["dev"], s["final"][0], s["sweeps"], s["maxD"], s["viol"], s["div"]])
    with open("rounding_modes.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("format noise etaL rounding seeds final_mean final_sd violations diverged".split())
        with Pool() as pool: w.writerows(pool.map(rounding_mode_case, MODES, chunksize=1))
    T = benchmark("B1 synthetic", synthetic(), s0=.008) + benchmark("Digits", digits(3), s0=.008)
    with open("benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, T[0].keys()); w.writeheader(); w.writerows(T)
    with Pool() as pool: T = pool.map(tasks_case, tasks(), chunksize=1)
    with open("interactions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, T[0].keys()); w.writeheader(); w.writerows(T)
    T = mean_square_table()
    with open("mean_square.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, T[0].keys()); w.writeheader(); w.writerows(T)
    np.savetxt("curvature_grid.csv", curvature_grid(), delimiter=",", header="n,p,kappa2,trace,hs2,hs2_formula,kmax,kmax_formula,meanK_mc,meanK,varK_mc,varK", comments="")
    json.dump(res, open("validation.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
