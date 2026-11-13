"""Additional experiments: convergence curves with theoretical envelopes,
interaction contrasts across step sizes, and constants for overlays."""
import numpy as np, json, itertools, time
from lib import *
from sklearn.datasets import load_digits

t0 = time.time()
probs = {"spiked": (PCAProblem(spiked_data()), 4), "digits": (PCAProblem(load_digits().data.astype(float)), 5)}
res = {}

def consts(prob, k, batch, rng, n=2000):
    """Gamma (max ||H~||_F), Gamma_H, sigma0^2 at the optimum and nearby iterates."""
    X = prob.top(k)
    Hs = [prob.grad(X, batch, rng) for _ in range(n)] if batch else [prob.grad(X, None, rng)]
    H = -prob.A @ X
    Gam = max(np.linalg.norm(h) for h in Hs)
    sig0 = float(np.mean([np.linalg.norm(h - H) ** 2 for h in Hs])) if batch else 0.0
    GH = np.linalg.norm(prob.A, 2) * 1.225 * np.sqrt(k)
    return Gam, GH, sig0

# ---------- R2: convergence curves with envelopes (eta = 0.1, inside Thm 2-3 conditions)
eta, T, seeds = 0.1, 4000, 8
R2 = {}
for nm, (prob, k) in probs.items():
    rng = np.random.default_rng(5)
    Gam_s, GH, sig0 = consts(prob, k, 50, rng)
    Gam_d, _, _ = consts(prob, k, None, rng)
    curves = {}
    for N, S, G in itertools.product([0, 1], [0, 1], [0, 1]):
        fmt = "fp16" if N else "fp64"; batch = 50 if S else None; retr = "ns1" if G else "polar"
        E, D, g2, K = [], [], [], []
        for s in range(seeds):
            r = run(prob, k, eta, T, fmt, "RN", retr, batch=batch, seed=s, record_every=10)
            E.append(r["err"]); D.append(r["drift"]); g2.append(r["gexact"] ** 2); K.append(r["kappa"])
        E, D, g2, K = map(np.array, (E, D, g2, K))
        curves["".join(map(str, (N, S, G)))] = dict(
            err_med=np.median(E, 0).tolist(), err_q1=np.percentile(E, 25, 0).tolist(), err_q3=np.percentile(E, 75, 0).tolist(),
            drift_med=np.median(D, 0).tolist(), drift_q1=np.percentile(D, 25, 0).tolist(), drift_q3=np.percentile(D, 75, 0).tolist(),
            g2_runavg=np.mean(np.cumsum(g2, 1) / np.arange(1, g2.shape[1] + 1), 0).tolist(),
            kappa_max=float(K.max()))
    # theory constants
    L = 1.0
    f0 = float(np.mean([prob.f(np.linalg.qr(np.random.default_rng(1000 + s).standard_normal((prob.n, k)))[0]) for s in range(seeds)]))
    finf = float(-0.5 * np.sum(prob.evals[:k]) * 1.5)  # f >= -1/2 (1+D) sum_{i<=k} lambda_i with D <= 1/2
    env = {}
    for N, S in itertools.product([0, 1], [0, 1]):
        Gam = Gam_s if S else Gam_d
        s0 = sig0 if S else 0.0
        eps = (2 ** -11 if N else 2 ** -53) * 1.32 * np.sqrt(k)
        kb = 1.0
        a = 1 + 2.45 * eta * Gam; b = kb * eta ** 2 * Gam ** 2; rho = 3 * eps
        disc = 1 - 4 * a * b - 4 * a * a * rho
        dm = ((1 - 2 * a * b) - np.sqrt(disc)) / (2 * a * a) if disc >= 0 else None
        c = L * (1 + 0.11 * kb ** 2) + 0.75 * kb * GH
        CD = 1.215 * GH + 2.22 * L + 1.5 * eta * GH ** 2
        ok = dict(capped=bool(eta * Gam <= 0.25), step=bool(eta <= 1 / (2 * c)), inv=bool(disc >= 0))
        Ts = np.arange(1, T // 10 + 1) * 10
        bound = 2 * (f0 - finf) / (eta * Ts) + 2 * eta * c * s0 \
            + (2 / eta) * (CD * (dm if dm else np.nan) + GH * eps + 3 * L * eps ** 2)
        env[f"{N}{S}"] = dict(Gamma=Gam, sigma0sq=s0, eps=eps, a=a, b=b, rho=rho, d_minus=dm,
                              d_asym=(rho + b * b) * (1 + 2 * a * b), c=c, CD=CD, conditions=ok,
                              g2_bound=bound.tolist())
    R2[nm] = dict(curves=curves, env=env, GH=GH, f0=f0, finf=finf, eta=eta, T=T)
    print("R2", nm, time.time() - t0, flush=True)
res["R2"] = R2

# ---------- R1: interaction contrasts across step sizes
etas = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
R1 = {}
for nm, (prob, k) in probs.items():
    rows = []
    for eta in etas:
        T = int(min(10000, max(2000, 200 / eta)))
        for N, S, G in itertools.product([0, 1], [0, 1], [0, 1]):
            fmt = "fp16" if N else "fp64"; batch = 50 if S else None; retr = "ns1" if G else "polar"
            for s in range(6):
                r = run(prob, k, eta, T, fmt, "RN", retr, batch=batch, seed=s, record_every=10)
                m = max(1, len(r["err"]) // 5)
                rows.append(dict(eta=eta, N=N, S=S, G=G, seed=s, div=r["diverged"],
                                 err=float(r["err"][-m:].mean()) if not r["diverged"] else None,
                                 drift=float(r["drift"][-m:].mean()) if not r["diverged"] else None))
        print("R1", nm, eta, time.time() - t0, flush=True)
    R1[nm] = rows
res["R1"] = R1
res["R1_etas"] = etas

# step-sweep overlay constants: eigengaps
res["gaps"] = {nm: float(prob.evals[k - 1] - prob.evals[k]) for nm, (prob, k) in probs.items()}
json.dump(res, open("results/experiments_envelopes.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done", time.time() - t0)
