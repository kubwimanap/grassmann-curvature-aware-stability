"""All experiments for the manuscript. Outputs JSON/CSV in results/."""
import numpy as np, json, itertools, csv, time, sys
from lib import *

OUT = "results/"
t0 = time.time()
spk = PCAProblem(spiked_data())
from sklearn.datasets import load_digits
dig = PCAProblem(load_digits().data.astype(float))
res = {}

# ---------- E1: Lemma 2 exactness in kappa and NS contraction -------------
rng = np.random.default_rng(11)
e1 = []
for r in [1, 2, 3, 4]:
    for _ in range(60):
        n, k = 50, 4
        X = np.linalg.qr(rng.standard_normal((n, k)))[0]
        B = rng.standard_normal((n, r)) @ rng.standard_normal((r, k))
        G = B - X @ (X.T @ B)
        G /= np.linalg.norm(G)
        eta = 10 ** rng.uniform(-2, -0.3)
        EY = drift(X - eta * G)
        e1.append(dict(rank=r, kappa=kappa(G), pred=eta ** 2 * kappa(G), actual=EY))
e1b = []
for _ in range(400):
    k = 4
    D0 = 10 ** rng.uniform(-6, -0.1)
    S = rng.standard_normal((k, k)); S = S + S.T; S *= D0 / np.linalg.norm(S)
    w, V = np.linalg.eigh(np.eye(k) + S)
    Y = np.linalg.qr(rng.standard_normal((50, k)))[0] @ V @ np.diag(np.sqrt(w)) @ V.T
    e1b.append(dict(D=drift(Y), D1=drift(newton_schulz(Y, 1)), D2=drift(newton_schulz(Y, 2))))
res["E1"] = dict(kappa_scatter=e1, ns=e1b)
print("E1 done", time.time() - t0, flush=True)

# ---------- E2: drift trajectories (fp16 RN storage) ------------------------
e2 = {}
for batch in [None, 50]:
    for retr in ["polar", "ns1", "none"]:
        r = run(spk, 4, 0.2, 3000, "fp16", "RN", retr, batch=batch, seed=0, div_tol=10)
        e2[f"{batch}_{retr}"] = dict(drift=r["drift"].tolist(), err=r["err"].tolist())
# no-retraction drift growth under fp64 vs fp16 for reference
res["E2"] = e2
print("E2 done", time.time() - t0, flush=True)

# ---------- E3: step-size sweep across precisions --------------------------
etas = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0]
e3 = []
for fmt, mode in [("fp64", "RN"), ("fp32", "RN"), ("fp16", "RN"), ("fp16", "SR"), ("bf16", "RN"), ("bf16", "SR")]:
    for eta in etas:
        T = int(min(30000, max(1500, 60 / eta)))
        vals, dvs = [], 0
        for s in range(3):
            r = run(spk, 4, eta, T, fmt, mode, "ns1", batch=None, seed=s, record_every=max(1, T // 300))
            if r["diverged"]:
                dvs += 1
            else:
                vals.append(r["err"][-30:].mean())
        e3.append(dict(fmt=fmt, mode=mode, eta=eta, T=T, err=float(np.mean(vals)) if vals else None, div=dvs))
    print("E3", fmt, mode, time.time() - t0, flush=True)
res["E3"] = e3

# ---------- E4: factorial design, spiked + digits ---------------------------
def factorial(prob, k, eta, T, b, seeds):
    rows = []
    for N, S, G in itertools.product([0, 1], [0, 1], [0, 1]):
        fmt = "fp16" if N else "fp64"
        batch = b if S else None
        retr = "ns1" if G else "polar"
        for s in range(seeds):
            r = run(prob, k, eta, T, fmt, "RN", retr, batch=batch, seed=s, record_every=5)
            m = len(r["err"]) // 5
            rows.append(dict(N=N, S=S, G=G, seed=s, div=r["diverged"],
                             err=float(r["err"][-m:].mean()), drift=float(r["drift"][-m:].mean()),
                             kappa=float(np.median(r["kappa"][-m:])), gmax=float(r["gnorm"].max())))
    return rows

res["E4_spiked"] = factorial(spk, 4, 0.2, 3000, 50, 20)
print("E4 spiked", time.time() - t0, flush=True)
res["E4_digits"] = factorial(dig, 5, 0.2, 3000, 50, 10)
print("E4 digits", time.time() - t0, flush=True)

# ---------- E5: empirical stability edge for each configuration ------------
grid = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
e5 = []
for N, S, G in itertools.product([0, 1], [0, 1], [0, 1]):
    fmt = "fp16" if N else "fp64"; batch = 50 if S else None; retr = "ns1" if G else "polar"
    stable = []
    gam, kb = 0.0, 0.0
    for eta in grid:
        ok = True
        for s in range(5):
            r = run(spk, 4, eta, 1500, fmt, "RN", retr, batch=batch, seed=s, record_every=1)
            gam = max(gam, float(r["gnorm"].max()) if len(r["gnorm"]) else 0.0)
            kb = max(kb, float(r["kappa"].max()) if len(r["kappa"]) else 0.0)
            if r["diverged"]:
                ok = False; break
        stable.append(ok)
    emax = 0.0
    for eta, ok in zip(grid, stable):
        if ok: emax = eta
        else: break
    e5.append(dict(N=N, S=S, G=G, eta_max_emp=emax, stable=stable, kappa_max=kb))
res["E5"] = e5
res["E5_grid"] = grid
print("E5 done", time.time() - t0, flush=True)

# ---------- E6: Theorem 2 predicted edge (drift invariance) ----------------
def x_max(kbar, eps):
    # largest x = eta*Gamma <= 1/4 with 4a(b + a rho) <= 1, a = 1+2.45x, b = kbar x^2, rho = 3 eps
    xs = np.linspace(0, 0.25, 25001)
    a = 1 + 2.45 * xs
    ok = 4 * a * (kbar * xs ** 2 + a * 3 * eps) <= 1
    return float(xs[ok].max()) if ok.any() else 0.0

e6 = []
for fmt in ["fp64", "fp32", "bf16", "fp16"]:
    for kbar in [0.5, 0.75, 1.0]:
        eps = unit_roundoff(fmt) * 1.32 * np.sqrt(4)
        e6.append(dict(fmt=fmt, kbar=kbar, eps=eps, x_max=x_max(kbar, eps)))
# region map in (x, eps) for kbar values: unconstrained by the 1/4 cap
xs = np.linspace(0, 0.6, 301); epss = np.logspace(-8, -1, 141)
regions = {}
for kbar in [0.5, 1.0]:
    M = np.zeros((len(epss), len(xs)))
    for i, e in enumerate(epss):
        a = 1 + 2.45 * xs
        M[i] = (4 * a * (kbar * xs ** 2 + a * 3 * e) <= 1).astype(float)
    regions[str(kbar)] = M.tolist()
res["E6"] = dict(table=e6, xs=xs.tolist(), eps=epss.tolist(), regions=regions)

# predicted vs empirical for G=1 configs (spiked): Gamma from E5 runs (max ||G||_F as proxy lower bd of ||H~||)
cmp = []
for row in e5:
    if row["G"] == 1:
        fmt = "fp16" if row["N"] else "fp64"
        eps = unit_roundoff(fmt) * 1.32 * 2
        # Gamma: worst-case ||H~||_F <= ||A_b||_2 ||X||_F ; estimate by sampling
        rngg = np.random.default_rng(3)
        X = spk.top(4)
        Gam = max(np.linalg.norm(spk.grad(X, 50 if row["S"] else None, rngg)) for _ in range(500))
        xm = x_max(row["kappa_max"], eps)
        cmp.append(dict(N=row["N"], S=row["S"], Gamma=Gam, x_max=xm, eta_pred=xm / Gam, eta_emp=row["eta_max_emp"]))
res["E6_cmp"] = cmp
print("E6 done", time.time() - t0, flush=True)

# ---------- E7: kappa-adapted step vs fixed step near the edge --------------
e7 = []
for eta_bar in [0.5, 0.75, 1.0, 1.25]:
    for rule in ["fixed", "kappa"]:
        dv, errs, means = 0, [], []
        for s in range(10):
            if rule == "fixed":
                r = run(spk, 4, eta_bar, 1500, "fp16", "RN", "ns1", batch=50, seed=s)
                means.append(eta_bar)
            else:
                lam = 1.0
                # calibrate eta0 so that the mean step over a pilot run equals eta_bar
                pilot = run(spk, 4, eta_bar, 300, "fp16", "RN", "polar", batch=50, seed=100 + s)
                kb = float(np.mean(pilot["kappa"]))
                eta0 = eta_bar * (1 + lam * kb)
                r = run(spk, 4, None, 1500, "fp16", "RN", "ns1", batch=50, seed=s, kappa_rule=(eta0, lam))
                means.append(float(np.mean(eta0 / (1 + lam * r["kappa"]))) if len(r["kappa"]) else eta_bar)
            if r["diverged"]: dv += 1
            else: errs.append(float(r["err"][-200:].mean()))
        e7.append(dict(eta_bar=eta_bar, rule=rule, div=dv, err=float(np.mean(errs)) if errs else None, mean_eta=float(np.mean(means))))
res["E7"] = e7
print("E7 done", time.time() - t0, flush=True)

# kappa statistics along trajectories
kst = {}
for nm, prob, k in [("spiked", spk, 4), ("digits", dig, 5)]:
    r = run(prob, k, 0.2, 3000, "fp64", "RN", "polar", batch=50, seed=0)
    r2 = run(prob, k, 0.2, 3000, "fp64", "RN", "polar", batch=None, seed=0)
    kst[nm] = dict(stoch=r["kappa"].tolist(), det=r2["kappa"].tolist(), floor=1 / np.sqrt(k))
res["kappa_traj"] = kst
json.dump(res, open(OUT + "experiments.json", "w"))
print("ALL DONE", time.time() - t0)
