"""Numerical checks of Lemmas 1-4 and Theorems 1-3 (random instances)."""
import numpy as np, json
from lib import *

rng = np.random.default_rng(7)
out = {}

# Lemma 1: N(Y)^T N(Y) - I = -3/4 E^2 + 1/4 E^3 exactly
errs = []
for _ in range(500):
    n, k = rng.integers(10, 60), rng.integers(1, 8)
    Y = np.linalg.qr(rng.standard_normal((n, k)))[0] @ (np.eye(k) + 0.3 * rng.standard_normal((k, k)) * rng.random())
    E = Y.T @ Y - np.eye(k)
    Nn = newton_schulz(Y, 1)
    lhs = Nn.T @ Nn - np.eye(k)
    rhs = -0.75 * E @ E + 0.25 * E @ E @ E
    errs.append(np.linalg.norm(lhs - rhs) / max(1e-300, np.linalg.norm(E) ** 2))
out["lemma1_max_rel_residual"] = float(max(errs))

# Lemma 2: E_Y = E + eta(E X^T Ht + Ht^T X E) + eta^2 G^T G
errs = []
for _ in range(500):
    n, k = 40, 4
    X = np.linalg.qr(rng.standard_normal((n, k)))[0] @ (np.eye(k) + 0.1 * rng.standard_normal((k, k)))
    Ht = rng.standard_normal((n, k)); eta = rng.random()
    G = Ht - X @ (X.T @ Ht); E = X.T @ X - np.eye(k); Y = X - eta * G
    EY = Y.T @ Y - np.eye(k)
    pred = E + eta * (E @ X.T @ Ht + Ht.T @ X @ E) + eta ** 2 * G.T @ G
    errs.append(np.linalg.norm(EY - pred) / np.linalg.norm(EY))
out["lemma2_max_rel_residual"] = float(max(errs))

# Lemma 3: kappa range; rank-one equality
ks = []
for r in range(1, 7):
    V = rng.standard_normal((30, r)) @ rng.standard_normal((r, 6))
    ks.append((r, kappa(V), 1 / np.sqrt(r)))
out["lemma3_kappa_rank"] = ks

# Lemma 4: RN stagnation |delta| < u|x|/2 ; dithering
fails = 0
for fmt in ["fp16", "bf16"]:
    u = unit_roundoff(fmt)
    x = quantize(rng.standard_normal(200000), fmt, "RN", rng)
    d = (rng.random(x.size) * 0.999) * 0.5 * u * np.abs(x) * np.sign(rng.standard_normal(x.size))
    fails += int(np.sum(quantize(x + d, fmt, "RN", rng) != x))
out["lemma4_RN_stagnation_violations"] = fails
# SR unbiasedness on a fixed value
xv = np.full(400000, 1.0 + 0.3 * 2 ** -11)
out["lemma4_SR_mean_error_fp16"] = float(abs(quantize(xv, "fp16", "SR", rng).mean() - xv[0]) / 2 ** -11)

# Theorem 1 (one-step drift bound, q=1, with rounding): check on random states
viol, ratios = 0, []
for _ in range(3000):
    n, k = 40, 4
    D0 = 0.3 * rng.random()
    S = rng.standard_normal((k, k)); S = (S + S.T); S *= D0 / np.linalg.norm(S)
    w, V = np.linalg.eigh(np.eye(k) + S)
    X = np.linalg.qr(rng.standard_normal((n, k)))[0] @ V @ np.diag(np.sqrt(w)) @ V.T
    Ht = rng.standard_normal((n, k)) * rng.random() * 2
    G = Ht - X @ (X.T @ Ht)
    eta = 0.25 / np.linalg.norm(Ht) * rng.random()
    Z = newton_schulz(X - eta * G, 1)
    fmt = ["fp16", "bf16", "fp32"][rng.integers(3)]
    Xp = quantize(Z, fmt, "RN", rng)
    eps = np.linalg.norm(Xp - Z)
    D = drift(X)
    a_term = D * (1 + 2 * np.linalg.norm(X, 2) * np.linalg.norm(Ht, 2)) + eta ** 2 * kappa(G) * np.linalg.norm(G) ** 2
    phi = 0.75 * a_term ** 2 + 0.25 * a_term ** 3
    bound = phi + 2 * np.linalg.norm(Z, 2) * eps + eps ** 2
    actual = drift(Xp)
    viol += int(actual > bound * (1 + 1e-12))
    ratios.append(actual / bound)
out["thm1_violations"] = viol
out["thm1_actual_over_bound_median"] = float(np.median(ratios))

# Theorem 3 (expected descent) Monte Carlo on PCA with minibatch noise
prob = PCAProblem(spiked_data())
L = 1.0
viol3, gaps = 0, []
for trial in range(200):
    k = 4
    D0 = 0.2 * rng.random()
    S = rng.standard_normal((k, k)); S = (S + S.T); S *= D0 / np.linalg.norm(S)
    w, V = np.linalg.eigh(np.eye(k) + S)
    X = np.linalg.qr(rng.standard_normal((prob.n, k)))[0] @ V @ np.diag(np.sqrt(w)) @ V.T
    b = 20
    H = -prob.A @ X
    g = H - X @ (X.T @ H)
    # moments of the minibatch noise at X (MC)
    samples = [prob.grad(X, b, rng) for _ in range(400)]
    Gam = max(np.linalg.norm(s) for s in samples) * 1.05
    sig2 = np.mean([np.linalg.norm(s - H) ** 2 for s in samples])
    sigma0sq, sigma1sq = sig2, 0.0
    eta = 0.25 / Gam * rng.random()
    eps = 2 ** -11 * 1.32 * np.sqrt(k)  # fp16 RN storage bound
    GH = np.linalg.norm(H)
    Gs = [s - X @ (X.T @ s) for s in samples]
    kbar = max(kappa(Gi) for Gi in Gs)
    D = drift(X)
    c = L * (1 + 0.11 * kbar ** 2) + 0.75 * kbar * GH
    CD = 1.215 * GH + 2.22 * L + 1.5 * eta * GH ** 2
    rhs = prob.f(X) - eta * (1 - eta * c * (1 + sigma1sq)) * np.linalg.norm(g) ** 2 + eta ** 2 * c * sigma0sq + CD * D + GH * eps + 3 * L * eps ** 2
    vals = []
    for s in samples:
        Gi = s - X @ (X.T @ s)
        Z = newton_schulz(X - eta * Gi, 1)
        vals.append(prob.f(quantize(Z, "fp16", "RN", rng)))
    lhs = np.mean(vals)
    viol3 += int(lhs > rhs + 1e-9)
    gaps.append(rhs - lhs)
out["thm3_violations"] = viol3
out["thm3_min_slack"] = float(min(gaps))
json.dump(out, open("results/theory_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
