import json, itertools, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = json.load(open("results/experiments.json"))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "axes.titlesize": 10.5})
C = {"blue": "#2a6fb0", "orange": "#d9822b", "green": "#3c8d5a", "red": "#b8423b",
     "purple": "#7b5ea7", "gray": "#6b6b6b", "teal": "#2b8c8c"}

# ---------------- Figure 1: framework -------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.25, 4.95)
def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=col + "22", ec=col, lw=1.4))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, weight="bold", color="#1d1d1d")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.6, color="#333")
box(0.1, 3.2, 2.5, 1.1, "Stochastic (S)", "minibatch noise ξ\nE[ξ|F]=0, MD1 variance", C["orange"])
box(0.1, 1.75, 2.5, 1.1, "Numerical (N)", "storage rounding Δ\n‖Δ‖_F ≤ ε, RN or SR", C["blue"])
box(0.1, 0.3, 2.5, 1.1, "Geometric (G)", "Newton–Schulz map N_q\ninstead of exact polar", C["green"])
box(3.35, 1.55, 2.9, 1.6, "Composite step (Lemma 2)", "E_Y = E + η(EXᵀH̃+H̃ᵀXE)\n      + η² GᵀG\nX⁺ = N_q(Y) + Δ", C["purple"])
box(7.0, 2.55, 2.85, 1.25, "Drift stability (Thm 1–2)", "D⁺ ≤ φ(aD + b) + ρ\ninvariant level d₋ ≤ b + 2ρ", C["red"])
box(7.0, 0.6, 2.85, 1.25, "Expected descent (Thm 3)", "step limit and floors\nscale with κ̄, σ, ε", C["red"])
for y in [3.75, 2.3, 0.85]:
    ax.annotate("", xy=(3.33, 2.35), xytext=(2.62, y), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
ax.annotate("", xy=(6.98, 3.15), xytext=(6.27, 2.6), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
ax.annotate("", xy=(6.98, 1.25), xytext=(6.27, 2.1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
ax.text(4.8, 4.72, "Directional factor κ(G) = ‖GᵀG‖_F / ‖G‖_F²  = normal curvature of the polar curve",
        ha="center", fontsize=9, style="italic", color=C["teal"])
ax.annotate("", xy=(4.8, 3.17), xytext=(4.8, 4.6), arrowprops=dict(arrowstyle="-|>", ls="--", color=C["teal"], lw=1.2))
ax.text(4.8, -0.15, "Curvature is a modulator of propagation, not a fourth error source", ha="center",
        fontsize=8.6, color=C["gray"])
fig.savefig("figs/fig1_framework.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 2: Lemma 2 kappa exactness, NS contraction --------
E1 = R["E1"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
cols = [C["blue"], C["orange"], C["green"], C["red"]]
for r, c in zip([1, 2, 3, 4], cols):
    pts = [p for p in E1["kappa_scatter"] if p["rank"] == r]
    axs[0].scatter([p["pred"] for p in pts], [p["actual"] for p in pts], s=12, color=c, alpha=.8,
                   label=f"rank {r}  (κ≈{np.mean([p['kappa'] for p in pts]):.2f})")
lim = [1e-5, 1]
axs[0].plot(lim, lim, color="k", lw=.8, ls="--"); axs[0].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel("η² κ(G) ‖G‖_F²  (Lemma 2 prediction)"); axs[0].set_ylabel("measured drift ‖YᵀY − I‖_F")
axs[0].set_title("(a) Pre-orthogonalisation drift is exactly η²κ‖G‖²"); axs[0].legend(fontsize=8, frameon=False)
D = np.array([p["D"] for p in E1["ns"]]); D1 = np.array([p["D1"] for p in E1["ns"]]); D2 = np.array([p["D2"] for p in E1["ns"]])
axs[1].scatter(D, D1, s=8, color=C["blue"], label="one Newton–Schulz step")
axs[1].scatter(D, D2, s=8, color=C["green"], label="two steps")
dd = np.logspace(-6, 0, 100)
axs[1].plot(dd, .75 * dd ** 2 + .25 * dd ** 3, color="k", lw=1, label="bound φ(D)=¾D²+¼D³")
axs[1].plot(dd, dd, color=C["gray"], lw=.8, ls=":", label="no correction (D⁺ = D)")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_ylim(1e-17, 2)
axs[1].set_xlabel("drift before correction D"); axs[1].set_ylabel("drift after correction D⁺")
axs[1].set_title("(b) Newton–Schulz squares the drift (Lemma 1)"); axs[1].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("figs/fig2_lemmas.png"); plt.close(fig)

# ---------------- Figure 3: drift trajectories -----------------------------
E2 = R["E2"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, b, ttl in [(axs[0], "None", "(a) full gradient, fp16 RN storage"), (axs[1], "50", "(b) minibatch b = 50, fp16 RN storage")]:
    for retr, c, lab in [("polar", C["blue"], "exact polar"), ("ns1", C["green"], "one Newton–Schulz step"), ("none", C["red"], "no re-orthogonalisation")]:
        d = np.array(E2[f"{b}_{retr}"]["drift"])
        ax.plot(np.arange(len(d)), np.maximum(d, 1e-17), color=c, lw=1, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("iteration t"); ax.set_title(ttl)
    ax.axhline(2 ** -11 * 1.32 * 2 * 3, color=C["gray"], ls="--", lw=.8)
axs[0].set_ylabel("orthonormality drift D_t"); axs[0].legend(fontsize=8, frameon=False)
axs[0].text(10, 2 ** -11 * 7.92 * 1.3, "3ε (rounding term of Thm 1)", fontsize=8, color=C["gray"])
fig.tight_layout(); fig.savefig("figs/fig3_drift.png"); plt.close(fig)

# ---------------- Figure 4: step-size sweep -------------------------------
E3 = R["E3"]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
sty = {("fp64", "RN"): (C["gray"], "-", "o"), ("fp32", "RN"): (C["purple"], "-", "o"),
       ("fp16", "RN"): (C["blue"], "-", "s"), ("fp16", "SR"): (C["blue"], "--", "^"),
       ("bf16", "RN"): (C["orange"], "-", "s"), ("bf16", "SR"): (C["orange"], "--", "^")}
for key, (c, ls, m) in sty.items():
    rows = [r for r in E3 if (r["fmt"], r["mode"]) == key]
    x = [r["eta"] for r in rows if r["err"] is not None]; y = [r["err"] for r in rows if r["err"] is not None]
    ax.plot(x, y, color=c, ls=ls, marker=m, ms=4, lw=1.3, label=f"{key[0]} {key[1]}")
ax.axvline(2.0, color=C["red"], lw=1, ls=":"); ax.text(2.05, 2e-6, "all diverge\n(η = 2)", color=C["red"], fontsize=8)
xx = np.array([0.01, 1.0]); ax.plot(xx, 4.3e-3 * 0.2 / xx * 1.6, color="k", lw=.8, ls=":")
ax.text(0.012, 0.13, "slope −1 (floor ∝ u/η)", fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("step size η"); ax.set_ylabel("final subspace error ‖sin Θ‖_F")
ax.set_title("Lower edge set by rounding (RN), upper edge by retraction")
ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig("figs/fig4_stepsweep.png"); plt.close(fig)

# ---------------- Figure 5: factorial ---------------------------------------
def summarize(rows, key):
    out = {}
    for N, S, G in itertools.product([0, 1], [0, 1], [0, 1]):
        v = np.array([r[key] for r in rows if (r["N"], r["S"], r["G"]) == (N, S, G)])
        out[(N, S, G)] = v
    return out
labs = ["ideal", "G", "S", "S+G", "N", "N+G", "N+S", "N+S+G"]
order = list(itertools.product([0, 1], [0, 1], [0, 1]))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
for ax, key, ttl in [(axs[0], "err", "(a) subspace error"), (axs[1], "drift", "(b) orthonormality drift")]:
    for j, (nm, mk, off) in enumerate([("E4_spiked", "o", -0.15), ("E4_digits", "s", 0.15)]):
        s = summarize(R[nm], key)
        m = [max(s[o].mean(), 1e-17) for o in order]
        sd = [s[o].std() for o in order]
        ax.bar(np.arange(8) + off, m, width=0.3, color=[C["blue"], C["teal"]][j], alpha=.85,
               label="spiked (n=50, k=4)" if j == 0 else "digits (n=64, k=5)")
    ax.set_yscale("log"); ax.set_xticks(range(8)); ax.set_xticklabels(labs, rotation=35, fontsize=8.5); ax.set_title(ttl)
axs[0].legend(fontsize=8, frameon=False); axs[0].set_ylabel("mean over last 20% of iterations")
fig.tight_layout(); fig.savefig("figs/figA1_factorial.png"); plt.close(fig)

# ---------------- Figure 6: stability edges and Theorem 2 region -------------
E5 = R["E5"]; E6 = R["E6"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
emax = [next(r["eta_max_emp"] for r in E5 if (r["N"], r["S"], r["G"]) == o) for o in order]
bars = axs[0].bar(range(8), emax, color=[C["green"] if o[2] else C["gray"] for o in order])
axs[0].set_xticks(range(8)); axs[0].set_xticklabels(labs, rotation=35, fontsize=8.5)
axs[0].set_ylabel("largest stable η on grid"); axs[0].set_title("(a) Empirical stability edge (5 seeds, ≥3.0 = grid max)")
for i, v in enumerate(emax): axs[0].text(i, v + 0.05, f"{v:g}", ha="center", fontsize=8)
xs = np.array(E6["xs"]); eps = np.array(E6["eps"])
for kb, c, ls in [("1.0", C["red"], "-"), ("0.5", C["blue"], "--")]:
    M = np.array(E6["regions"][kb])
    edge = [xs[row > 0].max() if row.any() else 0 for row in M]
    axs[1].plot(edge, eps, color=c, ls=ls, lw=1.6, label=f"invariance edge, κ̄ = {kb}")
axs[1].axvline(0.25, color="k", lw=.9, ls=":"); axs[1].text(0.255, 2e-8, "cap ηΓ ≤ ¼\n(used in proofs)", fontsize=8)
for fmt, e, c in [("fp32", 2 ** -24 * 2.64, C["purple"]), ("fp16", 2 ** -11 * 2.64, C["blue"]), ("bf16", 2 ** -8 * 2.64, C["orange"])]:
    axs[1].axhline(e, color=c, lw=.7, alpha=.7); axs[1].text(0.005, e * 1.3, fmt, fontsize=8, color=c)
axs[1].set_yscale("log"); axs[1].set_xlabel("x = ηΓ"); axs[1].set_ylabel("rounding level ε")
axs[1].set_title("(b) Theorem 2 condition 4a(b + aρ) ≤ 1"); axs[1].legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("figs/fig7_stability.png"); plt.close(fig)

# ---------------- Figure 7: kappa along trajectories ------------------------
K = R["kappa_traj"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, nm in zip(axs, ["spiked", "digits"]):
    ax.plot(K[nm]["det"], color=C["purple"], lw=1, label="full gradient")
    ax.plot(K[nm]["stoch"], color=C["orange"], lw=.6, alpha=.7, label="minibatch b = 50")
    ax.axhline(K[nm]["floor"], color="k", ls=":", lw=.8); ax.axhline(1, color="k", ls=":", lw=.8)
    ax.set_title(f"{nm}: κ(G_t) along the run"); ax.set_xlabel("iteration t")
axs[0].set_ylabel("κ(G_t)"); axs[0].legend(fontsize=8, frameon=False)
axs[0].text(2000, K["spiked"]["floor"] - 0.04, "1/√k (generic)", fontsize=8)
fig.tight_layout(); fig.savefig("figs/fig8_kappa.png"); plt.close(fig)

# ---------------- tables: interaction contrasts --------------------------
def contrasts(rows, key, B=4000, seed=0):
    s = summarize(rows, key)
    n = len(s[(0, 0, 0)])
    rng = np.random.default_rng(seed)
    def stat(idx):
        mm = {o: s[o][idx].mean() for o in order}
        e = {o: mm[o] - mm[(0, 0, 0)] for o in order}
        return dict(NS=e[(1, 1, 0)] - e[(1, 0, 0)] - e[(0, 1, 0)],
                    NG=e[(1, 0, 1)] - e[(1, 0, 0)] - e[(0, 0, 1)],
                    SG=e[(0, 1, 1)] - e[(0, 1, 0)] - e[(0, 0, 1)],
                    NSG=e[(1, 1, 1)] - e[(1, 0, 0)] - e[(0, 1, 0)] - e[(0, 0, 1)],
                    eN=e[(1, 0, 0)], eS=e[(0, 1, 0)], eG=e[(0, 0, 1)])
    point = stat(np.arange(n))
    boots = [stat(rng.integers(0, n, n)) for _ in range(B)]
    ci = {k: (float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5))) for k in point}
    return {k: dict(est=float(point[k]), lo=ci[k][0], hi=ci[k][1]) for k in point}

tabs = {}
for nm in ["E4_spiked", "E4_digits"]:
    tabs[nm] = {"err": contrasts(R[nm], "err"), "drift": contrasts(R[nm], "drift")}
    for key in ["err", "drift"]:
        s = summarize(R[nm], key)
        tabs[nm][key + "_means"] = {"".join(map(str, o)): (float(s[o].mean()), float(s[o].std())) for o in order}
json.dump(tabs, open("results/tables.json", "w"), indent=1)
print(json.dumps(tabs, indent=1)[:4000])
