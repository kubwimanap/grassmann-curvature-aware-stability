import json, itertools, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

R = json.load(open("results/experiments.json"))
R2 = json.load(open("results/experiments_envelopes.json"))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "axes.titlesize": 10.5})
C = {"blue": "#2a6fb0", "orange": "#d9822b", "green": "#3c8d5a", "red": "#b8423b",
     "purple": "#7b5ea7", "gray": "#6b6b6b", "teal": "#2b8c8c"}

# ---------------- Figure 4 (upgraded): step sweep with predicted floors and edges
E3 = R["E3"]; gap = R2["gaps"]["spiked"]; k = 4
fig, ax = plt.subplots(figsize=(7.8, 4.9))
sty = {("fp64", "RN"): (C["gray"], "-", "o"), ("fp32", "RN"): (C["purple"], "-", "o"),
       ("fp16", "RN"): (C["blue"], "-", "s"), ("fp16", "SR"): (C["blue"], "--", "^"),
       ("bf16", "RN"): (C["orange"], "-", "s"), ("bf16", "SR"): (C["orange"], "--", "^")}
for key, (c, ls, m) in sty.items():
    rows = [r for r in E3 if (r["fmt"], r["mode"]) == key]
    x = [r["eta"] for r in rows if r["err"] is not None]; y = [r["err"] for r in rows if r["err"] is not None]
    ax.plot(x, y, color=c, ls=ls, marker=m, ms=4, lw=1.3, label=f"{key[0]} {key[1]} (observed)")
xx = np.logspace(-3, np.log10(1.5), 50)
for fmt, p, c in [("fp32", 24, C["purple"]), ("fp16", 11, C["blue"]), ("bf16", 8, C["orange"])]:
    ax.plot(xx, 2.0 ** -p * np.sqrt(k) / (2 * xx * gap), color=c, ls=":", lw=1.6)
ax.plot([], [], color="k", ls=":", lw=1.6, label="predicted RN floor u√k/(2ηδ)")
eta_hi = R2["R2"]["spiked"]["env"]["00"]
eta_th = min(0.25 / eta_hi["Gamma"], 1 / (2 * eta_hi["c"]))
ax.axvspan(1e-3, eta_th, color=C["green"], alpha=.07)
ax.axvline(eta_th, color=C["green"], lw=1.2, ls="--")
ax.text(eta_th * 1.08, 2e-5, f"theory edge\nη = {eta_th:.2f}\n(Thms 2–3)", color=C["green"], fontsize=8)
ax.axvline(2.0, color=C["red"], lw=1.2, ls="--"); ax.text(1.9, 2e-5, "observed\ndivergence\nη = 2", color=C["red"], fontsize=8, ha="right")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-8, 5)
ax.set_xlabel("step size η"); ax.set_ylabel("final subspace error ‖sin Θ‖_F")
ax.set_title("Step-size interval: rounding sets the lower edge, orthogonalization the upper edge")
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
fig.tight_layout(); fig.savefig("figs/fig4_stepsweep.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 5 (new): convergence curves with theoretical envelopes
cols = {"00": (C["gray"], "ideal arithmetic, full gradient"), "10": (C["blue"], "N: fp16 RN"),
        "01": (C["orange"], "S: minibatch b = 50"), "11": (C["red"], "N + S")}
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2))
for row, nm in enumerate(["spiked", "digits"]):
    D = R2["R2"][nm]; cur = D["curves"]; env = D["env"]; T = D["T"]
    it = np.arange(1, T // 10 + 1) * 10
    ax = axs[row, 0]
    for ns, (c, lab) in cols.items():
        for g, ls in [("1", "-"), ("0", "--")]:
            cv = cur[ns + g]
            ax.plot(it, np.maximum(cv["err_med"], 1e-9), color=c, ls=ls, lw=1.2, label=lab if g == "1" else None)
            ax.fill_between(it, np.maximum(cv["err_q1"], 1e-9), np.maximum(cv["err_q3"], 1e-9), color=c, alpha=.12)
    ax.set_yscale("log"); ax.set_title(f"({'ad'[row]}) {nm}: subspace error"); ax.set_ylabel("median ‖sin Θ‖_F (IQR)")
    if row == 0:
        ax.legend(fontsize=7.5, frameon=False, loc="center right")
        ax.text(0.98, 0.98, "solid: Newton–Schulz (G)\ndashed: exact polar", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    ax = axs[row, 1]
    for ns, (c, lab) in cols.items():
        cv = cur[ns + "1"]
        ax.plot(it, np.maximum(cv["drift_med"], 1e-17), color=c, lw=1.2)
        dm = env[ns]["d_minus"]
        ax.axhline(dm, color=c, ls=":", lw=1.4)
    ax.set_yscale("log"); ax.set_title(f"({'be'[row]}) {nm}: drift with G, and level d₋ (Thm 2)")
    ax.set_ylabel("median drift D_t"); ax.set_ylim(1e-17, 0.05)
    ax = axs[row, 2]
    for ns, (c, lab) in cols.items():
        cv = cur[ns + "1"]
        ax.plot(it, cv["g2_runavg"], color=c, lw=1.4)
        ax.plot(it, env[ns]["g2_bound"], color=c, ls=":", lw=1.4)
    ax.set_yscale("log"); ax.set_title(f"({'cf'[row]}) {nm}: (1/T)Σ‖g_t‖² and Corollary 1 bound")
    ax.set_ylabel("running mean of ‖g_t‖_F²")
    if row == 0:
        ax.plot([], [], color="k", lw=1.4, label="observed"); ax.plot([], [], color="k", ls=":", lw=1.4, label="Corollary 1 bound")
        ax.legend(fontsize=7.5, frameon=False)
    for a in axs[row]: a.set_xlabel("iteration t")
fig.tight_layout(); fig.savefig("figs/fig5_convergence.png"); plt.close(fig)

# ---------------- Figure 6 (new): interaction-contrast heatmap across step sizes
etas = R2["R1_etas"]
pairs = [("N×S", (1, 1, 0), (1, 0, 0), (0, 1, 0)), ("N×G", (1, 0, 1), (1, 0, 0), (0, 0, 1)), ("S×G", (0, 1, 1), (0, 1, 0), (0, 0, 1))]
def cell(rows, eta, key, combo, a, b, B=1000, rng=np.random.default_rng(0)):
    def arr(c):
        v = sorted([(r["seed"], r[key]) for r in rows if r["eta"] == eta and (r["N"], r["S"], r["G"]) == c])
        return np.array([x[1] if x[1] is not None else np.nan for x in v])
    I0, AB, A, Bv = arr((0, 0, 0)), arr(combo), arr(a), arr(b)
    if np.isnan(np.concatenate([I0, AB, A, Bv])).any():
        return np.nan, np.nan, False
    def st(ix):
        e = lambda x: x[ix].mean() - I0[ix].mean()
        return e(AB) - e(A) - e(Bv), abs(e(A)) + abs(e(Bv))
    n = len(I0); I, den = st(np.arange(n))
    boots = [st(rng.integers(0, n, n))[0] for _ in range(B)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sig = (lo > 0) or (hi < 0)
    return I, I / max(den, 1e-300), sig
fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2), gridspec_kw={"hspace": 0.45})
for i, nm in enumerate(["spiked", "digits"]):
    rows = R2["R1"][nm]
    for j, key in enumerate(["err", "drift"]):
        ax = axs[i, j]
        M = np.full((3, len(etas)), np.nan); TXT = [[""] * len(etas) for _ in range(3)]
        for pi, (lab, combo, a, b) in enumerate(pairs):
            for ei, eta in enumerate(etas):
                I, nu, sig = cell(rows, eta, key, combo, a, b)
                M[pi, ei] = np.sign(nu) * min(1.0, np.log10(1 + abs(nu)) / np.log10(11)) if np.isfinite(nu) else np.nan
                if np.isfinite(nu):
                    TXT[pi][ei] = (f"{nu:+.2f}" if abs(nu) < 10 else f"I={I:.1e}") + ("" if sig else "\n(n.s.)")
        im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
        for pi in range(3):
            for ei in range(len(etas)):
                ax.text(ei, pi, TXT[pi][ei], ha="center", va="center", fontsize=7.2,
                        color="white" if abs(M[pi, ei]) > .6 else "black")
        ax.set_xticks(range(len(etas))); ax.set_xticklabels([f"{e:g}" for e in etas]); ax.set_yticks(range(3))
        ax.set_yticklabels([p[0] for p in pairs]); ax.set_xlabel("step size η")
        ax.set_title(f"{nm}: {'subspace error' if key == 'err' else 'orthonormality drift'}")
        env = R2["R2"][nm]["env"]
        th = min(0.25 / env["01"]["Gamma"], 1 / (2 * env["01"]["c"]))
        pos = np.interp(np.log(th), np.log(etas), np.arange(len(etas)))
        ax.axvline(pos, color="k", ls="--", lw=1.1)
        for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
cb.set_label("normalised contrast ν = I / (|e_A| + |e_B|)\n(log-compressed; blue sub-, red super-additive)")
fig.savefig("figs/fig6_interactions.png", bbox_inches="tight"); plt.close(fig)
print("ok", eta_th)
