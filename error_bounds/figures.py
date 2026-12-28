"""Draws every figure of the paper from the CSV files in results/ and saves them in figures/.
Run after curvature_stability_experiments.py and real_data_trajectory_test.py:   python figures.py
Figures 1-4 are in the paper, S1 and S2 in the Supporting Information."""
import csv, math, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from curvature_stability_experiments import CH, R0, many, synthetic, digits, exp_contraction, exp_drift_step
HERE = os.path.dirname(os.path.abspath(__file__)); RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
RED, BLUE, GREY = "#B5541C", "#1F5FA8", "#444444"
rows = lambda f: list(csv.DictReader(open(os.path.join(RES, f))))
def letters(ax, dx=-.14):
    for a, l in zip(ax, "ab"): a.text(dx, 1.03, l, transform=a.transAxes, fontsize=10, fontweight="bold")
def save(fig, name): fig.savefig(os.path.join(FIG, name)); plt.close(fig); print("saved", name)
def step_axis(a, t):
    a.set_xscale("log"); a.set_xticks(t, ["%g" % v for v in t]); a.minorticks_off(); a.set_xlabel(r"Step size $\eta L$")
def value_axis(a, t): a.set_yscale("log"); a.set_yticks(t, ["%g" % v for v in t]); a.minorticks_off()

def figure_1():
    """Distance from the ideal trajectory and the worst-case bound during the iteration (30 seeds)."""
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3), sharey=True, layout="constrained"); k = np.arange(1, 101)
    for a, pb, ti in zip(ax, (synthetic(), digits(3)), ("Synthetic, Gr(100,10)", "Digits, Gr(64,3)")):
        for c, col, lab in (("N+S+G", "#D55E00", "All three"), ("N", "#0072B2", "Rounding only"), ("G", "#009E73", "Lazy orthonormalization only")):
            R = many(pb, eta=1/pb.L, r0=R0, K=100, **CH[c]); o = np.maximum(np.array([r["obs"] for r in R])[:, 1:], 1e-12); b = np.array([r["bd"] for r in R])[:, 1:]
            a.semilogy(k, np.median(o, 0), c=col, label=lab); a.fill_between(k, o.min(0), o.max(0), color=col, alpha=.25, lw=0); a.semilogy(k, np.maximum(np.median(b, 0), 1e-12), "--", c=col, lw=1)
        a.plot([], [], "--", c=GREY, label="Bound"); a.set_title(ti); a.set_xlabel("Iteration"); a.set_ylim(1e-8, .3)
    ax[0].set_ylabel("Distance from ideal trajectory"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4); letters(ax, -.1); save(fig, "figure_1.png")

def figure_2():
    """Real data. (a) CIFAR-10: deviation and both bounds. (b) Deviation divided by the ball radius against the eigengap."""
    if not os.path.exists(os.path.join(RES, "real_data_runs.csv")): return print("figure_2.png skipped: run real_data_trajectory_test.py first")
    C = [r for r in rows("real_data_curves.csv") if r["dataset"] == "CIFAR-10"]; c = lambda k: [float(r[k]) for r in C]; fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3), layout="constrained")
    for k, s, col, lab in (("bound_worst_case", "--", RED, "Worst-case bound"), ("bound_mean_square", "-.", BLUE, "Mean-square bound"), ("rms_deviation", "-", "#222222", "Deviation (root mean square)")): a.semilogy(c("step"), c(k), s, color=col, label=lab)
    a.set_ylim(5e-5, .2); a.set_xlabel("Iteration"); a.set_ylabel("Distance from ideal trajectory"); a.set_title("CIFAR-10, Gr(1024,10)"); a.legend(loc="upper left")
    gap = {r["item"]: float(r["gap"]) for r in rows("real_data_constants.csv")}; R = rows("real_data_runs.csv")
    for t, col, fill, lab in (("rule", BLUE, True, "Format chosen by the rule"), ("binary16", RED, False, "binary16")):
        for d, m in (("Digits", "s"), ("CIFAR-10", "D"), ("Hopkins 155", "o")):
            q = [r for r in R if r["dataset"] == d and r["test"] == t]; it = list(dict.fromkeys(r["item"] for r in q))
            b.plot([gap[i] for i in it], [np.mean([float(r["max_deviation"])/float(r["radius"]) for r in q if r["item"] == i]) for i in it], m, color=col, mfc=col if fill else "none", ms=5 if fill else 7, ls="none")
    h = [plt.Line2D([], [], marker="o", ls="none", color=BLUE, ms=5, label="Format chosen by the rule"), plt.Line2D([], [], marker="o", ls="none", color=RED, mfc="none", ms=6, label="binary16")]
    b.legend(handles=h, loc="lower right"); b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(3e-5, .6); b.set_ylim(2e-4, 2); b.set_title("Three real data sets")
    b.set_xlabel(r"Relative eigengap $\Delta/L$"); b.set_ylabel("Largest deviation / ball radius $r_0$")
    b.text(4e-4, .62, "Hopkins 155", color=GREY, ha="center"); b.text(8.7e-3, .32, "CIFAR-10", color=GREY, ha="center"); b.text(.227, .06, "Digits", color=GREY, ha="center"); letters((a, b), -.17); save(fig, "figure_2.png")

def figure_3():
    """(a) Deviation and both bounds against the step size. (b) Allowed unit roundoff against the eigengap."""
    T = [r for r in rows("mean_square.csv") if r["problem"] == "synthetic" and r["noise"] == "random direction"]; c = lambda k: [float(r[k]) for r in T]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9), layout="constrained"); x = c("etaL")
    for k, s, col, lab in (("bound_worst_case", "s--", RED, "Worst-case bound"), ("bound_mean_square", "^-.", BLUE, "Mean-square bound"), ("rms_dev", "o-", "#222222", "Deviation (root mean square)")): a.plot(x, c(k), s, color=col, label=lab)
    step_axis(a, [.1, .25, .5, 1, 1.5]); value_axis(a, [.002, .005, .01, .02, .05, .1]); a.set_ylim(2e-3, .3); a.set_xlim(.085, 1.8); a.set_ylabel("Distance from ideal trajectory"); a.legend(loc="upper left")
    d = np.logspace(-4, math.log10(.9), 200); dm = np.array([1e-4, 1e-3, 1e-2, .03, .1, .2574, .6]); f = 1/(4*math.sqrt(30)); r = np.linspace(1e-6, .78, 400000)
    b.plot(d, 2*d**1.5/(3*np.sqrt(3*(2+d)))*f, color=BLUE, label="Closed form"); b.plot(dm, [(r*(D*np.cos(r)**2 - np.sin(r)**2 - r**2)).max()*f for D in dm], "o", color="#222222", mfc="white", label="Best radius, numerically")
    for nm, u, xx in (("bfloat16", 2**-8, 1.2e-4), ("binary16", 2**-11, 1.2e-4), ("float32", 2**-24, .08)): b.axhline(u, color="#6B6B6B", lw=.8, ls=":"); b.text(xx, u*1.35, nm, color=GREY, va="bottom")
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(1e-10, .6); b.set_xlim(8e-5, 1.2); b.set_yticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1]); b.set_xlabel(r"Relative eigengap $\Delta/L$"); b.set_ylabel("Largest unit roundoff allowed"); b.legend(loc="lower right"); letters((a, b), -.17); save(fig, "figure_3.png")

def figure_4():
    """(a) Separate and combined errors at two step sizes. (b) Rounding mode, with and without noise."""
    R = rows("interactions.csv"); g = lambda tag, t, k: next(float(r[k]) for r in R if r["tag"] == tag and r["problem"] == "synthetic" and float(r["etaL"]) == t)
    lab = ["N", "S", "G", "N+S", "N+G", "S+G", "N+S+G"]; y = np.arange(7)[::-1]; vis = [l for l in lab if l != "G"]; fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.1), layout="constrained")
    for t, c, m, off in ((.05, RED, "s", .17), (1.0, BLUE, "o", -.17)):
        a.plot([g(l, t, "dev_mean") for l in vis], [y[lab.index(l)]+off for l in vis], m, color=c, ms=5, label=r"Measured, $\eta L=%g$" % t)
        for l, yy in zip(lab, y):
            if "+" in l: a.plot(sum(g(q, t, "dev_mean") for q in l.split("+")), yy+off, "|", color=c, ms=10, mew=1.6)
    assert max(g("G", t, "dev_mean") for t in (.05, 1.0)) < 1e-5
    a.plot([], [], "|", color=GREY, ms=9, mew=1.6, ls="none", label="Sum of separate errors"); a.text(6.2e-4, y[2], "below $10^{-5}$ at both steps", fontsize=7, va="center", color=GREY)
    a.set_yticks(y, ["Rounding (N)", "Noise (S)", "Lazy sweeps (G)", "N + S", "N + G", "S + G", "N + S + G"]); a.set_xscale("log"); a.set_xlim(5e-4, .05); a.set_xticks([.001, .003, .01, .03], ["0.001", "0.003", "0.01", "0.03"]); a.minorticks_off(); a.set_ylim(-.6, 6.6); a.set_xlabel("Largest deviation from ideal trajectory")
    ts = [.05, .1, .25, .5, 1.0]
    for tag, c, m, ls in (("nearest, no noise", RED, "s", "-"), ("nearest, noise", RED, "s", "--"), ("stochastic, no noise", BLUE, "o", "-"), ("stochastic, noise", BLUE, "o", "--")):
        b.errorbar(ts, [g(tag, t, "final_mean") for t in ts], yerr=[g(tag, t, "final_sd") for t in ts], fmt=m+ls, color=c, mfc="white" if ls == "--" else c, ms=4.5, lw=1.2, label=tag.capitalize())
    step_axis(b, ts); value_axis(b, [.001, .003, .01, .03]); b.set_ylim(6e-4, .05); b.set_ylabel("Final distance to $P^*$")
    for q in (a, b): q.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, fontsize=7, borderaxespad=0, columnspacing=1)
    letters((a, b), -.2); save(fig, "figure_4.png")

def figure_S1():
    """Curvature identity: numerical values (symbols) and formulas (lines)."""
    G = np.loadtxt(os.path.join(RES, "curvature_grid.csv"), delimiter=",", skiprows=1); fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.9), layout="constrained")
    for n, c, m in zip([4, 6, 8, 12, 16, 24], plt.cm.viridis(np.linspace(0, .82, 6)), "osD^vP"):
        d = G[G[:, 0] == n]; d = d[np.argsort(d[:, 2])]
        for a, num, form in ((ax[0], 4, 5), (ax[1], 10, 11)): a.plot(d[:, 2], d[:, form], c=c, lw=1.2); a.plot(d[:, 2], d[:, num], m, c=c, ms=4, label=f"n = {n}")
    ax[0].set_ylabel("Squared norm of the\ncurvature operator"); ax[1].set_ylabel("Variance of sectional curvature"); ax[1].set_yscale("log")
    for a in ax: a.set_xlabel("Squared directional factor, κ(Z)²"); a.margins(.05)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=6); letters(ax, -.17); save(fig, "figure_S1.png")

def figure_S2():
    """(a) Contraction factor against distance. (b) One-step error caused by drift alone."""
    C = np.array(exp_contraction([.01, .03, .05, .1, .15, .2, .25, .3, .35, .4]), float); ds = [.01, .05, .2]; D = np.array(exp_drift_step([1e-3, 3e-3, 1e-2, 3e-2, .1, .3], ds), float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9), layout="constrained"); a.plot(C[:, 0], C[:, 2], "--", c=GREY, label="Bound q"); a.plot(C[:, 0], C[:, 1], "o-", c="#0072B2", ms=4, label="Largest measured")
    a.set_xlabel("Distance from the minimizer"); a.set_ylabel("Contraction factor"); a.legend(loc="upper left"); a.margins(.05)
    for d, c, m in zip(ds, ("#009E73", "#0072B2", "#D55E00"), "osD"): e = D[D[:, 0] == d]; b.loglog(e[:, 1], e[:, 2], m+"-", c=c, ms=4, label=f"distance {d}"); b.loglog(e[:, 1], e[:, 3], "--", c=c, lw=1)
    b.plot([], [], "--", c=GREY, label="bound"); b.set_xlabel("Orthonormality drift, D"); b.set_ylabel("One-step subspace error"); b.legend(loc="upper left"); b.set_ylim(5e-7, 2); letters((a, b), -.17); save(fig, "figure_S2.png")

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for f in (figure_1, figure_2, figure_3, figure_4, figure_S1, figure_S2): f()
