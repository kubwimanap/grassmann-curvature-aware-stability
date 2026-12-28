"""Real-data test of the worst-case and mean-square bounds on real datasets.
Keep this file beside curvature_stability_experiments.py. Needs numpy, scipy, scikit-learn.

  python real_data_trajectory_test.py --data PATH_TO_DATA_FOLDER --hopkins PATH_TO_HOPKINS155

Writes real_data_constants.csv, real_data_runs.csv, real_data_summary.csv,
real_data_mean_square.csv and real_data_benchmark.csv in the current folder."""
import argparse, csv, glob, math, os, time, tracemalloc
from curvature_stability_experiments import PCA, digits, constants, rule, run, ms_bound, benchmark
import numpy as np

def problem(M, p, zscore=False):
    M = np.nan_to_num(np.asarray(M, float)); M = M - M.mean(1, keepdims=True)
    if zscore: M = M/np.maximum(M.std(1, keepdims=True), 1e-8)
    C = M @ M.T/M.shape[1]; w, V = np.linalg.eigh((C + C.T)/2); w, V = np.maximum(w[::-1], 0), V[:, ::-1]
    pb = PCA((V*(w/w[0])) @ V.T, V[:, :p].copy(), w/w[0], p); pb.M = M/math.sqrt(w[0]); return pb
def cube(path, key=None):
    from scipy.io import loadmat
    d = loadmat(path); return d[key or [k for k in d if not k.startswith("__")][0]]
def load(data, hopkins):
    j = lambda f: os.path.join(data or "", f); out = [("Digits", digits(3), 30)]
    def add(name, need, make):
        if data and os.path.exists(j(need)): out.append((name, make(), 30)); print("loaded", name)
        else: print("SKIPPED", name, "- file not found:", j(need))
    add("CIFAR-10", "cifar10_gray8000_1024x8000.npy", lambda: problem(np.load(j("cifar10_gray8000_1024x8000.npy")), 10))
    add("Indian Pines", "Indian_pines_corrected.mat", lambda: problem(cube(j("Indian_pines_corrected.mat"), "indian_pines_corrected")[::2, ::2, :].reshape(-1, 200).T, 4, True))
    add("Pavia University", "PaviaU.mat", lambda: problem(cube(j("PaviaU.mat"))[::6, ::6, :].reshape(-1, 103).T, 3, True))
    add("COIL-100", "coil100_gray32_1024x1800.npy", lambda: problem(np.load(j("coil100_gray32_1024x1800.npy")).reshape(32, 32, -1)[::2, ::2, :].reshape(256, -1), 6, True))
    hop = []
    if hopkins and os.path.isdir(hopkins):
        from scipy.io import loadmat
        for d in sorted(os.listdir(hopkins)):
            c = [f for f in glob.glob(os.path.join(hopkins, d, "*_truth.mat")) if "copy of" not in os.path.basename(f).lower()]
            if c:
                md = loadmat(c[0]); k = len(np.unique(md["s"].ravel())); x = md["x"]
                if k in (2, 3): hop.append(("Hopkins 155", problem(np.transpose(x[:2], (2, 0, 1)).reshape(2*x.shape[2], -1), 3), 1))
        print("loaded", len(hop), "Hopkins sequences")
    else: print("SKIPPED Hopkins 155 - folder not found:", hopkins)
    return out + hop
def best_radius(pb):
    """Radius that maximises the error budget (1-q) r0 for step size 1/L."""
    r = np.linspace(1e-4, .75, 7500); D, L = pb.gap/pb.L, 1.0
    mu = D*np.cos(r)**2 - L*np.sin(r)**2; q = 1 - mu + r**2; b = np.where((mu > 0) & (q < 1), (1-q)*r, 0); return float(r[b.argmax()])
def batch_error(pb, r0, size):
    """Mean projected gradient error of real minibatches of the given size at P*."""
    if not hasattr(pb, "M") or pb.M.shape[1] < 2*size: return float("nan")
    idx = np.random.default_rng(1).permutation(pb.M.shape[1]); X = pb.Xs; e = []
    for i in range(min(16, len(idx)//size)):
        B = pb.M[:, idx[i*size:(i+1)*size]]; H = B @ (B.T @ X)/size - pb.C @ X; e.append(np.linalg.norm(H - X @ (X.T @ H)))
    return float(np.mean(e))
# Three perturbation levels. Gradient noise is a multiple of the rule's limit B/(4 eta).
LEVELS = {"Low": dict(fmt="float32", c=0.5, m=1), "Medium": dict(fmt="binary16", c=1.0, m=2), "High": dict(fmt="bfloat16", c=4.0, m=4)}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--hopkins"); a.add_argument("--iters", type=int, default=300); a = a.parse_args()
    cons, runs, msq, ben = [], [], [], []
    for i, (nm, pb, seeds) in enumerate(load(a.data, a.hopkins)):
        if pb.gap <= 1e-8: print(nm, "has no eigengap; skipped"); continue
        r0 = best_radius(pb); eta = 1/pb.L; R = rule(pb, eta, r0); size = min(500, pb.M.shape[1]//2) if hasattr(pb, "M") else 0
        be = batch_error(pb, r0, size) if size else float("nan")
        cons.append([nm, i, pb.n, pb.p, pb.gap/pb.L, r0, R["mu"], R["q"], (1-R["q"])*r0, R["u"], R["e"], R["gate"], size, be]); print(nm, "gap %.4f r0 %.4f q %.4f budget %.2e" % (pb.gap/pb.L, r0, R["q"], (1-R["q"])*r0))
        ben += benchmark(nm + (" %d" % i if nm.startswith("Hopkins") else ""), pb, r0, max(a.iters, int(6/max(1-R["q"], 1e-4))), 1 if nm.startswith("Hopkins") else seeds)
        for lev, k in LEVELS.items():
            keep = []
            for s in range(seeds):
                if s == 0: tracemalloc.start()
                t = time.perf_counter(); x = run(pb, eta, r0, a.iters, seed=1000*i+s, fmt=k["fmt"], s0=k["c"]*R["e"], s1=.02, ortho=("every", k["m"])); t = time.perf_counter()-t
                mb = float("nan")
                if s == 0: mb = tracemalloc.get_traced_memory()[1]/1e6; tracemalloc.stop()
                runs.append([nm, i, lev, s+1, x["maxdev"], x["maxbound"], x["final"], x["maxD"], x["viol"], x["cert"], x["div"], x.get("left", 1), t, mb]); keep.append(x)
            if seeds > 1 and not any(x["div"] for x in keep):   # the mean-square bound needs several seeds per problem
                dev, ms, c = ms_bound(keep, pb, eta, r0); h = len(dev)//2
                msq.append([nm, lev, seeds, c, dev[h:].mean(), ms[h:].max(), int((dev > ms*(1+1e-9)+1e-13).sum()), sum(x["cert"] for x in keep)])
    with open("real_data_benchmark.csv", "w", newline="") as fh: w = csv.DictWriter(fh, ben[0].keys()); w.writeheader(); w.writerows(ben)
    H1 = "dataset index n p gap radius mu q budget max_unit_roundoff max_gradient_error max_drift batch_size batch_gradient_error".split()
    H2 = "dataset index level seed max_deviation max_bound final_distance max_drift violations certified diverged left_ball seconds peak_MB".split()
    for f, h, d in (("real_data_constants.csv", H1, cons), ("real_data_runs.csv", H2, runs), ("real_data_mean_square.csv", "dataset level seeds c rms_deviation bound_mean_square steps_above_bound certified".split(), msq)):
        with open(f, "w", newline="") as fh: w = csv.writer(fh); w.writerow(h); w.writerows(d)
    with open("real_data_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("dataset level runs deviation_mean deviation_sd bound_mean ratio_median final_mean certified violations diverged left_ball seconds_mean peak_MB".split())
        for nm in dict.fromkeys(r[0] for r in runs):
            for lev in LEVELS:
                g = [r for r in runs if r[0] == nm and r[2] == lev]; A = np.array([r[4:] for r in g], float); ok = A[:, 6] == 0; z = lambda c, f=np.mean: f(A[ok, c]) if ok.any() else float("nan")
                row = [nm, lev, len(g), z(0), z(0, np.std) if len(g) < 2 else (np.std(A[ok, 0], ddof=1) if ok.sum() > 1 else float("nan")), z(1), float(np.median(A[ok, 1]/A[ok, 0])) if ok.any() else float("nan"), z(2), int(A[:, 5].sum()), int(A[:, 4].sum()), int(A[:, 6].sum()), int(A[:, 7].sum()), A[:, 8].mean(), np.nanmax(A[:, 9]) if np.isfinite(A[:, 9]).any() else float("nan")]
                w.writerow(row); print(nm, lev, "dev %.2e bound %.2e ratio %.1f certified %d/%d violations %d diverged %d" % (row[3], row[5], row[6], row[8], len(g), row[9], row[10]))
