"""Real-data test of the worst-case and mean-square bounds and of the error-budget rule.
Keep this file beside curvature_stability_experiments.py. Needs numpy, scipy, scikit-learn.

  python real_data_trajectory_test.py --data DATA_FOLDER --hopkins HOPKINS_FOLDER

DATA_FOLDER may hold cifar-10-batches-py/data_batch_1 (official Python version of CIFAR-10; the first
8,000 training images are converted to gray), Indian_pines_corrected.mat, PaviaU.mat and
coil100_gray32_1024x1800.npy. HOPKINS_FOLDER holds one folder per sequence with *_truth.mat.
Missing files are skipped with a message.

For every problem the radius maximizes the step budget B, eta = 1/L, the gradient noise has zero mean
and norm 0.9 B/(4 eta) (sigma_1 = 0), and each run has 6/(1-q) steps, at least 300 and at most 20,000.
Writes real_data_constants.csv, real_data_runs.csv, real_data_mean_square.csv, real_data_curves.csv
and real_data_benchmark.csv in the current folder."""
import argparse, csv, glob, hashlib, math, os, pickle
from multiprocessing import Pool
from curvature_stability_experiments import PCA, digits, rule, run, ms_bound, bench, coarsest
import numpy as np

def problem(M, p, zscore=False):
    M = np.nan_to_num(np.asarray(M, float)); M = M - M.mean(1, keepdims=True)
    if zscore: M = M/np.maximum(M.std(1, keepdims=True), 1e-8)
    C = M @ M.T/M.shape[1]; w, V = np.linalg.eigh((C + C.T)/2); w, V = np.maximum(w[::-1], 0), V[:, ::-1]
    pb = PCA((V*(w/w[0])) @ V.T, V[:, :p].copy(), w/w[0], p); pb.M = M/math.sqrt(w[0]); return pb
def cifar(path):
    b = open(path, "rb").read()   # a pickle file can run code, so only the official file is opened
    if hashlib.md5(b).hexdigest() != "c99cafc152244af753f735de768cd75f": raise ValueError("data_batch_1 is not the official CIFAR-10 file")
    A = pickle.loads(b, encoding="bytes")[b"data"][:8000].reshape(-1, 3, 1024).astype(float)
    return np.einsum("ijk,j->ik", A, [.299, .587, .114]).T
def cube(path, key=None):
    from scipy.io import loadmat
    d = loadmat(path); return d[key or [k for k in d if not k.startswith("__")][0]]
def load(data, hopkins, say=print):
    j = lambda f: os.path.join(data or "", f); out = [("Digits", "Digits", digits(3), 30)]
    def add(name, need, make):
        if data and os.path.exists(j(need)): out.append((name, name, make(), 30))
        else: say("SKIPPED", name, "- file not found:", j(need))
    add("CIFAR-10", "cifar-10-batches-py/data_batch_1", lambda: problem(cifar(j("cifar-10-batches-py/data_batch_1")), 10))
    add("Indian Pines", "Indian_pines_corrected.mat", lambda: problem(cube(j("Indian_pines_corrected.mat"), "indian_pines_corrected")[::2, ::2, :].reshape(-1, 200).T, 4, True))
    add("Pavia University", "PaviaU.mat", lambda: problem(cube(j("PaviaU.mat"))[::6, ::6, :].reshape(-1, 103).T, 3, True))
    add("COIL-100", "coil100_gray32_1024x1800.npy", lambda: problem(np.load(j("coil100_gray32_1024x1800.npy")).reshape(32, 32, -1)[::2, ::2, :].reshape(256, -1), 6, True))
    if hopkins and os.path.isdir(hopkins):
        from scipy.io import loadmat
        for d in sorted(os.listdir(hopkins)):
            c = [f for f in glob.glob(os.path.join(hopkins, d, "*_truth.mat")) if "copy of" not in os.path.basename(f).lower()]
            if c:
                md = loadmat(c[0]); x = md["x"]
                if len(np.unique(md["s"].ravel())) in (2, 3): out.append(("Hopkins 155", d, problem(np.transpose(x[:2], (2, 0, 1)).reshape(2*x.shape[2], -1), 3), 1))
    else: say("SKIPPED Hopkins 155 - folder not found:", hopkins)
    return out
def best_radius(pb):
    """Radius that maximizes the step budget (1-q) r0 for step size 1/L."""
    r = np.geomspace(1e-5, .75, 200000); D = pb.gap/pb.L
    mu = D*np.cos(r)**2 - np.sin(r)**2; q = 1 - mu + r**2; b = np.where((mu > 0) & (q < 1), (1-q)*r, 0); return float(r[b.argmax()])
def batch_error(pb, size):
    """Mean projected gradient error of real minibatches of the given size at P*."""
    if not hasattr(pb, "M") or pb.M.shape[1] < 2*size: return float("nan")
    idx = np.random.default_rng(1).permutation(pb.M.shape[1]); X = pb.Xs; e = []
    for i in range(min(16, len(idx)//size)):
        B = pb.M[:, idx[i*size:(i+1)*size]]; H = B @ (B.T @ X)/size - pb.C @ X; e.append(np.linalg.norm(H - X @ (X.T @ H)))
    return float(np.mean(e))
def setting(pb):
    r0 = best_radius(pb); R = rule(pb, 1/pb.L, r0); return r0, R, int(min(20000, max(300, math.ceil(6/(1-R["q"])))))
METHODS = (("RGD, float64, sweep every step", "float64", 1), ("RGD, float32, sweep every step", "float32", 1), ("Error-budget rule", None, None))
def start(data, hopkins):
    global P; P = load(data, hopkins, lambda *a: None)
def work(t):
    """One run. Kind "track": bounds along the trajectory. Kind "bench": final distance, iterations, time."""
    kind, i, a, s = t; pb = P[i][2]; r0, R, K = setting(pb); eta = 1/pb.L; s0 = .9*R["e"]
    if kind == "track": return t, run(pb, eta, r0, K, seed=1000*i+s, fmt=coarsest(R["u"]) if a == "rule" else a, s0=s0, ortho=("gate", R["gate"]))
    lab, fmt, m = METHODS[a]; return t, bench(pb, eta, r0, K, 1000*i+s, fmt or coarsest(R["u"]), ("every", m) if m else ("gate", R["gate"]), s0, 0.0)
def table(f, head, rows):
    with open(f, "w", newline="") as fh: w = csv.writer(fh); w.writerow(head.split()); w.writerows(rows)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--hopkins"); a.add_argument("--processes", type=int); a = a.parse_args()
    P = load(a.data, a.hopkins); S = [setting(p[2]) for p in P]; cons = []
    for (nm, item, pb, seeds), (r0, R, K) in zip(P, S):
        size = min(500, pb.M.shape[1]//2) if hasattr(pb, "M") else 0
        cons.append([nm, item, pb.n, pb.p, pb.gap/pb.L, r0, R["mu"], R["q"], (1-R["q"])*r0, R["u"], coarsest(R["u"]), R["e"], R["gate"], K, size, batch_error(pb, size) if size else float("nan")])
        print(nm, item, "gap %.2e r0 %.4f q %.6f budget %.2e rule %s steps %d" % (pb.gap/pb.L, r0, R["q"], (1-R["q"])*r0, coarsest(R["u"]), K), flush=True)
    table("real_data_constants.csv", "dataset item n p gap radius mu q budget max_unit_roundoff rule_format max_gradient_error max_drift steps batch_size batch_gradient_error", cons)
    jobs = [("track", i, f, s) for i, p in enumerate(P) for f in ("rule", "binary16", "bfloat16") for s in range(p[3])] + [("bench", i, m, s) for i, p in enumerate(P) for m in range(3) for s in range(p[3])]
    with Pool(a.processes, start, (a.data, a.hopkins)) as pool: out = dict(pool.imap_unordered(work, jobs, chunksize=1))
    runs, msq, cur = [], [], []
    for i, (nm, item, pb, seeds) in enumerate(P):
        r0, R, K = S[i]
        for f in ("rule", "binary16", "bfloat16"):
            G = [out["track", i, f, s] for s in range(seeds)]
            for s, x in enumerate(G): runs.append([nm, item, f, coarsest(R["u"]) if f == "rule" else f, s+1, x["maxdev"], x["maxbound"], x["final"], x["maxD"], x["sweeps"], x["viol"], x["cert"], x["div"], x.get("left", 1), r0])
            if seeds > 1 and not any(x["div"] for x in G):   # the mean-square bound needs several runs of one problem
                dev, ms, c = ms_bound(G, pb, 1/pb.L, r0); wc = np.sqrt((np.array([x["bd"] for x in G])**2).mean(0)); h = K//2
                msq.append([nm, f, seeds, R["q"], c, dev[h:].mean(), ms[h:].max(), wc[h:].max(), ms[h:].max()/dev[h:].mean(), wc[h:].max()/dev[h:].mean(), int((dev > ms*(1+1e-9)+1e-13).sum()), sum(x["viol"] for x in G), sum(x["cert"] for x in G)])
                if f == "rule": cur += [[nm, k, dev[k], ms[k], wc[k]] for k in range(0, K+1, max(1, K//300))]
    table("real_data_runs.csv", "dataset item test format seed max_deviation max_bound final_distance max_drift sweeps violations certified diverged left_ball radius", runs)
    table("real_data_mean_square.csv", "dataset test seeds q c rms_deviation bound_mean_square bound_worst_case ratio_mean_square ratio_worst_case above_mean_square violations certified", msq)
    table("real_data_curves.csv", "dataset step rms_deviation bound_mean_square bound_worst_case", cur)
    table("real_data_benchmark.csv", "dataset item method format seed final_distance iterations seconds diverged sweeps radius noise steps", [[P[i][0], P[i][1], METHODS[m][0], METHODS[m][1] or coarsest(S[i][1]["u"]), s+1, *out["bench", i, m, s], S[i][0], .9*S[i][1]["e"], S[i][2]] for i, p in enumerate(P) for m in range(3) for s in range(p[3])])
    for r in msq: print(r)
