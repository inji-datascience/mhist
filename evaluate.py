"""Evaluate saved logits: AUC, ECE, NLL, Brier, accuracy, with and without temperature scaling.

Reports, per label strategy:
  * mean over training seeds, with a 95% bootstrap CI over the test set
    (each bootstrap resample is applied to every seed, then metrics are averaged over seeds)
  * seed-to-seed standard deviation
  * paired bootstrap differences vs the hard-label baseline
Also: reliability diagrams, error rate vs. pathologist disagreement, most confident mistakes.

Usage: python evaluate.py [--results-dir results] [--n-boot 1000]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ORDER = ["hard", "soft", "weighted"]
METRICS = ["auc", "ece", "nll", "brier", "acc"]
N_BINS = 15


# ---------------------------------------------------------------- metrics
def ece_binary(p, y, n_bins=N_BINS):
    """Top-label expected calibration error with equal-width bins on [0, 1]."""
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(bins, minlength=n_bins)
    sc = np.bincount(bins, weights=conf, minlength=n_bins)
    sa = np.bincount(bins, weights=correct, minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sa[nz] - sc[nz])) / len(p))


def metric_vec(z, y):
    p = expit(z)
    return [
        float(roc_auc_score(y, z)),
        ece_binary(p, y),
        float(np.mean(np.logaddexp(0, z) - y * z)),
        float(np.mean((p - y) ** 2)),
        float(np.mean((p >= 0.5) == y)),
    ]


def fit_temperature(z_val, y_val):
    """Single scalar T minimising validation NLL (hard labels)."""
    def nll(log_t):
        z = z_val / np.exp(log_t)
        return np.mean(np.logaddexp(0, z) - y_val * z)

    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


# ---------------------------------------------------------------- io
def load_runs(results_dir):
    runs = {}
    for sdir in sorted(Path(results_dir).iterdir()):
        files = sorted(sdir.glob("seed*.npz")) if sdir.is_dir() else []
        if files:
            runs[sdir.name] = [dict(np.load(f)) for f in files]
    if not runs:
        raise SystemExit(f"No results found in {results_dir}. Run train.py first.")
    return runs


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()
    res_dir = Path(args.results_dir)

    runs = load_runs(res_dir)
    strategies = sorted(runs, key=lambda s: ORDER.index(s) if s in ORDER else 99)
    ref = runs[strategies[0]][0]
    y = ref["test_y"].astype(int)
    names = ref["test_names"]
    n_ssa = ref["test_n_ssa"].astype(int)
    n = len(y)
    for s in strategies:
        for r in runs[s]:
            assert np.array_equal(r["test_names"], names), "Test sets differ between runs."
    print(f"strategies={strategies}  seeds/strategy={[len(runs[s]) for s in strategies]}  test n={n}")

    # logits per (strategy, calibration): array (n_seeds, n)
    Z, temps = {}, {}
    for s in strategies:
        raw = np.stack([r["test_logits"] for r in runs[s]])
        T = np.array([fit_temperature(r["val_logits"], r["val_y"].astype(int)) for r in runs[s]])
        Z[(s, "raw")] = raw
        Z[(s, "temp")] = raw / T[:, None]
        temps[s] = T
        print(f"  {s}: fitted temperatures per seed = {np.round(T, 2).tolist()}")
    keys = [(s, v) for s in strategies for v in ("raw", "temp")]

    # point estimates per seed
    pm = {k: np.array([metric_vec(z, y) for z in Z[k]]) for k in keys}

    # paired bootstrap over test images
    rng = np.random.default_rng(args.boot_seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    boot = {}
    for k in keys:
        arr = np.zeros((args.n_boot, len(METRICS)))
        for b in range(args.n_boot):
            yb = y[idx[b]]
            arr[b] = np.mean([metric_vec(z[idx[b]], yb) for z in Z[k]], axis=0)
        boot[k] = arr
        print(f"  bootstrapped {k}")

    # ---- summary table
    long_rows, table_rows = [], []
    for k in keys:
        s, v = k
        mean = pm[k].mean(0)
        sd = pm[k].std(0, ddof=1) if len(pm[k]) > 1 else np.zeros(len(METRICS))
        lo, hi = np.percentile(boot[k], [2.5, 97.5], axis=0)
        row = {"strategy": s, "calibration": "temp-scaled" if v == "temp" else "raw"}
        for i, m in enumerate(METRICS):
            long_rows.append(dict(strategy=s, calibration=row["calibration"], metric=m,
                                  mean=mean[i], ci_lo=lo[i], ci_hi=hi[i], seed_sd=sd[i], n_seeds=len(pm[k])))
            row[m] = f"{mean[i]:.3f} [{lo[i]:.3f}, {hi[i]:.3f}] ±{sd[i]:.3f}"
        table_rows.append(row)
    pd.DataFrame(long_rows).to_csv(res_dir / "summary.csv", index=False)
    summary = pd.DataFrame(table_rows)

    # ---- paired differences
    comps = []
    if ("hard", "raw") in Z:
        comps += [(k, ("hard", "raw")) for k in keys if k != ("hard", "raw")]
        if ("hard", "temp") in Z:
            comps += [((s, "raw"), ("hard", "temp")) for s in strategies if s != "hard"]
    delta_rows = []
    for a, b in comps:
        d = boot[a] - boot[b]
        pt = pm[a].mean(0) - pm[b].mean(0)
        row = {"comparison": f"{a[0]}/{a[1]}  minus  {b[0]}/{b[1]}"}
        for m in ("auc", "ece", "nll"):
            i = METRICS.index(m)
            lo, hi = np.percentile(d[:, i], [2.5, 97.5])
            star = " *" if (lo > 0 or hi < 0) else ""
            row[f"Δ{m}"] = f"{pt[i]:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"
        delta_rows.append(row)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(res_dir / "deltas.csv", index=False)

    # ---- reliability diagrams (pooled over seeds)
    fig, axes = plt.subplots(2, len(strategies), figsize=(4 * len(strategies), 7.5), squeeze=False)
    edges = np.linspace(0, 1, N_BINS + 1)
    for j, s in enumerate(strategies):
        for i, v in enumerate(("raw", "temp")):
            z = Z[(s, v)]
            p = expit(z).ravel()
            yy = np.tile(y, z.shape[0])
            conf = np.maximum(p, 1 - p)
            correct = ((p >= 0.5).astype(int) == yy).astype(float)
            bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
            ax = axes[i, j]
            for bidx in range(N_BINS):
                m = bins == bidx
                if m.any():
                    ax.bar((edges[bidx] + edges[bidx + 1]) / 2, correct[m].mean(),
                           width=1 / N_BINS, edgecolor="k", alpha=0.7)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlim(0.5, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{s} ({'temp-scaled' if v == 'temp' else 'raw'})  ECE={ece_binary(p, yy):.3f}")
            ax.set_xlabel("confidence")
            ax.set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(res_dir / "reliability.png", dpi=150)
    plt.close(fig)

    # ---- error vs pathologist disagreement (raw logits, seed-averaged)
    minority = np.minimum(n_ssa, 7 - n_ssa)  # 0 = unanimous ... 3 = 4-vs-3 split
    dis_rows, mis_rows = [], []
    for s in strategies:
        p_seeds = expit(Z[(s, "raw")])
        p_mean = p_seeds.mean(0)
        ent = -(p_mean * np.log(p_mean + 1e-12) + (1 - p_mean) * np.log(1 - p_mean + 1e-12))
        rho, pval = spearmanr(minority, ent)
        err = ((p_seeds >= 0.5).astype(int) != y).mean(0)
        row = {"strategy": s, "spearman(disagreement, model entropy)": f"{rho:.3f} (p={pval:.1e})"}
        for mval in range(4):
            sel = minority == mval
            row[f"error rate, {mval} dissenters (n={int(sel.sum())})"] = f"{err[sel].mean():.3f}" if sel.any() else "-"
        dis_rows.append(row)

        wrong = (p_mean >= 0.5).astype(int) != y
        conf = np.maximum(p_mean, 1 - p_mean)
        for i in np.argsort(-(conf * wrong))[:20]:
            if wrong[i]:
                mis_rows.append(dict(strategy=s, image=names[i], true_label="SSA" if y[i] else "HP",
                                     n_ssa_of_7=int(n_ssa[i]), mean_p_ssa=round(float(p_mean[i]), 3)))
    dis = pd.DataFrame(dis_rows)
    dis.to_csv(res_dir / "disagreement.csv", index=False)
    pd.DataFrame(mis_rows).to_csv(res_dir / "misclassified.csv", index=False)

    # ---- write + print markdown
    md = [
        "# MHIST label-strategy results",
        f"\nTest n = {n}; seeds per strategy = {[len(runs[s]) for s in strategies]}; bootstrap resamples = {args.n_boot}.",
        "\nCells: `mean over seeds [95% bootstrap CI over test images] ±seed SD`. "
        "ECE uses 15 equal-width bins. Temperature fitted per seed on the validation set.\n",
        df_to_md(summary),
        "\n## Paired differences (`*` = 95% CI excludes 0)\n",
        df_to_md(deltas) if len(deltas) else "(need a 'hard' baseline)",
        "\n## Error vs pathologist disagreement (raw predictions)\n",
        df_to_md(dis),
        "\nSee reliability.png and misclassified.csv for plots and the most confident errors.",
    ]
    (res_dir / "summary.md").write_text("\n".join(md))
    print("\n" + "\n".join(md))
    print(f"\nWrote summary.md/csv, deltas.csv, disagreement.csv, misclassified.csv, reliability.png to {res_dir}/")


if __name__ == "__main__":
    main()
