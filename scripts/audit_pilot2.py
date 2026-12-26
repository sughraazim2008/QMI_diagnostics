"""EXPLORATORY audit of the design-v2 pilot (not part of the pre-specified analysis).

1. H1b: the channel x diagnostic interaction under models that let the settings act differently
   in each channel.  'factor' gives every gamma level and every (h, W) level its own effect in each
   channel, so no straight-line assumption is made about the settings.
2. H1b false alarms: data are simulated with NO true interaction (wild cluster errors), and each
   model is asked how often it still reports one at alpha = 0.05/3.
3. H1c: does a model with the settings only (no diagnostics) transfer as well as the full model?
4. Headline numbers for the abstracts: wins against the ESN on every task, and R^2 of simple models.

Usage: python scripts/audit_pilot2.py [n_simulations]        (about 15 s)
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from scipy import stats as sps

from qrc_qmi import stats as st

SETTINGS, DIAGS = ["log_gamma", "log_h", "log_W"], [st.NEG, st.COH, st.TMI]
z = lambda a: (a - a.mean()) / a.std()


def cluster_ols(X, y, g):
    """Least squares with cluster-robust (CR1) errors, written independently of stats.py."""
    n, k, G = len(y), X.shape[1], g.max() + 1
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    s = np.zeros((G, k))
    np.add.at(s, g, X * e[:, None])
    V = XtXi @ (s.T @ s) @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(V))


def design(d, q, model):
    """Column 0 is always the channel x q interaction."""
    ch = d["channel_ad"].to_numpy()
    others = [c for c in DIAGS if c != q] if q in DIAGS else [st.NEG, st.COH]
    A = [ch * z(d[q].to_numpy()), z(d[q].to_numpy())]
    A += [z(d[c].to_numpy()) for c in others + ["gap_ratio"]]
    if model == "factor":
        hw = d["h"].astype(str) + "|" + d["W"].astype(str)
        B = np.c_[pd.get_dummies(d["gamma"]).to_numpy(float), pd.get_dummies(hw).to_numpy(float)[:, 1:]]
        return np.column_stack(A + [B, ch[:, None] * B])
    k = [z(d[c].to_numpy()) for c in SETTINGS]
    A += [np.ones(len(d)), ch] + k
    if model in ("settings", "settings+squares"):
        A += [ch * c for c in k]
    if model == "settings+squares":
        A += [c**2 for c in k] + [ch * c**2 for c in k]
    return np.column_stack(A)


if __name__ == "__main__":
    n_sim = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    raw = pd.read_parquet("results/pilot2/pilot2.parquet")
    esn = pd.read_parquet("results/pilot2/esn_baseline.parquet")
    df = st.prepare(raw, esn)
    cs = df[df["common_support"]].reset_index(drop=True)
    g, y = pd.factorize(cs["site"])[0], z(cs["delta"].to_numpy())
    dof = g.max()
    models = ("pre-specified", "settings", "settings+squares", "factor")

    print(f"1. H1b interaction, n = {len(cs)}, sites = {dof + 1}, uncorrected p")
    rows = []
    for q in (st.TMI, st.PAIR, st.COH, st.NEG):
        for m in models:
            b, se = cluster_ols(design(cs, q, m), y, g)
            rows.append(dict(diagnostic=q, model=m, interaction=b[0], se=se[0],
                             p=2 * sps.t.sf(abs(b[0] / se[0]), dof)))
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print(f"\n2. Share of {n_sim} simulated data sets declared channel-dependent (T, alpha = {st.ALPHA:.4f})")
    X, rng, crit = {m: design(cs, st.TMI, m) for m in models}, np.random.default_rng(1), sps.t.ppf(1 - st.ALPHA / 2, dof)
    rows = []
    for truth in ("settings", "factor"):
        for true_b in (0.0, 0.33):
            rest = np.linalg.lstsq(X[truth][:, 1:], y - true_b * X[truth][:, 0], rcond=None)[0]
            mu = X[truth] @ np.r_[true_b, rest]
            hit = dict.fromkeys(models, 0)
            for _ in range(n_sim):
                ys = mu + (y - mu) * rng.choice([-1.0, 1.0], dof + 1)[g]
                for m in models:
                    b, se = cluster_ols(X[m], ys, g)
                    hit[m] += abs(b[0] / se[0]) > crit
            rows.append(dict(truth=truth, true_interaction=true_b, **{m: hit[m] / n_sim for m in models}))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n3. H1c transfer ratio, full model against settings only (point estimates)")
    C = st.controls(df, with_N=False)
    dep, ad = cs[cs["channel_ad"] == 0], cs[cs["channel_ad"] == 1]
    pairs = [("dephasing -> amplitude damping", dep, ad), ("amplitude damping -> dephasing", ad, dep)]
    for t in ("narma5", "narma20", "mackey_glass"):
        pre = "diagmg_" if t == "mackey_glass" else "diag_"
        pairs.append((f"narma10 -> {t}", df, st.prepare(raw, esn, t, diag_prefix=pre)))
    rows = []
    for lab, a, b in pairs:
        full, only = (st.transfer(a, b, cols=c, n_boot=0) for c in (DIAGS + C, C))
        rows.append(dict(transfer=lab, ratio_full=full["ratio"], ratio_settings_only=only["ratio"],
                         r2_target_full=full["r2_target_recalibrated"],
                         r2_target_settings_only=only["r2_target_recalibrated"]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n4. Headline numbers")
    sets = [(t, "s6") for t in ("narma5", "narma10", "narma20", "mackey_glass")] + [("narma10", "s5"), ("narma10", "s4")]
    rows = []
    for t, shots in sets:
        x = st.prepare(raw, esn, t, shots)
        rows.append(dict(task=t, shots=shots, wins=int((x["delta"] > 0).sum()), n=len(x), best=x["nrmse_qrc"].min(),
                         median=x["nrmse_qrc"].median(), esn=x["nrmse_esn"].iloc[0]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("wins on NARMA-10 with excluded configurations kept:",
          int((st.prepare(raw, esn, drop_esp_failures=False)["delta"] > 0).sum()), "of", len(raw))
    X = [df[c].to_numpy(float) for c in (st.controls(df), DIAGS, st.controls(df) + DIAGS)]
    r = st.cv_r2(X, df["delta"].to_numpy(), df["site"].to_numpy(), np.random.default_rng(0))
    print("cross-validated R2: settings", round(r[0], 3), "| three diagnostics", round(r[1], 3), "| both", round(r[2], 3))
