"""EXPLORATORY robustness check of H1a (not part of the pre-specified analysis): does the
"QMI is redundant" result survive when the controls may act differently in each channel and
non-linearly?  Usage: python scripts/check_h1a_robustness.py [n_boot]
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import pandas as pd

from qrc_qmi import stats as st

nb = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
raw = pd.read_parquet("results/pilot2/pilot2.parquet")
esn = pd.read_parquet("results/pilot2/esn_baseline.parquet")
df = st.prepare(raw, esn)
base = st.controls(df)
knobs = ["log_gamma", "log_h", "log_W"]
for k in knobs:
    df[f"ch_x_{k}"] = df["channel_ad"] * df[k]
    df[f"{k}_sq"] = df[k] ** 2
inter, sq = [f"ch_x_{k}" for k in knobs], [f"{k}_sq" for k in knobs]
rows = []
for name, ctrl in (("pre-specified", base), ("+ channel x settings", base + inter),
                   ("+ channel x settings + squares", base + inter + sq)):
    for lab, kw in (("add QMI to neg+coh", {}),
                    ("add all three to settings", dict(add=[st.NEG, st.COH, st.TMI], base=[]))):
        r = st.nested_gain(df, ctrl=ctrl, n_boot=nb, boot_repeats=3, **kw)
        rows.append(dict(controls=name, test=lab, **{k: r[k] for k in
                    ("r2_m0", "r2_m1", "gain", "ci_lo", "ci_hi", "tost_lo", "tost_hi", "decision")}))
print(f"n = {len(df)}, sites = {df['site'].nunique()}, bootstrap = {nb}")
print(pd.DataFrame(rows).round(3).to_string(index=False))
ok = df
print("\nQRC beats ESN:", int((ok.delta > 0).sum()), "of", len(ok), "| best", round(ok.nrmse_qrc.min(), 3),
      "| median", round(ok.nrmse_qrc.median(), 3), "| ESN", round(ok.nrmse_esn.iloc[0], 3))
