"""Compare dephasing with amplitude damping on matched pairs of reservoirs.

In the pilot this comparison is exploratory. For the `confirm` data the rule was fixed before the
run: docs/NOISE_CONFIRMATION.md.

Usage: python scripts/noise_comparison.py [pilot2|confirm]
Writes results/<preset>/noise_comparison.csv and noise_by_gamma.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qrc_qmi.config import PRESETS

KEYS = ["site", "gamma", "h", "W", "real"]
TASKS = ("narma10", "narma5", "narma20", "mackey_glass")
STRONG = 0.05


def pairs(raw: pd.DataFrame, column: str, passed_only: bool = True) -> pd.DataFrame:
    """One row per matched pair, with diff = error(amplitude damping) - error(dephasing)."""
    d = raw[raw["esp_ok"]] if passed_only else raw
    p = d.pivot(index=KEYS, columns="channel", values=column).dropna().reset_index()
    p["diff"] = p["amplitude_damping"] - p["dephasing"]
    return p


def summarise(p: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Share of pairs won by dephasing and median difference, with site-bootstrap 95% intervals."""
    groups = [g.to_numpy() for _, g in p.groupby("site")["diff"]]
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for b in range(n_boot):
        x = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot[b] = (x > 0).mean(), np.median(x)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    x = p["diff"].to_numpy()
    return dict(pairs=len(x), sites=len(groups), share=(x > 0).mean(), share_lo=lo[0], share_hi=hi[0],
                median_diff=np.median(x), diff_lo=lo[1], diff_hi=hi[1])


def decision(r: dict) -> str:
    if r["share_lo"] > 0.5 and r["diff_lo"] > 0:
        return "confirmed"
    if r["share_hi"] < 0.5 and r["diff_hi"] < 0:
        return "reversed"
    return "not confirmed"


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pilot2"
    out = Path("results") / name
    raw = pd.read_parquet(out / f"{name}.parquet")
    print(f"{len(raw)} configurations, {int((~raw.esp_ok).sum())} fail the echo-state check "
          f"({raw[~raw.esp_ok].channel.value_counts().to_dict()})")

    main = pairs(raw, "nrmse_narma10_s6")
    complete = len(raw) == PRESETS[name].n_configs
    primary = summarise(main[main["gamma"] >= STRONG])
    rows = [dict(analysis="PRIMARY narma10 s6, gamma >= 0.05", **primary)]
    rows += [dict(analysis=f"{t} s6, all gamma", **summarise(pairs(raw, f"nrmse_{t}_s6"))) for t in TASKS]
    for t in TASKS[1:]:
        p = pairs(raw, f"nrmse_{t}_s6")
        rows.append(dict(analysis=f"{t} s6, gamma >= 0.05", **summarise(p[p["gamma"] >= STRONG])))
        rows.append(dict(analysis=f"{t} s6, gamma < 0.05", **summarise(p[p["gamma"] < STRONG])))
    rows += [dict(analysis=f"narma10 {s}, all gamma", **summarise(pairs(raw, f"nrmse_narma10_{s}"))) for s in ("s5", "s4")]
    rows.append(dict(analysis="narma10 s6, all gamma, echo-state failures kept",
                     **summarise(pairs(raw, "nrmse_narma10_s6", passed_only=False))))
    table = pd.DataFrame(rows)
    table.to_csv(out / "noise_comparison.csv", index=False)
    print(table.round(3).to_string(index=False))

    by = pd.DataFrame([dict(gamma=g, median_dephasing=p["dephasing"].median(),
                            median_damping=p["amplitude_damping"].median(), **summarise(p))
                       for g, p in main.groupby("gamma")])
    by.to_csv(out / "noise_by_gamma.csv", index=False)
    print(by.round(3).to_string(index=False))
    label = decision(primary) if complete else "incomplete run, no decision"
    print("decision:", label if name == "confirm" else f"exploratory only (rule would read: {label})")

    if "ipc_deg1" in raw:      # exploratory: linear memory capacity as an explanation
        m = pairs(raw, "ipc_deg1").merge(main, on=KEYS, suffixes=("_mem", "_err"))
        mem = m.groupby("gamma")[["dephasing_mem", "amplitude_damping_mem"]].median().round(2)
        print("median linear memory capacity\n" + mem.to_string())
        mem.to_csv(out / "noise_memory.csv")
        rho = m["diff_mem"].corr(m["diff_err"], method="spearman")
        print(f"rank correlation of pair differences in memory and in error: {rho:.2f}")

    esn_file = out / "esn_baseline.parquet"
    if esn_file.exists():
        esn = pd.read_parquet(esn_file).set_index("task")["esn_nrmse"]
        for t in TASKS:
            v = raw[f"nrmse_{t}_s6"]
            ok = v[raw["esp_ok"]]
            print(f"{t}: ESN {esn[t]:.4f}, best quantum {ok.min():.4f}, wins {(ok < esn[t]).sum()} of {len(ok)}; "
                  f"with failures kept {(v < esn[t]).sum()} of {len(v)}")
