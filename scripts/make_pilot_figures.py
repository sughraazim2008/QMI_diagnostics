"""Figures for the pilot write-up and talk.

Usage: python scripts/make_pilot_figures.py [pilot2|confirm]
Writes paper/figures/<preset>_noise*.png and, for pilot2, pilot2_tasks.png, pilot2_qmi.png and
pilot2_diagnostics.png. The figures used in the LaTeX paper are also saved as PDF in
paper/latex/figures/.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from noise_comparison import pairs, summarise

from qrc_qmi import stats as st
from qrc_qmi.figures import COLORS, INK, LABELS, MARKERS, MUTED

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 11, "axes.titlesize": 12, "pdf.fonttype": 42})
OUT = Path("paper/figures")
TEX = Path("paper/latex/figures")


def _save(fig, path, tex=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    if tex:
        fig.savefig(TEX / f"{Path(path).stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


def error_panel(ax, p, esn):
    for ch in ("dephasing", "amplitude_damping"):
        q = p.groupby("gamma")[ch].quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=COLORS[ch], alpha=0.15, linewidth=0)
        ax.plot(q.index, q[0.5], color=COLORS[ch], marker=MARKERS[ch], label=LABELS[ch])
    ax.axhline(esn, color=INK, ls="--", lw=1.5, label="Tuned classical network")
    ax.set(xscale="log", ylim=(0, 1), xlabel="Noise strength γ", ylabel="NARMA-10 error (NRMSE)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.24), fontsize=9)


def share_panel(ax, p):
    r = pd.DataFrame([dict(gamma=g, **summarise(x)) for g, x in p.groupby("gamma")])
    ax.errorbar(r.gamma, r.share, yerr=[r.share - r.share_lo, r.share_hi - r.share], fmt="o",
                color=COLORS["dephasing"], capsize=3, lw=1.5)
    ax.axhline(0.5, color=MUTED, lw=1)
    ax.text(1.1, 0.51, "no difference", color="#52514e", fontsize=9, ha="right", va="bottom")
    ax.set(xscale="log", ylim=(0, 1.05), xlabel="Noise strength γ", ylabel="Pairs won by dephasing")
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def noise(raw, esn, name):
    p = pairs(raw, "nrmse_narma10_s6")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    error_panel(a, p, esn)
    share_panel(b, p)
    a.set_title("Median error (band: middle half)")
    b.set_title("Matched pairs (bars: 95% interval)")
    fig.tight_layout()
    _save(fig, OUT / f"{name}_noise.png", tex=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    error_panel(ax, p, esn)
    _save(fig, OUT / f"{name}_noise_error.png")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    share_panel(ax, p)
    _save(fig, OUT / f"{name}_noise_share.png")


def tasks(raw, esn, path):
    names = {"narma5": "NARMA-5", "narma10": "NARMA-10", "narma20": "NARMA-20", "mackey_glass": "Mackey–Glass"}
    ok = raw[raw["esp_ok"]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, t in enumerate(names):
        v = ok[f"nrmse_{t}_s6"]
        ax.plot([v.min(), v.quantile(0.95)], [i, i], color=COLORS["dephasing"], lw=7, alpha=0.25, solid_capstyle="butt")
        ax.plot(v.min(), i, "o", color=COLORS["dephasing"], ms=8, label="Best quantum" if not i else None)
        ax.plot(v.median(), i, "|", color=COLORS["dephasing"], ms=16, mew=3, label="Median quantum" if not i else None)
        ax.plot(esn[t], i, "D", color=INK, ms=8, label="Tuned classical network" if not i else None)
    ax.set_yticks(range(4), names.values())
    ax.invert_yaxis()
    ax.set(xlim=(-0.02, 1.02), xlabel="Test error (NRMSE), lower is better")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    _save(fig, path, tex=True)


def diagnostics(raw, path):
    """Median and middle half of the three diagnostics and of linear memory, reservoirs passing the check."""
    ok = raw[raw["esp_ok"]]
    panels = {st.NEG: "Negativity", st.COH: "Coherence", st.TMI: "QMI per qubit (bits)", "ipc_deg1": "Linear memory capacity"}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
    for ax, (col, title) in zip(axes, panels.items()):
        for ch in ("dephasing", "amplitude_damping"):
            q = ok[ok["channel"] == ch].groupby("gamma")[col].quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=COLORS[ch], alpha=0.15, linewidth=0)
            ax.plot(q.index, q[0.5], color=COLORS[ch], marker=MARKERS[ch], ms=5, label=LABELS[ch])
        ax.set(xscale="log", title=title, xlabel="Noise strength γ")
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    _save(fig, path, tex=True)
    print(ok.groupby(["channel", "gamma"])[list(panels)].median().round(3).to_string())


def qmi(raw, esn_table, path):
    import numpy as np
    df = st.prepare(raw, esn_table)
    C = st.controls(df)
    sets = {"Settings only": C, "+ negativity and coherence": C + [st.NEG, st.COH],
            "+ negativity, coherence and QMI": C + [st.NEG, st.COH, st.TMI]}
    r = st.cv_r2([df[c].to_numpy(float) for c in sets.values()], df["delta"].to_numpy(), df["site"].to_numpy(),
                 np.random.default_rng(0))
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.barh(list(sets), r, color=[MUTED, COLORS["dephasing"], COLORS["amplitude_damping"]], height=0.6)
    for i, v in enumerate(r):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Share of performance differences predicted (cross-validated R²)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pilot2"
    raw = pd.read_parquet(f"results/{name}/{name}.parquet")
    table = pd.read_parquet(f"results/{name}/esn_baseline.parquet")
    esn = table.set_index("task")["esn_nrmse"]
    noise(raw, esn["narma10"], name)
    if name == "pilot2":
        tasks(raw, esn, OUT / f"{name}_tasks.png")
        diagnostics(raw, OUT / f"{name}_diagnostics.png")
        qmi(raw, table, OUT / f"{name}_qmi.png")
