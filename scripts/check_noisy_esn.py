"""Exploratory check: does the classical network still win with the same measurement noise?

The main baseline is an echo state network without measurement noise. Here its outputs get
binomial noise of the same size as the quantum readout, and it is tuned again for NARMA-10 with
the same method, ranges and number of trials. Added after the results were known, so it has no
decision rule.

    .venv/bin/python scripts/check_noisy_esn.py pilot2 --jobs 3     # also: confirm
"""
import argparse
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed

from qrc_qmi.config import PRESETS
from qrc_qmi.esn import esn_states
from qrc_qmi.readout import add_shot_noise, ridge_select
from qrc_qmi.sweep import make_inputs, shots_tag


def score(s, y, sp, params, seed, shots):
    """(validation, test) NRMSE averaged over the input realisations."""
    X = add_shot_noise(esn_states(s, 100, seed=seed, **params), shots, np.random.default_rng([seed, 707]))
    fits = [ridge_select(X[j], y[j], sp) for j in range(len(s))]
    return [np.mean([f[k][0] for f in fits]) for k in ("val_nrmse", "test_nrmse")]


def one_level(s, y, sp, shots, trials):
    """Tune with the settings of the main baseline (esn.tune_esn), then test on ten new networks."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(t):
        p = dict(leak=t.suggest_float("leak", 0.05, 1.0, log=True), radius=t.suggest_float("radius", 0.1, 1.5),
                 in_scale=t.suggest_float("in_scale", 1e-3, 2.0, log=True),
                 bias_scale=t.suggest_float("bias_scale", 0.0, 1.0))
        return float(np.mean([score(s, y, sp, p, k, shots)[0] for k in (9001, 9002, 9003)]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=trials)
    return np.mean([score(s, y, sp, study.best_params, k, shots)[1] for k in range(10)]), study.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=["pilot2", "confirm"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args()
    cfg, out = PRESETS[a.preset], Path("results") / a.preset
    fam = make_inputs(cfg)["narma"]
    s, y = fam["s"], fam["targets"]["narma10"]
    df = pd.read_parquet(out / f"{a.preset}.parquet").query("esp_ok")
    res = Parallel(n_jobs=a.jobs)(delayed(one_level)(s, y, cfg.splits, n, a.trials) for n in cfg.shots)
    rows = []
    for shots, (test, best) in zip(cfg.shots, res):
        q = df[f"nrmse_narma10_{shots_tag(shots)}"]
        rows.append(dict(shots=shots, esn_same_noise=test, quantum_best=q.min(), quantum_median=q.median(),
                         quantum_better=int((q < test).sum()), n=len(q), **best))
    table = pd.DataFrame(rows)
    table.to_csv(out / "esn_same_noise.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
