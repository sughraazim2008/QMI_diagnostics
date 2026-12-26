import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from noise_comparison import decision, pairs, summarise  # noqa: E402

from qrc_qmi.channels import kraus_operators  # noqa: E402
from qrc_qmi.config import CONFIRM, PILOT2  # noqa: E402


def table(effect):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(30):
        for r in range(2):
            base = rng.normal()
            for ch, add in (("dephasing", 0.0), ("amplitude_damping", effect)):
                rows.append(dict(site=f"s{s}", gamma=0.1, h=1.0, W=1.0, real=r, channel=ch,
                                 err=base + add + 0.1 * rng.normal(), esp_ok=not (s == 0 and ch == "dephasing")))
    return pd.DataFrame(rows)


def test_pairs_drop_a_pair_when_either_member_fails():
    raw = table(0.0)
    assert len(pairs(raw, "err")) == 58 and len(pairs(raw, "err", passed_only=False)) == 60


def test_direction_and_decision():
    assert decision(summarise(pairs(table(0.5), "err"), 200)) == "confirmed"
    assert decision(summarise(pairs(table(-0.5), "err"), 200)) == "reversed"
    assert decision(summarise(pairs(table(0.0), "err"), 200)) == "not confirmed"


def test_noise_types_damp_coherence_equally():
    rho = np.full((2, 2), 0.5)
    for g in (0.01, 1.0):
        c = [abs(sum(K @ rho @ K.conj().T for K in kraus_operators(n, g, 3.0))[0, 1])
             for n in ("dephasing", "amplitude_damping")]
        assert np.allclose(c, 0.5 * np.exp(-g * 3.0 / 2))


def test_confirm_uses_new_draws_on_the_same_grid():
    assert CONFIRM.base_seed != PILOT2.base_seed and CONFIRM.gammas == PILOT2.gammas and CONFIRM.n_configs == 288
