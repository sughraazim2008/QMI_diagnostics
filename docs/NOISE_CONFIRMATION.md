# Test of the noise comparison on new reservoirs: rule fixed before the run

Written on 26 December 2026, before any configuration of the `confirm` preset was run. This is a
public record in the repository history, not a registration with an outside service.

**Where the question came from.** In the N = 4 pilot (`results/pilot2/`), reservoirs with dephasing
usually had lower error than matched reservoirs with amplitude damping, mainly at strong noise.
This was noticed after looking at the data, so the pilot cannot confirm it.

**New data.** Preset `confirm`: the pilot grid (N = 4, 8 noise strengths, 3 fields, 3 disorder
strengths, both noise types) with 2 new Hamiltonians per grid point and new input sequences
(base seed 20261226): 288 configurations in 144 pairs. The two members of a pair have the same
Hamiltonian, noise strength, field, disorder and inputs. The noise strengths are matched so that
both noise types damp single-qubit coherence at the same rate, exp(-gamma t / 2).

**Primary test.** NARMA-10 test error at 10^6 shots, for pairs at the four largest noise strengths
(gamma >= 0.05) in which both reservoirs pass the echo-state check. Two quantities:

1. the share of pairs in which dephasing has the lower error;
2. the median of (error with amplitude damping - error with dephasing).

Intervals are 95% percentile intervals from 2,000 bootstrap resamples of grid points (sites).

**Decision.** *Confirmed* if the lower limits are above 50% and above 0 respectively. *Reversed* if
the upper limits are below 50% and below 0. Otherwise *not confirmed*.

**Secondary, reported without a decision.** All noise strengths; each noise strength; the other three
tasks; 10^5 and 10^4 shots; all pairs including those that fail the echo-state check; and the number
of configurations that beat an echo state network tuned on the new inputs.

**Note added before the run (26 December 2026; rule unchanged).** The noise types are matched in
coherence decay only: amplitude damping also relaxes the populations at rate gamma. The threshold
gamma >= 0.05 was chosen from the pilot, so this run tests replication at N = 4 and nothing wider.

If the run stops early, the result is reported as incomplete.

Commands: `scripts/run_sweep.py confirm`, `scripts/tune_esn.py confirm`,
`scripts/noise_comparison.py confirm`.

## Result

The run completed all 288 configurations on 26 December 2026. 43 fail the echo-state check. **Confirmed:** dephasing has the
lower error in 62 of 63 pairs (98%, interval 95% to 100%), and the median difference is 0.111 (0.060 to 0.151).
Tables: `results/confirm/`.
