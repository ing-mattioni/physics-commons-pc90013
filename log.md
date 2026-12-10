# Work log: PC-90013, SSPRK(17,4)

Machine: laptop, Intel i7-1355U (10 cores), Windows 11. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 (HiGHS), Numba 0.68.1, mpmath 1.3.0, SymPy 1.14.0, python-flint 0.9.0.
Paths are relative to this repository. Times are not recorded; the order is chronological.

## 2026-12-09

### Choice of the problem and prior work

- Problem statement read from issue 290; proposer's `README.md`, `log.md`, `check.py`, `record_verdict.json` and `submission/example_submission.json` read at commit 7596edb.
- Other submissions on PC-90013 at that time: issues 311 and 396, both upper bounds. No tableau above the benchmark had been submitted.
- Goal at the start: a tableau with `C_pinned > 11.256873` (contribution (a)).

### Method

Canonical form: `P = rB(I + rB)^-1` with `B = [[A, 0], [b^T, 0]]`; admissible at `r` iff `P ≥ 0` and row sums at most 1; order conditions polynomial in `K = P(I - P)^-1` (`search/ssp.py`; Jacobian against central differences: relative error 7e-11; compiled version against the NumPy version: 8e-17).

Local search (`search/slp.py`): feasible sequential linear programming. Phase 1 makes a random start satisfy the order conditions at a radius `r0` (l1 residual, trust region). The climb repeats: linear programme maximising the increase of `r` on the linearised order conditions inside a box; Newton restoration of the order conditions on the positive entries at the new `r`. Stops when the box is below 1e-9.

Polish (`search/polish.py`): 80-digit least-norm Newton on the sparsity pattern; for a pattern with 25 positive entries, secant iteration on the `r`-component of the tangent to reach the maximum of `r` along the solution curve.

### Validation

- Benchmark tableau in canonical form: 21 positive entries of `P`, 4 positive slacks, the other 145 entries below 1e-15 in absolute value.
- Climb from the benchmark tableau at `r = 11.0`: 46 iterations to 11.2568736402; polish: `r = 11.25687364080741017122441472002067130894`; official `check.py` on the exported tableau: `C_50digit = 11.256873640807410`, `C_pinned = 11.256873`, `record_match`.
- 10 stages (`SSP_STAGES=10`, known optimum 6): 60 starts, 44 valid, 33 end at 6.0000.

### Searches, 17 stages

    python slp.py ms_run1.jsonl 3000 1000 11
    python slp.py ms_run2.jsonl 40000 100000 9          (stopped after 4,900 starts)
    python slp.py ms_small.jsonl 1500 200000 4 small    (climb with box at most 0.02)
    python slp.py ms_high.jsonl 3000 300000 4 high      (r0 in [10.2, 11.1])
    python kick.py ms_run1.jsonl 0 kick_rank0.jsonl 3
    python evolve.py evolve_run1.jsonl 1500 7 3 ms_run1.jsonl kick_rank0.jsonl

| Search | Runs | Valid | Ended at 11.2568736 | Above |
|---|---:|---:|---:|---:|
| Random starts, `r0` in [6.8, 10.2] | 7,900 | 7,199 | 239 | 0 |
| Random starts, short steps | 1,500 | 1,370 | 47 | 0 |
| Random starts, `r0` in [10.2, 11.1] | 3,000 | 1,297 | 97 | 0 |
| Recombination of the 40 best end points | 1,512 | 1,497 | 106 | 0 |
| Detours around the record: one zero entry forced to 0.03, 0.15 or 0.4, or one positive entry forbidden | 460 | 441 | 336 | 0 |
| Total | 14,372 | 11,804 | 825 | 0 |

"Valid" means that phase 1 reached the order conditions. 306 distinct end values (rounded to 5 decimals). Highest values and runs: 11.25687364 (825), 11.19356609 (343), 11.16571056 (601), 11.15824788 (102), 11.15754505 (642), 11.15411190 (123), 11.14777722 (117), 11.14711320 (24), 11.14570571 (239), 11.14427154 (611), 11.14002341 (1,458). Ten of the eleven highest values in the proposer's log coincide with these to 8 decimals; his 11.14698441 does not appear in these runs, and 11.14711320 is not in his list.

The largest float end values exceed `r*` by up to 4e-11; this is the tolerance of the float restoration (1e-13 on the order residuals), not a better method.

`python topdown.py 8 0.02` (start from the radius-12 skeleton, lower `r` in steps of 0.02 minimising the l1 order residual): first valid method at 11.04, climb to 11.0566.

Verdict on contribution (a): no tableau above the benchmark found.

## 2026-12-10

### Optimality conditions at the benchmark point

`python kkt_numeric.py` (80 digits, not rigorous): first-order conditions to 6e-76; the 145 multipliers of the zero entries between 0.0468 and 20.84; singular values of the 25×25 Jacobian of the active equations in the positive entries: 1.7e-82 and 6.4e-4; second-order term -2.469 (normalised residuals, unit tangent).

### Certificate

`python search/make_start_point.py proposer/submission/example_submission.json certificate` writes the centre; then

    python verify.py --benchmark proposer/submission/example_submission.json --out certificate/certificate.json
    python verify.py --prec 400 --eps 30 --benchmark proposer/submission/example_submission.json --out certificate/certificate_prec400_eps30.json

600 bits, box radius 1e-60 (`certificate/run_prec600_eps60.log`):

- Krawczyk: `max |K(X) - centre| ≤ 1.107e-113`: PASS.
- Pattern entries positive: PASS; smallest `slack(u_new) = 0.004435`.
- Multipliers of the 145 zero entries positive: PASS; smallest `0.0467699421711585… ± 3.4e-56` at `slack(y4)`. Cross-check of the two derivative codes on the pattern: 6.2e-56.
- 7×7 minor nonsingular: PASS; `λ·G''[t, t] = -11.637162367348… ± 4.2e-49`: PASS.
- `r* = 11.25687364080741017122441472002067130893959360894072922647928482693967 ± 1e-60`.
- Distance between the exact tableau and the benchmark tableau: at most 1.507e-11.

400 bits, box radius 1e-30: PASS with the same values.

SSP coefficient of the benchmark tableau by 110-digit bisection (tolerance 1e-55 on the margins): 11.25687364080741017105700249735, that is 1.674e-19 below `r*`.

### Other work in the same session

Before PC-90013 was chosen, the list of community problems was surveyed. After the searches, another problem (PC-852) was probed with linear programmes; the two known thresholds were reproduced and no improvement was found. That part is in the trajectory and is not used here.
