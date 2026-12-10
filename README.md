# PC-90013: a certified strict local maximum at the benchmark SSPRK(17,4) method

Physics Commons problem PC-90013, "Largest SSP coefficient of 17-stage fourth-order explicit Runge–Kutta methods" (issue 290 of OpenRSI-Foundation/physics-commons).

## Result

**Partial result (proved, computer-assisted).** There is an exact 17-stage order-four method `(A*, b*)` with

    C(A*, b*) = r* = 11.256873640807410171224414720020671308939593608940729226479284…   (± 2e-60)

that is a strict local maximiser of the SSP coefficient: every other order-four 17-stage tableau close to it has a smaller coefficient. The benchmark tableau of the proposal agrees with `(A*, b*)` to `1.6e-11` in every entry. Statement and proof: `proof.md`.

**Negative result (numerical).** 14,372 local searches of five kinds, in a formulation different from the proposer's, found no method with coefficient above `r*`; 825 of them ended at `r*`. No tableau with `C_pinned > 11.256873` is submitted.

Not claimed: that `r*` is the optimum `C*_{17,4}`, or any new upper bound.

## The method in canonical form

With `E(y) = y + (Δt/r*) F(y)` and `y1 = u`, every stage is `y_{i+1} = E(y_i)` except

    y3    = 0.046107 u + 0.953893 E(y2)
    y7    = 0.450577 u + 0.011262 E(y5) + 0.538162 E(y6)
    y8    = 0.019560 u + 0.980440 E(y7)
    y14   = 0.500679 E(y6) + 0.499321 E(y13)
    u_new = 0.004435 u + 0.053498 E(y11) + 0.177170 E(y12) + 0.764897 E(y17)

(weights rounded; 75 digits in `certificate/start_point.json`, Butcher form with 60 digits in `submission/exact_maximiser.json`). Only 25 of the 170 canonical entries are positive.

## Check the certificate

    pip install sympy python-flint
    python verify.py --benchmark <example_submission.json of the proposer> --out certificate.json

About 4 minutes. `verify.py` is self-contained: exact polynomials from SymPy, ball arithmetic from Arb. It prints five checks (Krawczyk test, positivity of the pattern, positivity of the 145 multipliers, second-order condition, distance to the benchmark tableau) and `CERTIFICATE: PASS`. Recorded runs: `certificate/run_prec600_eps60.log` and `certificate/run_prec400_eps30.log`.

The official checker on `submission/exact_maximiser.json` (`check.py` at commit 7596edb of github.com/xallace/physics-commons-p3, unmodified) gives `C_50digit = 11.256873640807410`, `C_pinned = 11.256873`, `record_match` (`submission/check_output.txt`).

## Searches

`search/slp.py` works in the canonical form `P = rB(I + rB)^-1`, where admissibility is `P ≥ 0`, row sums at most 1. From a method valid at `r`, a linear programme raises `r` on the linearised order conditions and a Newton step restores them; `r` never decreases and every iterate is a valid method. With 10 stages the search finds the known optimum 6 in 33 of 44 valid starts.

| Search (17 stages) | Runs | Valid | Ended at `r*` | Above |
|---|---:|---:|---:|---:|
| Random starts | 7,900 | 7,199 | 239 | 0 |
| Random starts, short steps | 1,500 | 1,370 | 47 | 0 |
| Random starts at high radius | 3,000 | 1,297 | 97 | 0 |
| Recombination of the 40 best end points | 1,512 | 1,497 | 106 | 0 |
| Detours around the record (one entry forced or forbidden) | 460 | 441 | 336 | 0 |
| Total | 14,372 | 11,804 | 825 | 0 |

306 distinct end values; the highest are 11.25687364, 11.19356609, 11.16571056, 11.15824788, 11.15754505 (`data/end_values.csv`; structures of the best twelve in `data/top_end_points.json`). These end points are floating-point results; only the first is certified.

## Files

| Path | Content |
|---|---|
| `proof.md` | Statement and proof |
| `verify.py` | The certificate |
| `certificate/` | Starting point, outputs and logs of two runs |
| `submission/` | Exact maximiser as a Butcher tableau, verdict of the official checker |
| `search/` | Search, polish and test code (NumPy, SciPy, Numba, mpmath) |
| `data/` | End values of all searches |
| `log.md` | Work log |
| `trace/` | Redacted AI trajectory |

The scripts in `search/` that read the proposer's files look for them in `proposer/` (a checkout of github.com/xallace/physics-commons-p3 at commit 7596edb9dfc7c70d8c9159515d8e30b818a00fca) or in the folder named by the environment variable `PC90013_PROPOSER`.

## Sources

- Problem statement: https://github.com/OpenRSI-Foundation/physics-commons/issues/290
- Benchmark tableau, checker, README and work log of the proposer: https://github.com/xallace/physics-commons-p3/tree/7596edb9dfc7c70d8c9159515d8e30b818a00fca (`submission/example_submission.json`, `check.py`, `README.md`, `log.md`, `record_verdict.json`). His search code was not used.
- Upper bounds by others, read for context: issue 396 of the same repository, the catalogue summary of issue 311, and https://github.com/DTitovAI/physics-commons-research/blob/74022c4daf10d8f579a2ffae74ee5dd6d84c16f7/pc-90013/proof.md (the substochastic form of `P` and its monotonicity in `r` appear there).

## Tools

Claude Code with Claude Fable 5.2 (Anthropic) wrote and ran the code and drafted the texts. Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 (HiGHS), Numba 0.68.1, mpmath 1.3.0, SymPy 1.14.0, python-flint 0.9.0 (Arb). Windows 11, Intel i7-1355U.

## Contributor

Claudio Mattioni (independent researcher, GitHub: ing-mattioni), solver. The work was carried out by the AI agent named above under his direction; he is responsible for this submission.

## License

Text, data and logs: CC BY 4.0. Code (`verify.py`, `search/`): MIT (see `LICENSE-CODE`).
