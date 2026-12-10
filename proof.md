# A strict local maximiser of the SSP coefficient for 17 stages and order four

Physics Commons PC-90013. Notation as in the problem statement: `C(A, b)` is Kraaijevanger's radius of absolute monotonicity of an explicit Runge–Kutta tableau.

## Statement

**Theorem.** There is a 17-stage explicit Runge–Kutta tableau `(A*, b*)` of classical order four such that

1. `C(A*, b*) = r*` with `|r* - 11.256873640807410171224414720020671308939593608940729226479284| < 2e-60`;
2. there is a neighbourhood of `(A*, b*)` in which every other 17-stage order-four tableau has `C(A, b) < r*`;
3. every entry of `(A*, b*)` is within `1.6e-11` of the corresponding entry of the benchmark tableau `submission/example_submission.json` of the proposal.

The theorem is local. It does not say that `r*` is the optimum `C*_{17,4}`.

Numerical remark, not part of the theorem: by 110-digit bisection the benchmark tableau has `C = 11.25687364080741017105700249735`, which is `1.674e-19` below `r*`. It lies on the same one-parameter family of methods as `(A*, b*)`, slightly off the maximum.

## 1. Canonical form

Let `B = [[A, 0], [b^T, 0]]` (18×18, strictly lower triangular). For `r > 0` put

    P = rB(I + rB)^-1,      v = 1 - P1,      K = rB = P(I - P)^-1 = P + P^2 + … + P^17.

**Lemma 1.** The four inequalities of the problem statement hold at `r` if and only if `P ≥ 0` and `v ≥ 0`.

*Proof.* Block inversion gives `P = [[rA(I + rA)^-1, 0], [r b^T(I + rA)^-1, 0]]`. The row sums of the upper block are `1 - (I + rA)^-1 1`, and the last row sum is `r b^T(I + rA)^-1 1`. ∎

**Lemma 2.** If a tableau satisfies these inequalities at `R`, it satisfies them at every `0 < r < R`.

*Proof.* With `ρ = r/R` and `P_R`, `P_r` the matrices at the two radii, `P_r = ρ P_R (I - (1-ρ) P_R)^-1 = ρ Σ_k (1-ρ)^k P_R^(k+1)`, a finite sum of nonnegative matrices. Since `P_R 1 ≤ 1` and `P_R ≥ 0`, `P_R^(k+1) 1 ≤ 1`, hence `P_r 1 ≤ ρ Σ_k (1-ρ)^k 1 ≤ 1`. ∎

So the admissible radii of a tableau form an interval `(0, C(A, b)]`.

**Order conditions.** With `κ = K1` and `β^T` the last row of `K`, the eight conditions of the problem statement are `G_m(P, r) = ρ_m - c_m r^(k_m) = 0`, where

| m | ρ_m | c_m | k_m | condition |
|---|---|---|---|---|
| 1 | `κ_18` | 1 | 1 | `b^T 1 = 1` |
| 2 | `(Kκ)_18` | 1/2 | 2 | `b^T c = 1/2` |
| 3 | `(Kκ²)_18` | 1/3 | 3 | `b^T c² = 1/3` |
| 4 | `(K²κ)_18` | 1/6 | 3 | `b^T A c = 1/6` |
| 5 | `β·κ³` | 1/4 | 4 | `b^T c³ = 1/4` |
| 6 | `β·(κ∘Kκ)` | 1/8 | 4 | `b^T (c∘Ac) = 1/8` |
| 7 | `(K²κ²)_18` | 1/12 | 4 | `b^T A c² = 1/12` |
| 8 | `(K³κ)_18` | 1/24 | 4 | `b^T A² c = 1/24` |

(powers of vectors entrywise; the last column of `K` is zero, so `κ_18` does not enter the products). Each `G_m` is a polynomial in the entries of `P` and in `r`.

**Problem (Q).** Variables `x = (P_ij for i > j, v_i for i = 2..18)`, 170 numbers, and `r`. Maximise `r` subject to `x ≥ 0`, `Σ_j P_ij + v_i = 1` for every row `i = 2..18`, and `G(P, r) = 0`.

## 2. From (Q) to tableaux

**Lemma 3.** Let `(x*, r*)` be a strict local maximiser of (Q) and `B* = K*/r*`. Then `(A*, b*)` has order four, `C(A*, b*) = r*`, and statement 2 of the theorem holds.

*Proof.* Order four and admissibility at `r*` hold by construction, so `C(A*, b*) ≥ r*`. If `C(A*, b*) > r*`, Lemma 2 gives feasible points `(x(r), r)` of (Q) for `r` slightly above `r*`, converging to `(x*, r*)`: a contradiction. Let now `T_n → (A*, b*)` be order-four tableaux, different from it, with `C(T_n) ≥ r*`. By Lemma 2 they are admissible at `r*`, so `P_n = r* B_n (I + r* B_n)^-1` gives feasible points `(x_n, r*)` with `x_n → x*`. The map `B ↦ P` is injective at fixed `r*`, so `x_n ≠ x*`, and the objective equals `r*`: a contradiction with strictness. ∎

## 3. A sufficient condition

Let `(x*, r*)` be feasible for (Q), `Z = {k : x*_k = 0}`, and write `row(k)` for the row of the variable `x_k`.

**Proposition 4.** Suppose there are `λ ∈ R^8`, `ν ∈ R^17` and numbers `μ_k > 0` (`k ∈ Z`) with

    λ·∂G/∂x_k = ν_row(k)            (k ∉ Z),
    λ·∂G/∂x_k = ν_row(k) - μ_k      (k ∈ Z),
    1 + λ·∂G/∂r = 0

(derivatives at `(x*, r*)`; `∂G/∂v_i = 0`), and suppose `λ·G_xx[d, d] < 0` for every `d ≠ 0` in `R^170` with `d_Z = 0`, zero row sums and `G_x d = 0`. Then `(x*, r*)` is a strict local maximiser of (Q).

*Proof.* Put `L(x, r) = r + λ·G(x, r) + Σ_i ν_i (1 - Σ_{row(k)=i} x_k) + Σ_{k∈Z} μ_k x_k`. The three displayed relations say `∇L(x*, r*) = 0`, and `L = r + Σ_Z μ_k x_k ≥ r` at feasible points. Suppose feasible points `(x_n, r_n) ≠ (x*, r*)` converge to `(x*, r*)` with `r_n ≥ r*`. Let `δ_n` be the difference and, along a subsequence, `δ_n/|δ_n| → (d, d_r)`. Feasibility gives `G_x d + G_r d_r = 0`, zero row sums of `d`, `d_k ≥ 0` on `Z` and `d_r ≥ 0`. Multiplying the first relation by `λ`: `0 = Σ_i ν_i (row sum of d)_i - Σ_Z μ_k d_k - d_r`, hence `d_k = 0` on `Z` and `d_r = 0`; so `d ≠ 0` satisfies the three conditions of the hypothesis. Taylor's formula gives `r* ≤ r_n ≤ L(x_n, r_n) = r* + ½ ∇²L[δ_n, δ_n] + o(|δ_n|²)`; dividing by `|δ_n|²` and passing to the limit, `λ·G_xx[d, d] ≥ 0`: a contradiction. ∎

## 4. The certificate

**Pattern.** 25 entries of `x*` are positive (file `certificate/start_point.json` fixes which): stage `y_{i+1} = E(y_i)` for all `i` except

    y3    = v u + P E(y2)
    y7    = v u + P E(y5) + P E(y6)
    y8    = v u + P E(y7)
    y14   = P E(y6) + P E(y13)
    u_new = v u + P E(y11) + P E(y12) + P E(y17)

where `E(y) = y + (Δt/r) F(y)` and the weights in each line sum to 1. In each row the largest entry is written as 1 minus the others. This leaves 8 free entries `θ`; the 145 other entries are fixed at 0. In these coordinates `G` is a map `R^8 × R → R^8` with rational polynomial components, computed exactly by SymPy.

`verify.py` evaluates everything in Arb ball arithmetic and establishes:

- **C1 (Krawczyk).** For `F(θ, r, λ) = (G, G_θ^T λ, 1 + G_r·λ)`, 17 equations in 17 unknowns, the Krawczyk operator maps the box `X` of radius `1e-60` around the centre into its interior: `|K(X) - centre| ≤ 1.2e-113`. Hence `F` has exactly one zero `(θ*, r*, λ*)` in `X`. The statements below are verified for all points of `X`.
- **C2.** The 25 pattern entries are positive (smallest: `v(u_new) ≈ 0.004435`).
- **C3.** With `d_ij = λ·∂G/∂P_ij` computed from the matrix formula `dK = (I + K) dP (I + K)` (independently of the SymPy polynomials), `ν_i = 0` for the four rows with positive slack and `ν_i = d` at the dependent entry for the other rows: `ν_i > 0` for the 13 rows with zero slack, and `ν_i - d_ij > 0` for the 132 zero entries of `P`. The smallest of these 145 numbers is `0.0467699…` (slack of `y4`).
- **C4.** A 7×7 minor of `G_θ` is nonsingular, so the kernel of `G_θ` is contained in the line spanned by a vector `t` (enclosed), and `λ·G_θθ[t, t] = -11.637… < 0`.

**Why this gives the hypotheses of Proposition 4.** By C1, `G = 0`, and by C2 the point `x*` built from `θ*` is feasible with zero set exactly the 145 fixed entries. The derivative with respect to a free entry is `∂/∂x_k - ∂/∂x_dep(row)`, so `G_θ^T λ = 0` says that `λ·∂G/∂x_k` has one common value `ν_i` on the positive entries of row `i`; when the slack of the row is positive this value is `λ·∂G/∂v_i = 0`. For rows with one positive entry, `ν_i` is defined as its value there. C3 then gives `μ_k = ν_row(k) - λ·∂G/∂x_k > 0` on `Z` (for a zero slack, `μ = ν_i`). Directions `d` with `d_Z = 0` and zero row sums are exactly the images of `dθ ∈ R^8`, with `G_x d = G_θ dθ` and `G_xx[d, d] = G_θθ[dθ, dθ]`, so C4 is the second-order condition. Proposition 4 and Lemma 3 give statements 1 and 2; statement 3 is check 5 of `verify.py` (entrywise comparison of `K/r` on the box with the benchmark decimals).

A second run with 400 bits and box radius `1e-30` passes as well (`certificate/`).

## 5. What is and is not proved

- Proved, relying on Arb's ball arithmetic and on SymPy's exact polynomial arithmetic: the theorem above.
- Not proved: that `r*` is the global optimum. The searches in `log.md` (14,372 local searches, none above `r*`) are numerical evidence only.
- The floating-point search and the 80-digit polish only supply the pattern and the centre of the box; the certificate does not rely on them.
