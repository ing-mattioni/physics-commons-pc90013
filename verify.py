"""Standalone rigorous certificate: a strict local maximiser of the SSP coefficient among 17-stage,
order-4 explicit Runge-Kutta methods (Physics Commons PC-90013).  Needs only SymPy and python-flint (Arb).

Canonical form.  B = [[A, 0], [b^T, 0]] (18 x 18), P = r B (I + r B)^(-1), slacks v = 1 - P 1.
Kraaijevanger's conditions at radius r are P >= 0, v >= 0.  With K = P (I - P)^(-1) = r B the order
conditions are G_m(P, r) = rho_m(K) - c_m r^(k_m) = 0, m = 1..8.  Problem: maximise r over (P, v, r) with
P, v >= 0, every row of [P, v] summing to 1, G = 0.

Input: certificate/start_point.json, an approximate point (positive entries of [P, v] and r).  It only
fixes the sparsity pattern and the centre of the box; nothing in it is trusted.

Checks (ball arithmetic, all enclosures rigorous):
 1. Krawczyk test for F(theta, r, lam) = (G, G_theta^T lam, 1 + G_r . lam) = 0 on a box of radius 10^-EPS:
    a unique solution z* = (theta*, r*, lam*) in the box.  theta = free entries of the pattern (one entry
    per row is 1 minus the others).
 2. Every pattern entry is positive on the box.
 3. Every multiplier of a zero entry is positive on the box (strict complementarity).
 4. A 7 x 7 minor of G_theta is nonsingular on the box, so null(G_theta) is contained in span{t}, and
    lam . G_theta_theta[t, t] < 0 on the box (second-order sufficient condition).
 5. Optional: distance between the exact tableau and a decimal tableau (--benchmark file.json).

Usage: python verify.py [--start certificate/start_point.json] [--prec 600] [--eps 60]
                        [--benchmark example_submission.json] [--out certificate.json]
"""
import argparse
import json
import sys
import time
from fractions import Fraction

import sympy as sp
from flint import arb, arb_mat, ctx

N = 18
C_TARGET = [sp.Rational(1), sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6), sp.Rational(1, 4),
            sp.Rational(1, 8), sp.Rational(1, 12), sp.Rational(1, 24)]
POW = [1, 2, 3, 3, 4, 4, 4, 4]


def log(*a):
    print(*a, flush=True)


def name(var):
    i, j = var
    stage = "u_new" if i == N - 1 else f"y{i + 1}"
    return f"slack({stage})" if j is None else f"P({stage} <- y{j + 1})"


def load_start(path):
    d = json.load(open(path, encoding="utf-8"))
    approx = {}
    for i, j, v in d["P"]:
        approx[(i - 1, j - 1)] = v
    for i, v in d["slack"]:
        approx[(i - 1, None)] = v
    return approx, d["r"]


def parametrisation(approx):
    rows = {}
    for var in approx:
        rows.setdefault(var[0], []).append(var)
    assert sorted(rows) == list(range(1, N)), "every row 1..17 needs at least one positive entry"
    params, dep = [], {}
    for i in sorted(rows):
        ks = sorted(rows[i], key=lambda q: -float(approx[q]))
        dep[i] = ks[0]                                   # largest entry of the row = 1 - (the others)
        params += sorted(ks[1:], key=lambda q: (q[1] is None, q[1]))
    return rows, params, dep


def polynomials(rows, params, dep):
    th = [sp.Symbol(f"th{j}") for j in range(len(params))]
    r = sp.Symbol("r")
    lam = [sp.Symbol(f"lam{m}") for m in range(8)]
    val = {q: th[j] for j, q in enumerate(params)}
    for i, q in dep.items():
        val[q] = 1 - sum(val[p] for p in rows[i] if p != q)
    P = sp.zeros(N, N)
    for (i, j), v in val.items():
        if j is not None:
            P[i, j] = v
    Nm = sp.zeros(N, N)                                  # (I - P)^(-1) by forward substitution
    for i in range(N):
        Nm[i, i] = 1
        for j in range(i):
            if P[i, j] != 0:
                for c in range(j + 1):
                    Nm[i, c] += P[i, j] * Nm[j, c]
        for c in range(i):
            Nm[i, c] = sp.expand(Nm[i, c])
    K = Nm - sp.eye(N)
    kap = [sp.expand(sum(K[i, j] for j in range(i))) for i in range(N)]
    beta = [K[N - 1, j] for j in range(N)]

    def Kv(v):
        return [sp.expand(sum(K[i, j] * v[j] for j in range(i))) for i in range(N)]

    def dot(u, v):
        return sp.expand(sum(a * b for a, b in zip(u, v)))

    k2 = [sp.expand(a * a) for a in kap]
    k3 = [sp.expand(a * b) for a, b in zip(k2, kap)]
    Kk, Kk2 = Kv(kap), Kv(k2)
    KKk = Kv(Kk)
    rho = [kap[N - 1],                                   # r   b.1
           Kk[N - 1],                                    # r^2 b.c
           Kk2[N - 1],                                   # r^3 b.c^2
           KKk[N - 1],                                   # r^3 b.Ac
           dot(beta, k3),                                # r^4 b.c^3
           dot(beta, [a * b for a, b in zip(kap, Kk)]),  # r^4 b.(c o Ac)
           Kv(Kk2)[N - 1],                               # r^4 b.Ac^2
           Kv(KKk)[N - 1]]                               # r^4 b.A^2c
    G = [sp.expand(rho[m] - C_TARGET[m] * r ** POW[m]) for m in range(8)]
    return th, r, lam, G


class PolyEval:
    """Polynomial with exact rational coefficients, evaluated in ball arithmetic."""

    def __init__(self, expr, variables):
        p = sp.Poly(expr, *variables, domain="QQ")
        self.terms = [(mon, Fraction(int(c.p), int(c.q))) for mon, c in p.terms()]
        self.nvar = len(variables)
        self.maxdeg = [max([mon[i] for mon, _ in self.terms], default=0) for i in range(self.nvar)]

    def __call__(self, vals):
        pw = []
        for i in range(self.nvar):
            lst = [arb(1)]
            for _ in range(self.maxdeg[i]):
                lst.append(lst[-1] * vals[i])
            pw.append(lst)
        tot = arb(0)
        for mon, c in self.terms:
            t = arb(c.numerator) / arb(c.denominator)
            for i, e in enumerate(mon):
                if e:
                    t = t * pw[i][e]
            tot = tot + t
        return tot


def mid(a):
    return arb(a.mid())


def upper(a):
    return float(a.abs_upper())


def full_derivatives(Pm):
    """U[m][i, j] = d rho_m / d P_ij (18 x 18 ball matrices) and K, from the matrix formulas
    d K = (I + K) dP (I + K).  Independent of the SymPy polynomials."""
    I = arb_mat(N, N, [1 if i == j else 0 for i in range(N) for j in range(N)])
    Nm, Pk = I, I
    for _ in range(N - 1):                               # P is nilpotent: (I - P)^(-1) = sum_k P^k exactly
        Pk = Pk * Pm
        Nm = Nm + Pk
    K = Nm - I

    def col(v):
        return arb_mat(N, 1, v)

    def ent(M):
        return [M[i, 0] for i in range(N)]

    def had(u, v):
        return col([x * y for x, y in zip(ent(u), ent(v))])

    e = col([1] * N)
    a = col([0] * (N - 1) + [1])
    kap = K * e
    beta = K.transpose() * a
    k2 = had(kap, kap)
    k3 = had(k2, kap)
    Kk, Kk2 = K * kap, K * k2
    KKk = K * Kk
    Tb = K.transpose() * beta
    TTb = K.transpose() * Tb
    bk = had(beta, kap)
    terms = [
        [(a, e)],
        [(a, kap), (beta, e)],
        [(a, k2), (bk * 2, e)],
        [(a, Kk), (beta, kap), (Tb, e)],
        [(a, k3), (had(beta, k2) * 3, e)],
        [(a, had(kap, Kk)), (had(beta, Kk), e), (bk, kap), (K.transpose() * bk, e)],
        [(a, Kk2), (beta, k2), (had(Tb, kap) * 2, e)],
        [(a, KKk), (beta, Kk), (Tb, kap), (TTb, e)],
    ]
    NT = Nm.transpose()
    U = []
    for tl in terms:
        acc = arb_mat(N, N)
        for (u, w) in tl:
            acc = acc + (NT * u) * (Nm * w).transpose()
        U.append(acc)
    return U, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="certificate/start_point.json")
    ap.add_argument("--prec", type=int, default=600)
    ap.add_argument("--eps", type=int, default=60)
    ap.add_argument("--benchmark", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ctx.prec = args.prec
    t0 = time.time()
    approx, r_approx = load_start(args.start)
    rows, params, dep = parametrisation(approx)
    pattern = list(approx)
    npar = len(params)
    log(f"pattern: {len(pattern)} positive entries, {npar} free parameters, precision {args.prec} bits")
    th, r, lam, G = polynomials(rows, params, dep)
    V = th + [r] + lam
    nz = npar + 9
    assert nz == len(V) and npar == 8, "the certificate is written for a pattern with 8 free parameters"
    Fexpr = list(G) + [sp.expand(sum(lam[m] * sp.diff(G[m], th[j]) for m in range(8))) for j in range(npar)] \
        + [sp.expand(1 + sum(lam[m] * sp.diff(G[m], r) for m in range(8)))]
    Fpoly = [PolyEval(e, V) for e in Fexpr]
    Jpoly = [[PolyEval(sp.diff(e, v), V) for v in V] for e in Fexpr]
    W = th + [r]
    Gth_poly = [[PolyEval(sp.diff(G[m], th[j]), W) for j in range(npar)] for m in range(8)]
    Gr_poly = [PolyEval(sp.diff(G[m], r), W) for m in range(8)]
    log(f"exact polynomials: {sum(len(p.terms) for p in Fpoly)} terms in F ({time.time() - t0:.0f} s)")

    # centre of the box: Newton on midpoints (not part of the proof)
    z = [arb(approx[q]) for q in params] + [arb(r_approx)]
    M = arb_mat(npar + 1, 8, [Gth_poly[m][j](z) for j in range(npar) for m in range(8)] + [Gr_poly[m](z) for m in range(8)])
    rhs = arb_mat(npar + 1, 1, [0] * npar + [-1])
    l0 = (M.transpose() * M).solve(M.transpose() * rhs)
    z = [mid(v) for v in z] + [mid(l0[m, 0]) for m in range(8)]
    for itn in range(12):
        Fz = arb_mat(nz, 1, [p(z) for p in Fpoly])
        J = arb_mat(nz, nz, [Jpoly[i][j](z) for i in range(nz) for j in range(nz)])
        d = J.solve(Fz)
        z = [mid(z[i] - d[i, 0]) for i in range(nz)]
        res = max(upper(p(z)) for p in Fpoly)
        log(f"  Newton {itn}: max |F| = {res:.2e}")
        if res < 10.0 ** (-(args.eps + 40)):
            break

    # 1. Krawczyk test
    rad = arb(10) ** (-args.eps)
    X = [arb(v.mid(), rad.mid()) for v in z]
    Fz = arb_mat(nz, 1, [p(z) for p in Fpoly])
    Jmid = arb_mat(nz, nz, [Jpoly[i][j](z) for i in range(nz) for j in range(nz)])
    Yi = Jmid.inv()
    Y = arb_mat(nz, nz, [mid(Yi[i, j]) for i in range(nz) for j in range(nz)])
    JX = arb_mat(nz, nz, [Jpoly[i][j](X) for i in range(nz) for j in range(nz)])
    I = arb_mat(nz, nz, [1 if i == j else 0 for i in range(nz) for j in range(nz)])
    D = arb_mat(nz, 1, [arb(0, rad.mid()) for _ in range(nz)])
    Kr = (Y * Fz) * (-1) + (I - Y * JX) * D              # K(X) - centre
    worst = max(upper(Kr[i, 0]) for i in range(nz))
    ok_kraw = worst < 0.5 * 10.0 ** (-args.eps)
    log(f"1. Krawczyk: max |K(X) - centre| <= {worst:.3e}, box radius 1e-{args.eps}: {'PASS' if ok_kraw else 'FAIL'}")
    theta_X, r_X, lam_X = X[:npar], X[npar], X[npar + 1:]

    # 2. positivity of the pattern
    val = {q: theta_X[j] for j, q in enumerate(params)}
    for i, q in dep.items():
        val[q] = arb(1) - sum((val[p] for p in rows[i] if p != q), arb(0))
    ok_pos = all(val[q] > 0 for q in pattern)
    smallest = min(pattern, key=lambda q: float(val[q].mid()))
    log(f"2. pattern entries > 0: {'PASS' if ok_pos else 'FAIL'}; smallest {name(smallest)} = {float(val[smallest].mid()):.6f}")

    # 3. multipliers of the zero entries
    Pm = arb_mat(N, N)
    for (i, j) in pattern:
        if j is not None:
            Pm[i, j] = val[(i, j)]
    U, Kmat = full_derivatives(Pm)
    dP = arb_mat(N, N)
    for m in range(8):
        dP = dP + U[m] * lam_X[m]                        # dP[i, j] = lam . dG/dP_ij
    slack_rows = {i for (i, j) in pattern if j is None}
    nu = {i: (arb(0) if i in slack_rows else dP[i, dep[i][1]]) for i in range(1, N)}
    pset = set(pattern)
    mult = []
    for i in range(1, N):
        if (i, None) not in pset:
            mult.append((nu[i], (i, None)))
        for j in range(i):
            if (i, j) not in pset:
                mult.append((nu[i] - dP[i, j], (i, j)))
    ok_mult = all(mu > 0 for mu, _ in mult)
    mu_min = min(mult, key=lambda q: float(q[0].mid()))
    cons = max(upper(dP[i, j] - nu[i]) for (i, j) in pattern if j is not None)
    log(f"3. multipliers of the {len(mult)} zero entries > 0: {'PASS' if ok_mult else 'FAIL'}; "
        f"smallest {mu_min[0]} at {name(mu_min[1])}")
    log(f"   cross-check of the two derivative codes on the pattern: max |lam.dG/dP - nu| <= {cons:.2e}")

    # 4. second-order sufficient condition
    Gth_X = [[Gth_poly[m][j](theta_X + [r_X]) for j in range(npar)] for m in range(8)]
    best = None
    for m0 in range(8):                                  # choose the best-conditioned 7 x 7 minor numerically
        keep = [m for m in range(8) if m != m0]
        for j0 in range(npar):
            others = [j for j in range(npar) if j != j0]
            sub = sp.Matrix([[sp.Float(float(Gth_X[m][j].mid())) for j in others] for m in keep])
            dv = abs(float(sub.det()))
            if best is None or dv > best[0]:
                best = (dv, m0, j0)
    _, m0, j0 = best
    keep = [m for m in range(8) if m != m0]
    others = [j for j in range(npar) if j != j0]
    M7 = arb_mat(7, 7, [Gth_X[m][j] for m in keep for j in others])
    b7 = arb_mat(7, 1, [-Gth_X[m][j0] for m in keep])
    try:
        tsol = M7.solve(b7)                              # succeeds only if every matrix in the ball is nonsingular
        ok_minor = True
    except ZeroDivisionError:
        ok_minor = False
    qform = None
    ok_sosc = False
    if ok_minor:
        tvec = [None] * npar
        tvec[j0] = arb(1)
        for q, j in enumerate(others):
            tvec[j] = tsol[q, 0]
        qform = arb(0)
        for m in range(8):
            for a in range(npar):
                for b in range(npar):
                    h = sp.diff(G[m], th[a], th[b])
                    if h != 0:
                        qform = qform + lam_X[m] * PolyEval(h, W)(theta_X + [r_X]) * tvec[a] * tvec[b]
        ok_sosc = bool(qform < 0)
    log(f"4. 7 x 7 minor of G_theta nonsingular: {'PASS' if ok_minor else 'FAIL'}; "
        f"lam.G''[t, t] = {qform} < 0: {'PASS' if ok_sosc else 'FAIL'}")

    r_str = r_X.mid().str(70, radius=False)
    log(f"r* = {r_str} +/- 1e-{args.eps}")
    dist = None
    if args.benchmark:
        data = json.load(open(args.benchmark, encoding="utf-8"))
        dist = 0.0
        for i in range(17):
            for j in range(17):
                f = Fraction(data["A"][i][j])
                dist = max(dist, upper(Kmat[i, j] / r_X - arb(f.numerator) / arb(f.denominator)))
        for j in range(17):
            f = Fraction(data["b"][j])
            dist = max(dist, upper(Kmat[17, j] / r_X - arb(f.numerator) / arb(f.denominator)))
        log(f"5. max |exact tableau - {args.benchmark}| <= {dist:.3e}")
    all_ok = ok_kraw and ok_pos and ok_mult and ok_minor and ok_sosc
    log("CERTIFICATE:", "PASS" if all_ok else "FAIL", f"({time.time() - t0:.0f} s)")
    if args.out:
        json.dump({
            "pass": bool(all_ok), "precision_bits": args.prec, "box_radius": f"1e-{args.eps}",
            "r_centre": r_str,
            "pattern_centre": {name(q): val[q].mid().str(65, radius=False) for q in sorted(pattern, key=lambda q: (q[0], q[1] is None, q[1] or 0))},
            "lambda_centre": [v.mid().str(40, radius=False) for v in lam_X],
            "krawczyk_max_deviation": worst,
            "smallest_multiplier": {"value": mu_min[0].mid().str(30, radius=False), "entry": name(mu_min[1])},
            "second_order_term": qform.mid().str(30, radius=False) if qform is not None else None,
            "distance_to_benchmark_tableau": dist,
        }, open(args.out, "w", encoding="utf-8"), indent=1)
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
