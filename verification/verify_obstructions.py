"""Standalone verification for FEI/FMEI obstructions (FEI/FMEI obstructions, monotone FMEI,
exact Gaussian ensemble identity, and Z/I diagnostics on extremal & degree-2 PTF families).
Zero bare assert statements; byte-identical under python3 -I -B and python3 -O.
"""

import ast
import math
import random
from fractions import Fraction as F
from math import comb, prod
from pathlib import Path


def need(ok, label, data=None):
    if not ok:
        raise RuntimeError(f"{label}: {data}")


def C(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def walsh_table(v):
    L = len(v)
    b = list(v)
    h = 1
    while h < L:
        for j in range(0, L, 2 * h):
            for s in range(j, j + h):
                x, y = b[s], b[s + h]
                b[s], b[s + h] = x + y, x - y
        h *= 2
    return b


def spectrum_test(v, exact_H_check=True):
    L = len(v)
    n = (L - 1).bit_length()
    need(L == 1 << n and all(y in (-1, 1) for y in v), "table")
    b = walsh_table(v)
    D = L * L
    W0 = [0] * (n + 1)
    A0 = [0] * n
    for s, a in enumerate(b):
        W0[s.bit_count()] += a * a
        for i in range(n):
            if (s >> i) & 1:
                A0[i] += a * a
    W = [F(x, D) for x in W0]
    A = [F(x, D) for x in A0]
    I, V = sum(A), 1 - W[0]
    need(sum(W) == 1 and I == sum(k * x for k, x in enumerate(W)), "Parseval/I")
    inc = True
    for i in range(n):
        bit = 1 << i
        need(A[i] == F(sum(v[s] != v[s ^ bit] for s in range(L)), L), "edge", i)
        inc &= all(v[s] >= v[s | bit] for s in range(L) if not (s & bit))
    small = sum(F(k, 3 ** (k - 1)) * W[k] for k in range(1, n + 1))
    need(small ** 2 <= I ** 2 * max(A, default=0), "(9)")
    if inc:
        need(all(A[i] == F(b[1 << i], L) for i in range(n)), "(4)")
        if V > F(1, 2):
            K = int(2 * I / V)
            need(V ** 2 <= 4 * I ** 2 * max(A) * 3 ** (2 * (K - 1)), "monotone FMEI step")
    H = [F(0)]
    for r in range(1, n + 1):
        H.append(H[-1] + F(1, r))
    Z = sum(a * H[r] for r, a in enumerate(sorted(A, reverse=True)))
    Z -= sum(x * sum(H[:k]) for k, x in enumerate(W))
    need(Z >= 0, "(10)")
    if exact_H_check:
        ent = math.fsum(-(a * a / D) * math.log2(a * a / D) for a in b if a != 0)
        rhs = (4.0 + 2.0 * math.log2(math.e)) * float(I) + 2.0 * math.log2(math.e) * float(Z)
        need(ent <= rhs + 1e-9, "(11) entropy bound", (ent, rhs))
    return W, A, (Z / I if I else F(0)), I


def middle_test(t, quadratic):
    need(t >= 1, "t")
    if quadratic:
        n = 16 * t * t
        k, R, factor = n // 2, n // 2 - 2 * t, 4
        expected_num = 4 * C(n // 2 - 1, R // 2)
    else:
        n = 4 * t + 1
        k, R, factor = 2 * t + 1, 2 * t, 2
        expected_num = 2 * C(2 * t, t)
    num = factor * abs(sum((-1) ** s * C(k - 1, s) * C(n - k, R - s) for s in range(R + 1)))
    need(num == expected_num, "middle coefficient", (n, k, R))
    b, N = F(num, 2 ** n), C(n, k)
    mass = N * b * b
    j = (4 * (n + 1) ** 3 - 1).bit_length()
    need(mass * (n + 1) ** 3 >= 1 and F(1, 2 ** j) <= mass / 4, "accuracy scale")
    need((N * b / 2) ** 2 * 4 * (n + 1) ** 4 >= 2 ** n, "(3)")
    for keep in (F(1, 2), F(0)):
        err = mass * (1 - keep) ** 2
        need((N * b - N * b * keep) ** 2 == N * err, "block equality")
    return n, j, mass


def elem(u, k):
    a = [1] + [0] * k
    for x in u:
        for j in range(k, 0, -1):
            a[j] += x * a[j - 1]
    return a[k]


def mixture_test(w, k, components, probs):
    b, n, M = 2 ** w, w * 2 ** w, len(components)
    need(w >= 2 and 1 <= k <= w and M == len(probs), "mixture dimensions")
    need(sum(probs) == 1 and all(z >= 0 for z in probs), "mixture probs")
    r = [F(0)] * b
    for u, z in zip(components, probs):
        need(len(u) == n and min(u) > 0, "weights")
        den = elem(u, k)
        need(den ** n >= C(n, k) ** n * prod(u) ** k, "(6)")
        for d in range(b):
            r[d] += z * F(elem(u[d * w:(d + 1) * w], k), den)
    need(prod(r) * b ** (k * b) <= M ** ((k - 1) * b), "mixture geometric mean")
    q = F(b - 1, b)
    count = b * sum(C(w, h) for h in range((w + 1) // 2, w + 1))
    need(count * 4 * q ** (2 * b - 2) / b ** 2 >= 2 * q ** (2 * b - 2), "one-block mass")
    need(3 * q ** (b - 1) >= 1, "constant in (7)")


def gaussian_ensemble_exact_check(n):
    # Exact formula from Section 5 of Pass 1:
    # E_A[W_k] = C(n,k) 2^{-n} sum_{h=0}^n [z^h](1-z)^k(1+z)^{n-k} (1 - 2 arccos(r_h)/pi)
    denom = n * (n - 1) // 2
    vals = []
    for h in range(n + 1):
        rh = 1.0 - 2.0 * h * (n - h) / denom
        rh = max(-1.0, min(1.0, rh))
        vals.append(1.0 - 2.0 * math.acos(rh) / math.pi)
    EW = []
    for k in range(n + 1):
        # Coeffs of (1-z)^k (1+z)^(n-k)
        s = 0.0
        for h in range(n + 1):
            c_h = sum(((-1) ** a) * C(k, a) * C(n - k, h - a) for a in range(max(0, h - (n - k)), min(k, h) + 1))
            s += c_h * vals[h]
        EW.append(C(n, k) * s / (2 ** n))
    need(abs(sum(EW) - 1.0) < 1e-9, "Gaussian Parseval", (n, sum(EW)))
    EI = sum(k * w for k, w in enumerate(EW))
    expected_EI = n * math.acos(1.0 - 4.0 / n) / math.pi
    need(abs(EI - expected_EI) < 1e-9, "Gaussian EI identity", (n, EI, expected_EI))
    for d in range(1, n + 1):
        tail = sum(EW[d:])
        need(d * tail * tail <= 16.0 + 1e-9, "Gaussian tail bound", (n, d, d * tail * tail))
    # Also check EZ bound
    H = [0.0]
    for r in range(1, n + 1):
        H.append(H[-1] + 1.0 / r)
    # Upper bound on E_A Z using h_{i_r-1} <= h_{n-1}
    ez_ub = sum(w * (k * H[n - 1] - sum(H[:k])) for k, w in enumerate(EW))
    need(ez_ub <= 16.0 * math.sqrt(n) + 1e-9, "Gaussian EZ bound", (n, ez_ub))
    return EI, ez_ub


def truth_table_from_pred(n, pred):
    # Bit i set means x_i = -1, bit i clear means x_i = +1
    return [1 if pred(mask) else -1 for mask in range(1 << n)]


def main():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    need(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), "AST bare assert check")

    # 1. Middle-level spectral L1 obstruction tests
    for t in range(1, 9):
        for quad in (False, True):
            middle_test(t, quad)

    # Cross-check exhaustive truth tables for Majority n=5,9,13 and complete-graph quadratic n=16
    for t in (1, 2, 3):
        n = 4 * t + 1
        tbl = truth_table_from_pred(n, lambda m: n - 2 * m.bit_count() >= 0)
        W, _, _, _ = spectrum_test(tbl)
        _, _, mass = middle_test(t, False)
        need(W[2 * t + 1] == mass, "exhaustive Majority middle mass", n)

    # n=16 complete-graph quadratic: sum_{i<j} x_i x_j >= 0 <=> |sum x_i| >= 4
    n16 = 16
    tbl16 = truth_table_from_pred(n16, lambda m: abs(n16 - 2 * m.bit_count()) >= 4)
    W16, _, zr16, I16 = spectrum_test(tbl16)
    _, _, mass16 = middle_test(1, True)
    need(W16[8] == mass16, "exhaustive n=16 quadratic middle mass", (W16[8], mass16))

    # 2. Mixture reference-measure obstruction tests
    for w in (2, 3, 4):
        n = w * (2 ** w)
        u = [[1] * n, [i + 1 for i in range(n)], [1 + (i // w) % 3 for i in range(n)]]
        for k in range(1, w + 1):
            mixture_test(w, k, u, [F(1, 6), F(1, 3), F(1, 2)])

    # 3. Exact Gaussian ensemble checks (n = 4..20)
    for n in (4, 6, 8, 12, 16, 20):
        gaussian_ensemble_exact_check(n)

    # 4. Extremal monotone & non-monotone spectrum checks + Z/I diagnostics
    cases = []
    cases.append(("constant", truth_table_from_pred(4, lambda m: True)))
    cases.append(("dictator", truth_table_from_pred(4, lambda m: (m & 1) == 0)))
    cases.append(("AND_8", truth_table_from_pred(8, lambda m: m == 0)))
    cases.append(("Tribes_3x3", truth_table_from_pred(9, lambda m: any(((m >> j) & 7) == 0 for j in (0, 3, 6)))))
    cases.append(("Tribes_3x4", truth_table_from_pred(12, lambda m: any(((m >> j) & 7) == 0 for j in (0, 3, 6, 9)))))
    cases.append(("cyclic_win3_n9", truth_table_from_pred(9, lambda m: any((((m >> i) & 1) == 0 and ((m >> ((i + 1) % 9)) & 1) == 0 and ((m >> ((i + 2) % 9)) & 1) == 0) for i in range(9)))))
    cases.append(("x1_or_Tribes3x3", truth_table_from_pred(10, lambda m: ((m & 1) == 0) or any((((m >> 1) >> j) & 7) == 0 for j in (0, 3, 6)))))
    cases.append(("Maj3_rec_9", truth_table_from_pred(9, lambda m: sum(((m >> j) & 7).bit_count() <= 1 for j in (0, 3, 6)) >= 2)))
    # Triangle indicator in K_5 (10 edges)
    edges_k5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    eidx = {e: idx for idx, e in enumerate(edges_k5)}
    tris = [(eidx[(a, b)], eidx[(a, c)], eidx[(b, c)]) for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)]
    cases.append(("K5_triangle", truth_table_from_pred(10, lambda m: any(((m >> u) & 1) == 0 and ((m >> v) & 1) == 0 and ((m >> w) & 1) == 0 for u, v, w in tris))))
    cases.append(("Address_11", truth_table_from_pred(11, lambda m: ((m >> (3 + (m & 7))) & 1) == 0)))
    cases.append(("mod3_10", truth_table_from_pred(10, lambda m: (m.bit_count() % 3) == 1)))

    worst_mon = (0.0, "")
    for name, tbl in cases:
        _, _, zr, I = spectrum_test(tbl)
        if float(zr) > worst_mon[0]:
            worst_mon = (float(zr), name)

    # 5. Deterministic degree-2 PTF Z/I stress tests (hybrids + products + cliques)
    rng = random.Random(20261210)
    worst_q = (0.0, "")
    for n in (8, 12):
        # Hybrid M x_0 x_1 + sum B_ij x_i x_j >= theta
        B = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                B[i][j] = rng.choice((-1, 1))
        for M in (0, 1, n, n * (n - 1) // 2 + 2):
            for theta in (0, 1):
                tbl = []
                for mask in range(1 << n):
                    xs = [-1 if (mask >> i) & 1 else 1 for i in range(n)]
                    val = M * xs[0] * xs[1]
                    for i in range(n):
                        xi = xs[i]
                        for j in range(i + 1, n):
                            val += B[i][j] * xi * xs[j]
                    tbl.append(1 if val >= theta else -1)
                _, _, zr, _ = spectrum_test(tbl)
                if float(zr) > worst_q[0]:
                    worst_q = (float(zr), f"hybrid_n{n}_M{M}_th{theta}")

        # Product of two LTFs with overlapping supports, both sides of tie
        w1 = [rng.choice((-3, -1, 1, 2, 5)) for _ in range(n)]
        w2 = [rng.choice((-4, -2, 1, 3, 6)) for _ in range(n)]
        for tie_sign in (True, False):
            tbl = []
            for mask in range(1 << n):
                xs = [-1 if (mask >> i) & 1 else 1 for i in range(n)]
                val = sum(a * b for a, b in zip(w1, xs)) * sum(a * b for a, b in zip(w2, xs))
                tbl.append(1 if (val >= 0 if tie_sign else val > 0) else -1)
            _, _, zr, _ = spectrum_test(tbl)
            if float(zr) > worst_q[0]:
                worst_q = (float(zr), f"prodLTF_n{n}_tie{tie_sign}")

    print(f"Max Z/I on general/monotone fixtures: {worst_mon[0]:.6f} ({worst_mon[1]})")
    print(f"Max Z/I on degree-2 PTF fixtures: {worst_q[0]:.6f} ({worst_q[1]})")
    print(f"Complete-graph n=16 quadratic Z/I: {float(zr16):.6f}")
    print("PASS: Track 1 Pass 1 obstructions, monotone FMEI, Gaussian identity & Z/I checks")


if __name__ == "__main__":
    main()
