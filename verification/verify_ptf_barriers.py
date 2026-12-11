"""Standalone exact-rational verification for degree-2 PTF barriers and reductions:
- Exact divergence of global Z/I on balanced, regular, bipartite degree-2 PTFs (Eqs. 1-6)
- Block-query entropy identity & H(F) <= 32 I(F) on the counterexample family (Eqs. 7-8)
- General cheap-query criterion H(f) - (H(f_+)+H(f_-))/2 <= I_i (16 + log2(Var/I_i)) (Eq. 9)
- Dimension-free logarithmic min-entropy certificate for degree-2 PTFs (Eq. 10)
- Rare-activation reduction for degree-2 PTFs (Eq. 11)
- Prior gated-z per-coordinate counterexample verification
Zero bare assert statements; byte-identical under python3 -I -B and python3 -O.
"""

import ast
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path


def need(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sgn(x):
    return 1 if x >= 0 else -1


def harms(n):
    h = [F(0)]
    for i in range(1, n + 1):
        h.append(h[-1] + F(1, i))
    return h


def walsh(vals):
    c = list(vals)
    step = 1
    while step < len(c):
        for lo in range(0, len(c), 2 * step):
            for i in range(lo, lo + step):
                a, b = c[i], c[i + step]
                c[i], c[i + step] = a + b, a - b
        step *= 2
    return c


def profile(vals):
    c = walsh(vals)
    n = (len(c) - 1).bit_length()
    den = len(c) ** 2
    ii, W = [0] * n, [0] * (n + 1)
    for t, x in enumerate(c):
        if not x:
            continue
        a = x * x
        W[t.bit_count()] += a
        v = t
        while v:
            low = v & -v
            ii[low.bit_length() - 1] += a
            v -= low
    return c, [F(a, den) for a in ii], [F(a, den) for a in W]


def Z(ii, W):
    h = harms(len(ii))
    return (sum(x * h[j] for j, x in enumerate(ii))
            - sum(k * (h[k] - 1) * x for k, x in enumerate(W)))


def ln12(x):
    t = (x - 1) / (x + 1)
    t2 = t * t
    y = t
    acc = F(0)
    for j in range(14):
        acc += 2 * y / (2 * j + 1)
        y *= t2
    return acc, acc + 2 * y / (29 * (1 - t2))


L2, U2 = ln12(F(2))


@lru_cache(None)
def logiv(x):
    x = F(x)
    need(x >= 1, "log domain")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    if x < (1 << k):
        k -= 1
    lo, hi = ln12(x / (1 << k))
    lo = k + lo / U2
    hi = k + hi / L2
    D = 1 << 40
    return (F((lo.numerator * D) // lo.denominator, D),
            F(-((-hi.numerator * D) // hi.denominator), D))


def entropy_iv(pairs):
    lo, hi = F(0), F(0)
    for mult, prob in pairs:
        if prob and mult:
            a, b = logiv(F(1) / prob)
            lo += mult * prob * a
            hi += mult * prob * b
    return lo, hi


def Hcoeff(c):
    counts = Counter(x * x for x in c if x)
    return entropy_iv((num, F(q, len(c) ** 2)) for q, num in counts.items())


def pi(v):
    return F(comb(v - 1, (v - 1) // 2), 1 << (v - 1))


def J(v):
    return v * pi(v) if v else F(0)


def majamp(v, k):
    if not v:
        return F(int(k == 0))
    if k % 2 == 0:
        return F(0)
    l, j = (v - 1) // 2, (k - 1) // 2
    return pi(v) * ((-1) ** j) * comb(l, j) / comb(2 * l, 2 * j)


def Hmaj(v):
    return entropy_iv((comb(v, k), majamp(v, k) ** 2) for k in range(v + 1))


def check_ptf(prof):
    c, ii, W = prof
    den = len(c) ** 2
    I = sum(ii)
    need(sum(W) == 1 and sum(W[:3]) * 81 >= 1, "PTF low mass")
    tau = 1 / (486 * (1 + I)) ** 2
    heavy = sum(1 << i for i, x in enumerate(ii) if x > tau)
    mass = 0
    mx = 0
    di = [0] * len(ii)
    for t, a in enumerate(c):
        if t.bit_count() <= 2:
            q = a * a
            if not (t & ~heavy):
                mass += q
                mx = max(mx, q)
            v = t
            while v:
                low = v & -v
                di[low.bit_length() - 1] += q
                v -= low
    for x, e in zip(ii, di):
        need(F(e, den) ** 2 <= 9 * x ** 3, "derivative low mass")
    need(162 * mass >= den, "heavy-set mass")
    need(162 * (1 + I / tau) ** 2 * mx >= den, "degree-two max atom")
    need(F(c[0] ** 2, den) >= 1 - I, "bias bound")


def check_family(b, m, s):
    n = b + b * m + s
    p = F(1, 1 << b)
    vals, qs = [], []
    for mask in range(1 << n):
        active = [t for t in range(b) if not (mask >> t) & 1]
        R = s - 2 * (mask >> (b + b * m)).bit_count() if s else 1
        terms = [m - 2 * ((mask >> (b + t * m)) & ((1 << m) - 1)).bit_count()
                 for t in active]
        q = (b * m + 1) * (len(active) - 1) * R + sum(terms)
        leaf = sgn(terms[0]) if len(active) == 1 else sgn((len(active) - 1) * R)
        need(q != 0 and sgn(q) == leaf, "switch value")
        qs.append(q)
        vals.append(leaf)

    prof = profile(vals)
    c, ii, W = prof
    check_ptf(prof)
    expected = [b * p] * b + [p * pi(m)] * (b * m)
    if s:
        expected += [(1 - b * p) * pi(s)] * s
        need(sum(vals) == 0, "balanced")
    need(ii == expected, "switch influences")
    if s == b:
        _, qi, qw = profile(qs)
        need(b * max(qi) <= 2 * sum(qw[1:]), "regularity")

    W2 = [F(0)] * (n + 1)
    atoms = Counter()

    def add(k, num, prob):
        W2[k] += num * prob
        if prob:
            atoms[prob] += num

    default_scales = []
    for e in range(b + 1):
        de = int(e == 0) - p * ((-1) ** e) * (b + 2 - 2 * e)
        num = comb(b, e)
        default_scales.append((num, de ** 2))
        for j in range(s + 1):
            add(e + j, num * comb(s, j), (de * majamp(s, j)) ** 2)
        for j in range(1, m + 1):
            add(e + j, b * num * comb(m, j), (p * majamp(m, j)) ** 2)
    need(W == W2, "W formula")
    observed = Counter(F(x * x, len(c) ** 2) for x in c if x)
    need(atoms == observed, "atom formula")

    h = harms(n)

    def D(k):
        return k * (h[k] - 1)

    groups = [(b * p, b), (p * pi(m), b * m)]
    if s:
        groups.append(((1 - b * p) * pi(s), s))
    pos, expr = 0, F(0)
    for lam, size in sorted(groups, reverse=True):
        expr += lam * (D(pos + size) - D(pos))
        pos += size
    expr -= sum(D(k) * x for k, x in enumerate(W2))
    best = Z(sorted(ii, reverse=True), W)
    need(best == expr and best <= Z(list(reversed(ii)), W), "Z order/formula")
    Iz = b * p * J(m)
    need(best >= Iz * (h[b * m] - 1 - h[b + m - 1]), "accessible-support bound")
    need(best >= Iz * (h[b] - 2 - F(b - 1, m)), "group harmonic bound")

    Hlo, Hhi = Hcoeff(c)
    dlo, dhi = entropy_iv(default_scales)
    sm, sM = Hmaj(s)
    mm, mM = Hmaj(m)
    leaflo = (1 - b * p) * sm + b * p * mm
    leafhi = (1 - b * p) * sM + b * p * mM
    need(Hlo <= leafhi + dhi + 2 * b * b * p and Hhi >= leaflo + dlo + 2 * b * b * p,
         "entropy identity")
    need(Hhi <= leaflo + 16 * b * b * p, "block-query cost")
    need(sM <= 32 * J(s) and mM <= 32 * J(m), "leaf FEI")
    need(Hhi <= 32 * sum(ii), "switch FEI")


def check_queries(vals, prof):
    c, ii, W = prof
    V = 1 - W[0]
    upper = Hcoeff(c)[1]
    for i, x in enumerate(ii):
        if not x:
            continue
        h0 = Hcoeff(walsh([a for t, a in enumerate(vals) if not (t >> i) & 1]))
        h1 = Hcoeff(walsh([a for t, a in enumerate(vals) if (t >> i) & 1]))
        need(upper - (h0[0] + h1[0]) / 2 <= x * (16 + logiv(V / x)[0]), "query criterion")


def check_activation(vals, r):
    c, ii, _ = profile(vals)
    new = vals + [-1] * (((1 << r) - 1) * len(vals))
    prof = profile(new)
    cc, jj, _ = prof
    check_ptf(prof)
    p = F(1, 1 << r)
    alpha = F(vals.count(1), len(vals))
    need(sum(jj) == p * sum(ii) + 2 * r * p * alpha, "activation influence")
    if F(1, 2) < p * sum(ii) <= 1:
        need(F(1, 2) <= sum(jj) <= 2, "unit window")
    for a in range(1 << r):
        for t in range(1, len(vals)):
            need(cc[a * len(vals) + t] == c[t], "activation coefficient")
    need(Hcoeff(cc)[0] >= p * (Hcoeff(c)[1] - 1), "activation entropy")


def prior_gate():
    r, m = 5, 11
    vals = []
    for v in range(1 << (r + m + 1)):
        sx = r - 2 * (v & ((1 << r) - 1)).bit_count()
        sy = m - 2 * ((v >> r) & ((1 << m) - 1)).bit_count()
        z = 1 - 2 * (v >> (r + m))
        vals.append(sgn((r - sx) * (2 * sy + 1) + z))
    prof = profile(vals)
    c, ii, _ = prof
    check_ptf(prof)
    p = F(1, 1 << r)
    need(ii == [p] * r + [(1 - p) * pi(m)] * m + [p], "prior gate influences")
    h = harms(r + m)
    zbit = 1 << (r + m)
    num = sum(x * x * (h[-1] - h[t.bit_count() - 1])
              for t, x in enumerate(c) if t & zbit and x)
    need(F(num, len(c) ** 2) / p ==
         h[-1] - p * sum(comb(r, j) * h[j] for j in range(r + 1)), "prior gate Z_z")


def extremes():
    for which in range(5):
        vals = []
        n = 8
        for t in range(1 << n):
            x = [1 - 2 * ((t >> i) & 1) for i in range(n)]
            if which == 0:
                q = sum(x) ** 2 - 13
            elif which == 1:
                q = (19 * x[0] - 7 * x[1] + 3 * x[2]) * (2 + sum(x[3:])) + x[-1]
            elif which == 2:
                q = sum((3 ** i) * x[i] * x[i + 1] for i in range(n - 1)) - 81
            elif which == 3:
                q = 2 * sum(x) - 2 * n + 1
            else:
                q = 1
            vals.append(sgn(q))
        prof = profile(vals)
        check_ptf(prof)
        check_queries(vals, prof)
        check_activation(vals, 2)


def main():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    need(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), "AST bare assert check")
    for args in [(2, 3, 0), (3, 3, 3), (4, 3, 0), (5, 1, 0), (2, 1, 5)]:
        check_family(*args)
    for b in (8, 9):
        m = 2 * ((4 ** b + 2 * b * b - 1) // (2 * b * b)) + 1
        I = F(b, 1 << b) * (b + J(m))
        need(F(1, 2) <= I <= 2, "bounded-I parameters")
    need(65537 >= 3 * 128 ** 2 and
         F(2, 3) * (harms(64)[64] - 2 - F(63, 65537)) > F(9, 5),
         "finite global Z/I certificate")
    prior_gate()
    extremes()
    print("PASS: Track 1 Pass 2 Z/I divergence, cheap-query, min-entropy & activation checks")


if __name__ == "__main__":
    main()
