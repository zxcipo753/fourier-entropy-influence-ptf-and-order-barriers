"""Finite checks for spectral restrictions and polynomial thresholds. Python 3.8+."""

import ast
import itertools
import math
import random
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def close(a, b, label, tol=2e-9):
    check(abs(a - b) <= tol * (1 + max(abs(a), abs(b))), label)


def weight(x):
    return bin(x).count("1")


@lru_cache(None)
def levels(n):
    return tuple(weight(x) for x in range(1 << n))


def walsh(values):
    a = list(values)
    step = 1
    while step < len(a):
        for start in range(0, len(a), 2 * step):
            for j in range(start, start + step):
                u, v = a[j], a[j + step]
                a[j], a[j + step] = u + v, u - v
        step *= 2
    return a


def entropy(masses):
    return math.fsum(-p * math.log2(p) for p in masses if p > 0)


def integer_entropy(numerators, denominator):
    hist = Counter(numerators)
    return math.fsum(count * (p / denominator) * math.log2(denominator / p)
                     for p, count in sorted(hist.items()) if p)


def submasks(mask):
    values = [0]
    while mask:
        bit = mask & -mask
        values += [s | bit for s in values]
        mask ^= bit
    return values


class Spectrum:
    def __init__(self, name, table):
        self.name, self.f = name, table
        self.N = len(table)
        self.n = self.N.bit_length() - 1
        check(self.N == 1 << self.n and all(abs(x) == 1 for x in table), name)
        self.w = walsh(table)
        self.mass = [w * w for w in self.w]
        self.den = self.N ** 2
        check(sum(self.mass) == self.den, name + " Parseval")
        self.energy = [sum(self.mass[s] for s in range(self.N) if s & (1 << i))
                       for i in range(self.n)]
        for i, e in enumerate(self.energy):
            flips = sum(table[x] != table[x ^ (1 << i)] for x in range(self.N))
            check(e == self.N * flips, name + " directional edge count")
        self.I = sum(self.energy) / self.den
        self.H = integer_entropy(self.mass, self.den)
        self.Hmin = math.log2(self.den / max(self.mass))
        self.cache = {}

    def block(self, mask):
        if mask in self.cache:
            return self.cache[mask]
        inside = submasks(mask)
        outside = submasks((self.N - 1) ^ mask)
        marg = [sum(self.mass[s | t] for t in outside) for s in inside]
        mixture = [0] * len(inside)
        conditional = []
        for t in outside:
            row = walsh([self.f[t | s] for s in inside])
            row = [v * v for v in row]
            for j, v in enumerate(row):
                mixture[j] += v
            conditional.append(integer_entropy(row, len(inside) ** 2))
        check(marg == [len(outside) * z for z in mixture], self.name + " block marginal")
        hm = integer_entropy(marg, self.den)
        hc = math.fsum(conditional) / len(outside)
        inside_i = sum(v for i, v in enumerate(self.energy) if mask & (1 << i)) / self.den
        check(-2e-9 <= hm - hc <= (2 / math.log(2)) * (self.I - inside_i) + 2e-9,
              self.name + " entropy cost of mixing")
        self.cache[mask] = hm, hc, inside_i
        return self.cache[mask]

    def coordinate_tilt(self, i):
        bit = 1 << i
        q = self.energy[i] / self.den
        pairs = [(self.w[s] / self.N, self.w[s | bit] / self.N, weight(s))
                 for s in submasks((self.N - 1) ^ bit)]
        for u in (0.25, 0.5, 1.0):
            ent = []
            degrees = []
            for t in (u, -u):
                rows = [((a + t * b) ** 2, (1 - t * t) * b * b, k) for a, b, k in pairs]
                close(math.fsum(v + w for v, w, _ in rows), 1, self.name + " tilted mass")
                ent.append(entropy(z for v, w, _ in rows for z in (v, w)))
                degrees.append(math.fsum(k * v + (k + 1) * w for v, w, k in rows))
            erased = [(a * a + u * u * b * b, (1 - u * u) * b * b) for a, b, _ in pairs]
            hbar = entropy(z for row in erased for z in row)
            js = hbar - sum(ent) / 2
            check(js >= -2e-9, self.name + " Jensen-Shannon sign")
            close(self.I - sum(degrees) / 2, u * u * q, self.name + " expected influence drop")
            if u == 1:
                hm, hc, _ = self.block((self.N - 1) ^ bit)
                close(hbar, hm, self.name + " marginal at full reveal")
                close(sum(ent) / 2, hc, self.name + " endpoint entropy")
                check(js <= (2 / math.log(2)) * q + 2e-9, self.name + " coordinate log-Sobolev")

    def heat(self):
        k = levels(self.n)
        def metrics(t):
            raw = [w * math.exp(-2 * t * j) for w, j in zip(self.mass, k)]
            z = math.fsum(raw)
            p = [w / z for w in raw]
            mean = math.fsum(j * v for j, v in zip(k, p))
            slope = 2 * math.fsum((j - mean) * v * math.log2(v)
                                  for j, v in zip(k, p) if v)
            variance = math.fsum(v * (j - mean) ** 2 for j, v in zip(k, p))
            return entropy(p), mean, slope, -2 * variance
        step = 0.000015
        at = metrics(0.29)
        left, right = metrics(0.29 - step), metrics(0.29 + step)
        for j in (0, 1):
            close((right[j] - left[j]) / (2 * step), at[j + 2],
                  self.name + " noise derivative", tol=2e-7)

    def low_levels(self, d):
        k = levels(self.n)
        low = sum(v for j, v in zip(k, self.mass) if j <= d)
        powers = [3 ** (self.n - j) for j in range(self.n + 1)]
        for i, e in enumerate(self.energy):
            bit = 1 << i
            total = sum(v * powers[j] for s, (v, j) in enumerate(zip(self.mass, k)) if s & bit)
            check(total ** 2 * self.den <= e ** 3 * 3 ** (2 * (self.n - 1)),
                  self.name + " exact derivative hypercontractivity")
        for u in (1 / 3, 1 / (2 + math.log1p(self.I))):
            beta = (1 - u) / (1 + u)
            for tau in (0.01, 0.12, 0.4, 0.8, 1.0):
                small = sum(1 << i for i, e in enumerate(self.energy) if e <= tau * self.den)
                leak = sum(v for s, v in enumerate(self.mass) if k[s] <= d and s & small) / self.den
                bound = u ** (1 - d) * self.I * tau ** beta
                check(leak <= bound + 1e-10, self.name + " low-degree leakage")
        return low


def table(n, predicate):
    return [1 if predicate(x) else -1 for x in range(1 << n)]


def graph_terms(edges):
    return [(1 << i) | (1 << j) for i, j in edges]


def check_polynomial(spec, scores, d, low):
    if not any(scores):
        check(all(x == 1 for x in spec.f), "zero polynomial")
        return
    abssum, squares = sum(map(abs, scores)), sum(x * x for x in scores)
    check(all(k <= d or not w for k, w in zip(levels(spec.n), walsh(scores))),
          spec.name + " polynomial degree")
    check(low * squares >= spec.N * abssum ** 2, spec.name + " correlation projection")
    check(9 ** d * abssum ** 2 >= spec.N * squares, spec.name + " threshold low-level mass")
    B = 1 + spec.I
    L = 2 + math.log(B)
    tau = (9 ** (-d) / (2 * B * L ** (d - 1))) ** ((L + 1) / (L - 1))
    large = sum(1 << i for i, e in enumerate(spec.energy) if e > tau * spec.den)
    eligible = [spec.mass[s] for s in submasks(large) if weight(s) <= d]
    check(2 * 9 ** d * sum(eligible) >= spec.den, spec.name + " heavy coordinate set")
    check(max(eligible) * len(eligible) >= sum(eligible), spec.name + " heavy character count")
    check(spec.Hmin <= math.log2(2 * 9 ** d) + d * math.log2(1 + weight(large)) + 1e-9,
          spec.name + " logarithmic min-entropy")


def cover_check(spec, cover):
    c = math.log2(4 + math.e) + 2 * math.log2(math.e * math.pi)
    lam = sum(w for _, w in cover)
    for i in range(spec.n):
        check(sum(w for mask, w in cover if mask & (1 << i)) == 1, "fractional exact cover")
    upper = 0.0
    for mask, w in cover:
        marginal, conditional, influence = spec.block(mask)
        check(conditional <= c * influence + 1e-9, spec.name + " LTF fibers")
        upper += float(w) * marginal
    check(spec.H <= upper + 1e-9, spec.name + " fractional Shearer")
    check(upper <= (c + 2 * (float(lam) - 1) / math.log(2)) * spec.I + 1e-9,
          spec.name + " graph bound")


def build_cases():
    cases = []
    def add(name, n, fn):
        cases.append((name, table(n, fn), None, 2, []))
    def polynomial(name, n, terms, cover=()):
        scores = [sum(w * (-1 if weight(s & x) % 2 else 1) for s, w in terms)
                  for x in range(1 << n)]
        d = max([1] + [weight(s) for s, w in terms if w])
        for mask, _ in cover:
            check(all(not w or weight(s & mask) <= 1 for s, w in terms),
                  name + " affine restriction support")
        cases.append((name, [1 if z >= 0 else -1 for z in scores], scores, d, cover))

    add("tribes 3 by 3", 9, lambda x: any((x >> j) & 7 == 7 for j in (0, 3, 6)))
    add("delta-tribes", 7, lambda x: x & 3 == 3 or x & 12 == 12 or
        (x & 48 == 48 and x & 79 != 0))
    add("cyclic overlapping monotone DNF", 9,
        lambda x: any((x >> i) & (x >> ((i + 1) % 9)) & 1 for i in range(9)))
    add("unbalanced coordinate influences", 10, lambda x: x & 1 or x >> 1 == 511)
    add("monotone slice mixture", 9, lambda x: weight(x >> 1) >= 6 - 3 * (x & 1))
    add("recursive majority", 9, lambda x: sum(weight((x >> j) & 7) >= 2 for j in (0, 3, 6)) >= 2)
    add("symmetric mod three", 10, lambda x: weight(x) % 3 == 1)
    add("address", 11, lambda x: (x >> (3 + (x & 7))) & 1)
    add("iterated address", 7, lambda x: ((x >> (3 + ((x >> 1) & 1))) if x & 1 else
                                            (x >> (5 + ((x >> 2) & 1)))) & 1)
    add("read-once formula", 8, lambda x: ((x & 3 == 3) or (x & 12 == 12)) !=
        ((x & 48 != 0) and (x & 192 != 0)))
    add("bent inner product", 8, lambda x: weight((x & 15) & (x >> 4)) % 2)
    add("nonbent plateaued", 7, lambda x: (weight((x & 7) & ((x >> 3) & 7)) ^ (x >> 6)) & 1)
    add("Rubinstein", 16, lambda x: any(((x >> (4 * i)) & 15) in (3, 12) for i in range(4)))
    triples = (134, 125, 145, 234, 235, 126, 136, 246, 356, 456)
    masks = [sum(1 << (int(i) - 1) for i in str(t)) for t in triples]
    def kush(x):
        k = weight(x)
        value = k - k * (k - 1) // 2 + sum(x & m == m for m in masks)
        check(value in (0, 1), "Kushilevitz formula")
        return value
    add("Kushilevitz", 6, kush)
    def hod(x):
        v = x & 1
        for i in reversed(range(2, 6)):
            b = (x >> i) & 1
            v = (v and b) if i % 2 else (v or b)
        return bool(x & 3) and v
    add("OT-Hod six-bit gate", 6, hod)
    add("parity-reflected rare atom", 8, lambda x: (weight(x) % 2) != (x == 0))
    add("constant", 4, lambda x: True)
    polynomial("majority", 9, [(1 << i, 1) for i in range(9)], [(511, 1)])
    odd = sum(1 << i for i in (1, 3, 5, 7))
    even = 511 ^ odd
    path = [(s, i + 1) for i, s in enumerate(graph_terms((i, i + 1) for i in range(8)))]
    polynomial("weighted path with fields", 9, path + [(1, 11), (2, -9), (0, -2)],
               [(even, 1), (odd, 1)])
    rng = random.Random(260611)
    edges = graph_terms((i, j) for i in range(4) for j in range(4, 9))
    polynomial("dense signed bipartite form", 9,
               [(s, rng.choice((-8, -3, 1, 7))) for s in edges] + [(1, 13), (32, -7)],
               [(15, 1), (496, 1)])
    polynomial("sparse nonregular quadratic", 8, [(3, 80), (1, 79), (12, 3), (192, -2)],
               [(85, 1), (170, 1)])
    cycle = graph_terms((i, (i + 1) % 5) for i in range(5))
    c5 = [((1 << i) | (1 << ((i + 2) % 5)), Fraction(1, 2)) for i in range(5)]
    polynomial("odd cycle with ties", 5, [(s, 1) for s in cycle] + [(0, -1)], c5)
    polynomial("complete graph quadratic", 8,
               [(s, 1) for s in graph_terms(itertools.combinations(range(8), 2))] + [(0, 4)],
               [(1 << i, 1) for i in range(8)])
    polynomial("product of two majorities", 10,
               [(s, 1) for s in graph_terms((i, j) for i in range(5) for j in range(5, 10))],
               [(31, 1), (992, 1)])
    polynomial("trilinear form", 9,
               [(sum(1 << j for j in s), rng.choice((-5, 1, 4)))
                for s in itertools.product(range(3), range(3, 6), range(6, 9))],
               [(7, 1), (56, 1), (448, 1)])
    for i in range(30):
        n = 7 + i % 3
        terms = [(s, rng.randrange(-8, 9)) for s in range(1 << n)
                 if weight(s) <= 2 and (i % 2 or rng.random() < 0.26)]
        polynomial("random quadratic %02d" % i, n, terms or [(0, 0)])
    return cases


def check_all_small():
    counts = []
    for n in (1, 2, 3):
        N = 1 << n
        for b in range(1 << N):
            sp = Spectrum("exhaustive", [1 if b & (1 << x) else -1 for x in range(N)])
            for block in range(N):
                hm = sp.block(block)[0]
                other = sp.block((N - 1) ^ block)[0]
                check(sp.H <= hm + other + 1e-9, "joint entropy subadditivity")
            sp.low_levels(min(n, 2))
        counts.append(1 << N)
    return counts


def main():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    check(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), "bare assertion")
    print("Exhaustive truth tables for n=1,2,3:", *check_all_small())
    cases = build_cases()
    count_poly = count_cover = 0
    for name, truth, scores, d, cover in cases:
        sp = Spectrum(name, truth)
        low = sp.low_levels(d)
        sp.heat()
        mask = sum(1 << i for i in range(0, sp.n, 2))
        check(sp.H <= sp.block(mask)[0] + sp.block(sp.N - 1 - mask)[0] + 1e-9,
              name + " two-block bound")
        for i in sorted({sp.energy.index(min(sp.energy)), sp.energy.index(max(sp.energy))}):
            sp.coordinate_tilt(i)
        if scores is not None:
            count_poly += 1
            check_polynomial(sp, scores, d, low)
        if cover:
            count_cover += 1
            cover_check(sp, cover)
        if name == "OT-Hod six-bit gate":
            check(sum(sp.f) == 0 and sp.I > 1, "balanced OT gate")
            check(sp.H / (sp.I - 1) > 6.20, "OT-Hod amplification")
        if name == "Kushilevitz":
            check(sum(truth[0] != truth[1 << i] for i in range(6)) == 6 and
                  all(k <= 3 or not a for k, a in zip(levels(6), sp.w)), "Kushilevitz invariants")
    print("Named and seeded cases:", len(cases))
    print("Polynomial threshold representations:", count_poly)
    print("Integral or fractional affine-fiber covers:", count_cover)
    print("PASS: transforms, block mixtures, tilts, noise flow and low-degree witnesses")


if __name__ == "__main__":
    main()
