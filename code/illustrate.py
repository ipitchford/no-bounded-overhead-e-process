"""Illustration only (fixed-seed Monte Carlo; nothing here is used in a proof).

Labeled coins with K equally likely groups and bias theta = log 2, data drawn
from the alternative Q (fair coins).  On the same simulated paths we record

  T        first n with Z_n >= L                 (the level-specific rule)
  T_scaled first n with Z_n - K log 2 >= L       (crossing of the e-process exp(Z)/2^K)
  sigma    first n with max_{m<=n} [Z_m - log(m(m+1))] >= L
                                                  (the calibrated process of the parent release)

and print the mean number of extra observations each e-process needs beyond T.
The table shows the pattern behind the theorems: the cost of the simple
e-process grows roughly in proportion to K (somewhat more than K log 2 / d,
because the evidence slope near the crossing is below d), whereas the cost of
the calibrated process changes slowly with K.

Run:  uv run python3 -I illustrate.py
"""
import math
import random
import sys

THETA = math.log(2.0)
D = math.log(math.cosh(THETA))
LEVEL = 20.0
PATHS = 2000
SEED = 20261206


def logcosh(v):
    v = abs(v)
    return v + math.log1p(math.exp(-2.0 * v)) - math.log(2.0)


def one_path(k, rng):
    sums = [0] * k
    z = 0.0
    n = 0
    t_plain = t_scaled = t_cal = None
    best_cal = -math.inf
    shift = k * math.log(2.0)
    while t_plain is None or t_scaled is None or t_cal is None:
        n += 1
        j = rng.randrange(k)
        x = 1 if rng.random() < 0.5 else -1
        old = sums[j]
        sums[j] = old + x
        z += D - (logcosh(THETA * sums[j]) - logcosh(THETA * old))
        if t_plain is None and z >= LEVEL:
            t_plain = n
        if t_scaled is None and z - shift >= LEVEL:
            t_scaled = n
        best_cal = max(best_cal, z - math.log(n * (n + 1)))
        if t_cal is None and best_cal >= LEVEL:
            t_cal = n
    return t_plain, t_scaled, t_cal


def mean_se(values):
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, math.sqrt(var / len(values))


def main():
    rng = random.Random(SEED)
    print(f"theta = log 2, d = {D:.4f}, level L = {LEVEL:g}, {PATHS} paths per row, seed {SEED}")
    print("  K   mean T    extra of exp(Z)/2^K (s.e.)   K log2/d   extra of calibrated (s.e.)")
    for k in (1, 2, 4, 8, 16, 32):
        rows = [one_path(k, rng) for _ in range(PATHS)]
        m_t, _ = mean_se([r[0] for r in rows])
        m_s, se_s = mean_se([r[1] - r[0] for r in rows])
        m_c, se_c = mean_se([r[2] - r[0] for r in rows])
        print(f"{k:3d}  {m_t:7.1f}   {m_s:9.1f} ({se_s:4.1f})            {k * math.log(2) / D:7.1f}   "
              f"{m_c:9.1f} ({se_c:4.1f})")


if __name__ == "__main__":
    sys.exit(main())
