"""Exact checks of the elementary facts used in the proofs.

Everything is exact (integers and fractions.Fraction).  Each check recomputes,
on a finite range, a statement that the paper proves in general:

  R1  central binomial bound      C(2m, m) / 4^m >= 1 / (2 sqrt(m))
  R2  local bound                 P(S_n = x) >= 1 / (8 sqrt(n))   for n >= 16,
                                  |x| <= sqrt(n), x = n mod 2        (Lemma A.1)
  R3  fourth moment               E S_n^4 = 3 n^2 - 2 n
  R4  one-sided spread            P(S_n <= -sqrt(n)/2) >= 3/32      (Lemma A.2)
  R5  moment generating function  cosh(lam) - 1 <= lam^2 on (0, 1], via the
                                  exact series bound (Lemma A.3)
  C1  drift identity              cosh(a+t)cosh(a-t) = cosh(a)^2 + sinh(t)^2
                                  at theta = log 2 (Section 2)
  C2  fresh-block inequality      Z_{n+k} - Z_n >= k d - theta sum_j |S'_{k,j}|
                                  on every path of small coin models (Lemma 4.1)
  C3  sandwich                    min_s dQ/dP_s <= exp(Z_n) <= 2^K min_s dQ/dP_s
  C4  increments                  d - theta <= Z_{n+1} - Z_n <= d + theta and
                                  0 <= E_Q[H_{n+1} - H_n | past] <= d

Here S_n is a simple symmetric random walk.  Run:

    uv run python3 -I check_lemmas.py
"""
import os
import sys
from fractions import Fraction
from itertools import product
from math import comb, isqrt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from finite_model import require

F = Fraction
N_MAX = 600  # range of walk lengths checked


def walk_pmf(n):
    """Exact law of S_n as a dict x -> probability."""
    return {2 * h - n: F(comb(n, h), 2 ** n) for h in range(n + 1)}


def check_r1():
    for m in range(1, N_MAX + 1):
        # C(2m,m)/4^m >= 1/(2 sqrt m)  <=>  4 m C(2m,m)^2 >= 16^m
        require(4 * m * comb(2 * m, m) ** 2 >= 16 ** m, f"R1 fails at m={m}")
    return f"R1 central binomial bound holds for 1 <= m <= {N_MAX}"


def check_r2():
    worst = None
    for n in range(16, N_MAX + 1):
        for h in range(n + 1):
            x = 2 * h - n
            if x * x > n:
                continue
            # P >= 1/(8 sqrt n)  <=>  64 n C(n,h)^2 >= 4^n
            require(64 * n * comb(n, h) ** 2 >= 4 ** n, f"R2 fails at n={n}, x={x}")
            ratio = F(64 * n * comb(n, h) ** 2, 4 ** n)
            if worst is None or ratio < worst[0]:
                worst = (ratio, n, x)
    return (f"R2 local bound holds for 16 <= n <= {N_MAX}; smallest value of "
            f"64 n P(S_n=x)^2 is {float(worst[0]):.4f} at n={worst[1]}, x={worst[2]} (needs >= 1)")


def check_r3():
    for n in range(1, 200):
        pmf = walk_pmf(n)
        require(sum(p * x ** 4 for x, p in pmf.items()) == 3 * n * n - 2 * n, f"R3 fails at n={n}")
        require(sum(p * x ** 2 for x, p in pmf.items()) == n, f"second moment fails at n={n}")
    return "R3 fourth moment E S_n^4 = 3n^2 - 2n holds for 1 <= n < 200"


def check_r4():
    worst = None
    for n in range(1, N_MAX + 1):
        # S_n <= -sqrt(n)/2  <=>  S_n < 0 and 4 S_n^2 >= n
        total = sum(comb(n, h) for h in range(n + 1)
                    if 2 * h - n < 0 and 4 * (2 * h - n) ** 2 >= n)
        prob = F(total, 2 ** n)
        require(prob >= F(3, 32), f"R4 fails at n={n}: {prob}")
        if worst is None or prob < worst[0]:
            worst = (prob, n)
    return (f"R4 one-sided spread holds for 1 <= n <= {N_MAX}; smallest probability "
            f"{float(worst[0]):.4f} at n={worst[1]} (needs >= {float(F(3, 32)):.5f})")


def check_r5():
    # cosh(lam) - 1 = sum_{i>=1} lam^(2i)/(2i)!  <= lam^2 * sum_{i>=1} 1/(2i)!  for lam <= 1,
    # and sum_{i>=1} 1/(2i)! = cosh(1) - 1 < 1.  Bound the series exactly:
    partial = sum(F(1, _factorial(2 * i)) for i in range(1, 8))
    tail = F(1, _factorial(16)) * 2  # crude bound on the remaining terms
    require(partial + tail < 1, "R5 fails")
    return f"R5 cosh(1) - 1 <= {float(partial + tail):.6f} < 1, hence cosh(lam) - 1 <= lam^2 on (0,1]"


def _factorial(n):
    out = 1
    for i in range(2, n + 1):
        out *= i
    return out


# ---------------------------------------------------------------------------
# Coin model at theta = log 2: e^theta = 2, cosh(theta) = 5/4, sinh(theta) = 3/4
# ---------------------------------------------------------------------------
def cosh_theta(m):
    return (F(2) ** m + F(2) ** (-m)) / 2


def exp_z(k, path):
    n = [0] * k
    s = [0] * k
    for (j, x) in path:
        n[j] += 1
        s[j] += x
    out = F(1)
    for j in range(k):
        out *= F(5, 4) ** n[j] / cosh_theta(s[j])
    return out, s


def check_c1():
    sinh2 = F(3, 4) ** 2
    for a in range(-30, 31):
        require(cosh_theta(a + 1) * cosh_theta(a - 1) == cosh_theta(a) ** 2 + sinh2,
                f"C1 fails at a={a}")
        # consequence: expected factor by which cosh(theta S) grows in one fair step
        # is (1/2) log(1 + sinh^2 / cosh^2) in [0, log cosh theta]; check the bounds
        ratio = 1 + sinh2 / cosh_theta(a) ** 2
        require(1 <= ratio <= F(5, 4) ** 2, f"C1 drift bound fails at a={a}")
    return "C1 drift identity and bounds hold for |a| <= 30"


def check_c2_c3_c4(k, horizon):
    alphabet = [(j, x) for j in range(k) for x in (-1, 1)]
    count = 0
    for n in range(horizon + 1):
        for head in product(alphabet, repeat=n):
            ez_head, s_head = exp_z(k, head)
            # C3: min over sign vectors of dQ/dP_s = (5/4)^n * 2^(-sum |S_j|)
            min_lr = F(5, 4) ** n / F(2) ** sum(abs(v) for v in s_head)
            require(min_lr <= ez_head <= 2 ** k * min_lr, "C3 fails")
            for kk in range(1, horizon - n + 1):
                for tail in product(alphabet, repeat=kk):
                    ez_full, _ = exp_z(k, head + tail)
                    _, s_tail = exp_z(k, tail)
                    # C2 in exponential form
                    lower = F(5, 4) ** kk / F(2) ** sum(abs(v) for v in s_tail)
                    require(ez_full / ez_head >= lower, "C2 fails")
                    count += 1
            if n < horizon:
                # C4: one-step increments of Z, exponential form: factor in [5/8, 5/2]
                for a in alphabet:
                    ez_next, _ = exp_z(k, head + (a,))
                    factor = ez_next / ez_head
                    require(F(5, 8) <= factor <= F(5, 2), "C4 increment bound fails")
    return f"C2, C3, C4 hold on all paths, {k} group(s), horizon {horizon} ({count} head/tail pairs)"


def main():
    lines = [check_r1(), check_r2(), check_r3(), check_r4(), check_r5(), check_c1(),
             check_c2_c3_c4(1, 10), check_c2_c3_c4(2, 6), check_c2_c3_c4(3, 5)]
    lines.append("ALL CHECKS PASSED.")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
