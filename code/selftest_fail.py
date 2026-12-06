"""Confirms that the checking code can fail, including under `python -O`.

Two deliberately false statements are fed to the same machinery the real
checks use.  The script succeeds only if both are rejected.

  1. `require(False, ...)` must raise even when assertions are disabled.
  2. exp(Z_n) itself (not divided by 2^K) must be rejected as an e-process
     in the two-group coin model: its Snell value exceeds one.
"""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from finite_model import CheckFailed, require
from check_novelty import coin_model, coin_exp_z


def main():
    caught = 0
    try:
        require(False, "deliberate failure")
    except CheckFailed:
        caught += 1

    model, signs = coin_model([Fraction(1, 2), Fraction(1, 2)])
    ok, values = model.is_e_process(lambda path: coin_exp_z(2, path), 6)
    try:
        require(ok, "exp(Z) is not an e-process")
    except CheckFailed:
        caught += 1
    if caught != 2:
        raise SystemExit("selftest: a false statement was accepted")
    print(f"optimised mode (python -O): {not __debug__}")
    print("deliberately false statement 1 rejected: require(False)")
    print(f"deliberately false statement 2 rejected: exp(Z) has Snell value "
          f"{max(values)} (= {float(max(values)):.4f}) > 1 at horizon 6, two groups")
    print("SELFTEST PASSED: the checks fail when they should.")


if __name__ == "__main__":
    sys.exit(main())
