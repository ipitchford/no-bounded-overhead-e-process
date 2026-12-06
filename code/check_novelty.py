"""Exact checks of the novelty inequality (Lemma 3.1 of the paper) on small models.

For each model and each test process the script
  1. certifies, by an exact Snell-envelope computation under every rival, that the
     process is an e-process up to the horizon (sup over stopping times <= 1);
  2. evaluates the left side of the novelty inequality exactly for several
     choices of stopping times and rival sets, and checks that it is <= 1.

It also recomputes two identities used in the paper for the labeled-coin model
(the mixture density exp(-Z_n) and the product form of the posterior) and the
worked value 367/340 from Paper 10 of the parent release.

Run:  uv run python3 -I check_novelty.py
"""
import os
import random
import sys
from fractions import Fraction
from itertools import product

# `python -I` does not put the script folder on the path; add it explicitly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from finite_model import FiniteModel, crossing_times, novelty_sum, check_stopping_times, require

F = Fraction


# ---------------------------------------------------------------------------
# Labeled coins with bias theta = log 2:  e^theta = 2, cosh(theta) = 5/4.
# ---------------------------------------------------------------------------
def coin_model(freqs):
    k = len(freqs)
    alphabet = [(j, x) for j in range(k) for x in (-1, 1)]
    q = {(j, x): F(freqs[j]) / 2 for (j, x) in alphabet}
    signs = list(product((-1, 1), repeat=k))
    rivals = []
    for s in signs:
        # P_s(x | j) = 2^(s_j x) / (2 cosh theta) = 2^(s_j x) * 2/5
        rivals.append({(j, x): F(freqs[j]) * F(2) ** (s[j] * x) * F(2, 5) for (j, x) in alphabet})
    prior = [F(1, len(signs))] * len(signs)
    return FiniteModel(alphabet, q, rivals, prior), signs


def coin_stats(k, path):
    n = [0] * k
    s = [0] * k
    for (j, x) in path:
        n[j] += 1
        s[j] += x
    return n, s


def cosh_theta(m):  # cosh(m log 2)
    return (F(2) ** m + F(2) ** (-m)) / 2


def tanh_theta(m):  # tanh(m log 2)
    return (F(4) ** m - 1) / (F(4) ** m + 1)


def coin_exp_z(k, path):
    n, s = coin_stats(k, path)
    out = F(1)
    for j in range(k):
        out *= F(5, 4) ** n[j] / cosh_theta(s[j])
    return out


def check_coin_identities(freqs, horizon):
    model, signs = coin_model(freqs)
    k = len(freqs)
    for n in range(horizon + 1):
        for path in model.paths(n):
            require(model.mixture_lr(path) == coin_exp_z(k, path),
                    "mixture likelihood ratio is not exp(Z_n)")
            _, s = coin_stats(k, path)
            post = model.posterior(path)
            for idx, sg in enumerate(signs):
                prod = F(1)
                for j in range(k):
                    prod *= (1 + sg[j] * tanh_theta(s[j])) / 2
                require(post[idx] == prod, "posterior is not the product form")
    return True


def paper10_example():
    """One group, s = +1: stop at time 1 on heads, at time 2 on tails."""
    model, signs = coin_model([F(1)])
    s_plus = signs.index((1,))
    p = model.rivals[s_plus]
    total = F(0)
    head, tail = (0, 1), (0, -1)
    total += p[head] * coin_exp_z(1, (head,))
    for second in (head, tail):
        total += p[tail] * p[second] * coin_exp_z(1, (tail, second))
    return total


# ---------------------------------------------------------------------------
# Test processes for the coin model
# ---------------------------------------------------------------------------
def coin_processes(model, signs, k, horizon, rng):
    def scaled(path):  # exp(Z_n) / 2^K
        return coin_exp_z(k, path) / 2 ** k

    def min_lr(path):  # min over rivals of q/p_s
        qv = model.q_prob(path)
        return min(qv / model.p_prob(s, path) for s in range(len(signs)))

    def running_max(path):  # H_t of Paper 9: max_{1<=n<=t} exp(Z_n) / (n(n+1))
        best = F(0)
        for n in range(1, len(path) + 1):
            best = max(best, coin_exp_z(k, path[:n]) / (n * (n + 1)))
        return best

    def time_mixture(path):  # sum_{1<=n<=t} exp(Z_n) / (n(n+1))
        return sum(coin_exp_z(k, path[:n]) / (n * (n + 1)) for n in range(1, len(path) + 1))

    # A random nonnegative process, normalised by its largest Snell value so
    # that it is an e-process and the constraint is tight for some rival.
    table = {}

    def raw(path):
        if path not in table:
            table[path] = F(rng.randint(0, 12), 4) * coin_exp_z(k, path)
        return table[path]

    worst = max(model.snell_value(raw, s, horizon) for s in range(len(signs)))

    def random_tight(path):
        return raw(path) / worst

    # exp(Z) itself, normalised the same way (tight version of `scaled`).
    worst_z = max(model.snell_value(lambda p: coin_exp_z(k, p), s, horizon) for s in range(len(signs)))

    def z_tight(path):
        return coin_exp_z(k, path) / worst_z

    return {
        "exp(Z)/2^K": scaled,
        "min likelihood ratio": min_lr,
        "running max of exp(Z_n)/(n(n+1))": running_max,
        "time mixture of exp(Z_n)/(n(n+1))": time_mixture,
        "random process / Snell value": random_tight,
        "exp(Z) / Snell value": z_tight,
    }


def coin_set_rules(model, signs, k, rng):
    def map_singleton(i, prefix):
        post = model.posterior(prefix)
        best = max(range(len(signs)), key=lambda s: (post[s], -s))
        return frozenset([best])

    def resolved_cylinder(threshold):
        def rule(i, prefix):
            _, s = coin_stats(k, prefix)
            keep = []
            for idx, sg in enumerate(signs):
                ok = True
                for j in range(k):
                    if abs(s[j]) >= threshold and sg[j] * s[j] < 0:
                        ok = False
                if ok:
                    keep.append(idx)
            return frozenset(keep)
        return rule

    memo = {}

    def random_sets(i, prefix):
        key = (i, prefix)
        if key not in memo:
            memo[key] = frozenset(s for s in range(len(signs)) if rng.random() < 0.5)
        return memo[key]

    def everything(i, prefix):
        return frozenset(range(len(signs)))

    return {
        "posterior mode": map_singleton,
        "cylinder, threshold 1": resolved_cylinder(1),
        "cylinder, threshold 2": resolved_cylinder(2),
        "random sets": random_sets,
        "all rivals": everything,
    }


def run_model(name, model, processes, set_rules, horizon, thresholds, out):
    worst_overall = F(0)
    exact_one = []  # cases in which the left side equals one exactly
    for pname, proc in processes.items():
        ok, values = model.is_e_process(proc, horizon)
        require(ok, f"{name}: {pname} is not an e-process (Snell values {values})")
        out.append(f"  process: {pname}; largest Snell value over rivals = {max(values)} "
                   f"(= {float(max(values)):.6f})")
        # (a) crossing times of increasing thresholds
        cross = crossing_times(model, proc, thresholds, horizon)
        check_stopping_times(model, cross, horizon)
        # (b) deterministic times 1..horizon
        det = {path: list(range(1, horizon + 1)) for path in model.paths(horizon)}
        for sname, rule in set_rules.items():
            for label, times in (("threshold crossings", cross), ("all fixed times", det)):
                value = novelty_sum(model, proc, horizon, times, rule)
                require(value <= 1, f"{name}: novelty inequality fails for {pname}, {sname}, {label}: {value}")
                worst_overall = max(worst_overall, value)
                if value == 1:
                    exact_one.append(f"{pname} / {sname} / {label}")
                out.append(f"    sets: {sname:22s} times: {label:19s} left side = {float(value):.6f}")
    out.append(f"  largest left side in this model: {worst_overall} (= {float(worst_overall):.6f}) <= 1")
    out.append(f"  cases with left side exactly 1 in this model: {len(exact_one)}")
    for case in exact_one:
        out.append(f"    exactly 1: {case}")
    return worst_overall


def generic_model():
    """A small asymmetric model with a non-uniform prior (no symmetry at all)."""
    alphabet = ["a", "b", "c"]
    q = {"a": F(1, 3), "b": F(1, 3), "c": F(1, 3)}
    rivals = [
        {"a": F(1, 2), "b": F(1, 4), "c": F(1, 4)},
        {"a": F(1, 5), "b": F(3, 5), "c": F(1, 5)},
        {"a": F(1, 4), "b": F(1, 8), "c": F(5, 8)},
        {"a": F(2, 5), "b": F(2, 5), "c": F(1, 5)},
    ]
    prior = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]
    return FiniteModel(alphabet, q, rivals, prior)


def generic_processes(model, horizon, rng):
    nr = len(model.rivals)

    def min_lr(path):
        qv = model.q_prob(path)
        return min(qv / model.p_prob(s, path) for s in range(nr))

    worst_w = max(model.snell_value(model.mixture_lr, s, horizon) for s in range(nr))

    def mixture_tight(path):
        return model.mixture_lr(path) / worst_w

    table = {}

    def raw(path):
        if path not in table:
            table[path] = F(rng.randint(0, 9), 3)
        return table[path]

    worst = max(model.snell_value(raw, s, horizon) for s in range(nr))

    def random_tight(path):
        return raw(path) / worst

    return {
        "min likelihood ratio": min_lr,
        "mixture likelihood ratio / Snell value": mixture_tight,
        "random process / Snell value": random_tight,
    }


def generic_set_rules(model, rng):
    nr = len(model.rivals)

    def map_singleton(i, prefix):
        post = model.posterior(prefix)
        return frozenset([max(range(nr), key=lambda s: (post[s], -s))])

    memo = {}

    def random_sets(i, prefix):
        key = (i, prefix)
        if key not in memo:
            memo[key] = frozenset(s for s in range(nr) if rng.random() < 0.5)
        return memo[key]

    return {"posterior mode": map_singleton, "random sets": random_sets,
            "all rivals": lambda i, prefix: frozenset(range(nr))}


def main():
    out = []
    rng = random.Random(20261206)

    value = paper10_example()
    require(value == F(367, 340), f"Paper 10 example gives {value}, expected 367/340")
    out.append(f"Paper 10 worked example: E_P[exp(Z_tau)] = {value} (expected 367/340)")

    configs = [
        ("coins, 1 group", [F(1)], 9, [F(3, 2), F(2), F(3), F(4)]),
        ("coins, 2 groups (1/2, 1/2)", [F(1, 2), F(1, 2)], 7, [F(1, 2), F(1), F(3, 2), F(2)]),
        ("coins, 2 groups (2/3, 1/3)", [F(2, 3), F(1, 3)], 7, [F(1, 2), F(1), F(3, 2), F(2)]),
        ("coins, 3 groups (1/2, 1/3, 1/6)", [F(1, 2), F(1, 3), F(1, 6)], 5, [F(1, 4), F(1, 2), F(1)]),
    ]
    for _, freqs, horizon, _ in configs:
        check_coin_identities(freqs, horizon)
        out.append(f"coin identities (mixture density, posterior product) hold exactly: "
                   f"frequencies {[str(f) for f in freqs]}, all paths up to length {horizon}")

    overall = F(0)
    for name, freqs, horizon, thresholds in configs:
        model, signs = coin_model(freqs)
        k = len(freqs)
        out.append(f"MODEL {name}; horizon {horizon}; thresholds {[str(t) for t in thresholds]}")
        procs = coin_processes(model, signs, k, horizon, rng)
        rules = coin_set_rules(model, signs, k, rng)
        overall = max(overall, run_model(name, model, procs, rules, horizon, thresholds, out))

    model = generic_model()
    horizon = 6
    out.append(f"MODEL asymmetric 3-letter model, 4 rivals, prior (1/2,1/4,1/8,1/8); horizon {horizon}")
    overall = max(overall, run_model("generic", model, generic_processes(model, horizon, rng),
                                     generic_set_rules(model, rng), horizon,
                                     [F(1, 2), F(1), F(2)], out))

    out.append(f"ALL CHECKS PASSED. Largest left side seen anywhere: {overall} (= {float(overall):.6f})")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
