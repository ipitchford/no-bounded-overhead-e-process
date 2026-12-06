"""Exact finite models for checking the novelty inequality.

Everything is exact rational arithmetic (fractions.Fraction).

A model has a finite alphabet, an alternative law Q on it, finitely many rival
laws P_s on it and a prior mu on the rivals.  Observations are i.i.d.  A process
is a function of a path prefix (a tuple of letters).  All expectations are
computed by exhaustive enumeration of the path tree up to a horizon N.

Nothing here is used in a proof.  The scripts that import this module recompute
identities and inequalities that the paper proves in general.
"""
from fractions import Fraction
from itertools import product


class CheckFailed(Exception):
    """Raised when a recomputed identity or inequality fails."""


def require(condition, message):
    # Explicit check that still fails under `python -O` (no bare assert).
    if not condition:
        raise CheckFailed(message)


class FiniteModel:
    def __init__(self, alphabet, q, rivals, prior):
        self.alphabet = tuple(alphabet)
        self.q = dict(q)
        self.rivals = [dict(p) for p in rivals]
        self.prior = [Fraction(w) for w in prior]
        require(sum(self.q.values()) == 1, "Q does not sum to one")
        require(sum(self.prior) == 1, "prior does not sum to one")
        for p in self.rivals:
            require(sum(p.values()) == 1, "a rival does not sum to one")
            require(all(v > 0 for v in p.values()), "rivals must have full support")
        require(all(v > 0 for v in self.q.values()), "Q must have full support")

    # -- likelihoods ------------------------------------------------------
    def q_prob(self, path):
        out = Fraction(1)
        for a in path:
            out *= self.q[a]
        return out

    def p_prob(self, s, path):
        out = Fraction(1)
        p = self.rivals[s]
        for a in path:
            out *= p[a]
        return out

    def mixture_prob(self, path):
        return sum(w * self.p_prob(s, path) for s, w in enumerate(self.prior))

    def mixture_lr(self, path):
        """W = q/m, the likelihood ratio of Q against the prior mixture."""
        return self.q_prob(path) / self.mixture_prob(path)

    def posterior(self, path):
        m = self.mixture_prob(path)
        return [w * self.p_prob(s, path) / m for s, w in enumerate(self.prior)]

    # -- trees ------------------------------------------------------------
    def paths(self, n):
        return product(self.alphabet, repeat=n)

    def snell_value(self, process, s, horizon):
        """sup over stopping times tau <= horizon of E_{P_s}[process(path_tau)]."""
        p = self.rivals[s]

        def rec(path):
            here = process(path)
            if len(path) == horizon:
                return here
            cont = sum(p[a] * rec(path + (a,)) for a in self.alphabet)
            return here if here >= cont else cont

        return rec(())

    def is_e_process(self, process, horizon):
        values = [self.snell_value(process, s, horizon) for s in range(len(self.rivals))]
        return max(values) <= 1, values


def crossing_times(model, process, thresholds, horizon):
    """For every full path, the first times the process reaches each threshold.

    Returns a dict path -> list of times (None when not reached by the horizon).
    """
    out = {}
    for path in model.paths(horizon):
        times = [None] * len(thresholds)
        for n in range(horizon + 1):
            value = process(path[:n])
            for i, c in enumerate(thresholds):
                if times[i] is None and value >= c:
                    times[i] = n
        out[path] = times
    return out


def novelty_sum(model, process, horizon, stop_times, set_rule):
    """Left side of the novelty inequality.

    stop_times: dict full path -> list of nondecreasing times (None = never),
        each a stopping time (decided by the prefix up to that time).
    set_rule(i, prefix) -> frozenset of rival indices; the random set A_i,
        which may depend on the prefix at the i-th stopping time only.

    Returns sum_i E_Q[ E_{rho_i} / W_{rho_i} * posterior_{rho_i}(A_i minus
    earlier A's) ; rho_i <= horizon ], computed exactly.
    """
    total = Fraction(0)
    seen = set()
    for path in model.paths(horizon):
        times = stop_times[path]
        for i, t in enumerate(times):
            if t is None:
                continue
            prefix = path[:t]
            earlier = tuple(tt for tt in times[:i])
            key = (i, prefix, earlier)
            if key in seen:
                continue
            seen.add(key)
            a_i = set_rule(i, prefix)
            for i2, t2 in enumerate(times[:i]):
                if t2 is None:
                    continue
                a_i = a_i - set_rule(i2, path[:t2])
            if not a_i:
                continue
            post = model.posterior(prefix)
            weight = sum(post[s] for s in a_i)
            total += model.q_prob(prefix) * process(prefix) / model.mixture_lr(prefix) * weight
    return total


def check_stopping_times(model, stop_times, horizon):
    """Each listed time must be decided by the prefix, and times nondecreasing."""
    keys = set()
    for path, times in stop_times.items():
        last = 0
        for i, t in enumerate(times):
            if t is None:
                last = horizon + 1
                continue
            require(t >= last, "times must be nondecreasing")
            last = t
            keys.add((i, path[:t]))
    for path, times in stop_times.items():
        for i, t in enumerate(times):
            first = None
            for n in range(horizon + 1):
                if (i, path[:n]) in keys:
                    first = n
                    break
            require(first == t, "not a stopping time")
    return True
