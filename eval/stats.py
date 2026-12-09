"""Bootstrap intervals and paired comparisons over dictations."""

import math
import random


def ratio(num, den):
    return (num / float(den)) if den else None


def bootstrap(rows, stat, n=2000, seed=12345, level=0.95):
    """Percentile interval of stat(sample) over resamples of rows.
    stat returns a number or None (resamples where it is None are skipped)."""
    if not rows:
        return None
    rng = random.Random(seed)
    k = len(rows)
    vals = []
    for _ in range(n):
        sample = [rows[rng.randrange(k)] for _ in range(k)]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    lo = vals[int(math.floor((1 - level) / 2 * (len(vals) - 1)))]
    hi = vals[int(math.ceil((1 + level) / 2 * (len(vals) - 1)))]
    return [lo, hi]


def binom_two_sided(k, n):
    """Exact two-sided sign test p-value for k successes of n at p=0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n) if hasattr(math, "comb") else \
        sum(math.factorial(n) // (math.factorial(i) * math.factorial(n - i)) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2 * tail)


def paired(a, b, n=2000, seed=12345):
    """a, b: lists of 0/1 on the same dictations. Difference b - a in rate,
    its bootstrap interval, the discordant counts and McNemar's exact p."""
    assert len(a) == len(b)
    pairs = list(zip(a, b))
    diff = (sum(b) - sum(a)) / float(len(a)) if a else None
    ci = bootstrap(pairs, lambda s: (sum(y for _, y in s) - sum(x for x, _ in s)) / float(len(s)), n, seed)
    only_a = sum(1 for x, y in pairs if x and not y)
    only_b = sum(1 for x, y in pairs if y and not x)
    return {"diff": diff, "ci": ci, "only_first": only_a, "only_second": only_b,
            "p_mcnemar": binom_two_sided(only_a, only_a + only_b)}


def kappa(a, b):
    """Cohen's kappa for two lists of booleans."""
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / float(n)
    pa, pb = sum(a) / float(n), sum(b) / float(n)
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / float(len(xs))
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
