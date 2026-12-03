import numpy as np

from data import rng

# y: labels, p: predicted probabilities, w: optional row weights. In a bootstrap resample w[i] is the
# number of times row i was drawn.


def nll(y, p, w=None):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.average(np.where(y == 1, np.log(p), np.log(1 - p)), weights=w)


def _by_score(y, p, w):
    w = np.ones(len(y)) if w is None else w
    order = np.argsort(p, kind="stable")
    y, p, w = y[order], p[order], w[order]
    first = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])  # tied scores are merged
    positive = np.add.reduceat(w * y, first)
    return p[first], positive, np.add.reduceat(w, first) - positive  # per distinct score


def auroc(y, p, w=None):
    _, positive, negative = _by_score(y, p, w)
    return np.sum(positive * (np.cumsum(negative) - negative / 2)) / (positive.sum() * negative.sum())


def reliability(y, p, w=None, bins=15):
    score, positive, negative = _by_score(y, p, w)
    size = positive + negative
    n = size.sum()
    which = np.searchsorted(np.arange(1, bins) * n // bins, np.cumsum(size))  # equal-size bins, ties stay together
    count = np.bincount(which, size, bins)
    with np.errstate(invalid="ignore"):  # a bin can be empty when many scores are tied
        # per bin: mean predicted probability, observed positive rate, share of rows
        return np.bincount(which, size * score, bins) / count, np.bincount(which, positive, bins) / count, count / n


def ece(y, p, w=None):
    predicted, observed, share = reliability(y, p, w)
    return np.nansum(np.abs(predicted - observed) * share)


def bootstrap(statistic, n, resamples=1000):
    g = rng(2)
    draws = [statistic(np.bincount(g.integers(0, n, n), minlength=n).astype(float)) for _ in range(resamples)]
    return np.percentile(draws, [2.5, 97.5], axis=0)
