"""The experiment: trains the four models and writes the three tables in results/.

    python src/run.py        (about five minutes on a laptop)

1. Complete inputs: AUROC, NLL and ECE on the test set          -> complete_inputs.csv, reliability.csv
2. Missing inputs:  the same with k of the 21 features hidden   -> missing_features.csv
"""
import numpy as np
import pandas as pd

from data import CARDS, ROOT, load, onehot, rng, split
from metrics import auroc, bootstrap, ece, nll, reliability
from models import MLP, TAN, LogisticRegression, NaiveBayes

METRICS = {"auroc": auroc, "nll": nll, "ece": ece}
SEEDS = range(5)  # the MLP is trained once per seed; its metrics are averaged over the seeds
COPIES = 5        # copies of every training row seen by the mask-trained MLP, each with a random number hidden


def tune(model, grid, train, val, y_val):
    fits = [model(value).fit(*train) for value in grid]
    return min(fits, key=lambda fit: nll(y_val, fit.predict(val)))


# preds: method -> test predictions, one vector per seed. scores(w) is [methods, metrics], each metric
# on the test rows weighted by w and averaged over the method's seeds.
def scorer(y, preds, metrics):
    runs = []
    for seeds in preds.values():
        orders = [np.argsort(p) for p in seeds]  # sorted once here, the sort inside each metric is one linear pass
        runs.append([(o, y[o], p[o]) for o, p in zip(orders, seeds)])

    def scores(w=None):
        return np.array([[np.mean([metric(ys, ps, w if w is None else w[o]) for o, ys, ps in seeds])
                          for metric in metrics] for seeds in runs])
    return scores


def random_ranks(g, n):
    return g.permuted(np.tile(np.arange(len(CARDS), dtype=np.int8), (n, 1)), axis=1)


def masked(x, hide):
    return np.hstack([x & ~np.repeat(hide, CARDS, axis=1), hide])  # [n, 73 + 21 'is hidden' flags]


def main():
    codes, y = load()
    train, val, test = split(y)
    x = onehot(codes)
    y_val, y_test = y[val], y[test]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # Each model has one knob tuned on the validation set.
    nb = tune(NaiveBayes, [0.1, 1, 10], (codes[train], y[train]), codes[val], y_val)
    tan = tune(TAN, [0.1, 1, 10], (codes[train], y[train]), codes[val], y_val)
    lr = tune(LogisticRegression, [0.01, 0.1, 1, 10, 100], (x[train], y[train]), x[val], y_val)
    mlps = [MLP(seed).fit(x[train], y[train], x[val], y_val) for seed in SEEDS]  # knob: the epoch kept
    print("fitted the four models")

    # Experiment 1: complete inputs
    preds = {
        "Prior": [np.full(len(test), y[train].mean())],
        "Naive Bayes": [nb.predict(codes[test])],
        "TAN": [tan.predict(codes[test])],
        "Logistic regression": [lr.predict(x[test])],
        "MLP": [mlp.predict(x[test]) for mlp in mlps],
    }
    point = scorer(y_test, preds, METRICS.values())()
    low, high = bootstrap(scorer(y_test, preds, [auroc, nll]), len(test))
    table = pd.DataFrame({"model": list(preds), "selected": [
        "", f"alpha = {nb.alpha:g}", f"alpha = {tan.alpha:g}", f"lambda = {lr.lam:g}",
        "epoch = " + "/".join(str(mlp.epoch) for mlp in mlps)]})
    for j, (name, metric) in enumerate(METRICS.items()):
        table[name] = point[:, j]
        if name != "ece":  # resampling inflates an ECE that is close to zero, so ECE gets no interval
            table[name + "_lo"], table[name + "_hi"] = low[:, j], high[:, j]
        table[name + "_seed_sd"] = [np.std([metric(y_test, p) for p in seeds], ddof=1) if len(seeds) > 1 else np.nan
                                    for seeds in preds.values()]
    table.to_csv(out / "complete_inputs.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format="%.4f"))

    curves = []
    for model in ("Naive Bayes", "TAN", "Logistic regression", "MLP"):
        predicted, observed, _ = reliability(y_test, preds[model][0])
        curves.append(pd.DataFrame({"model": model, "bin": range(1, 16), "predicted": predicted, "observed": observed}))
    pd.concat(curves).to_csv(out / "reliability.csv", index=False, float_format="%.6f")

    # Experiment 2: k features missing completely at random at test time
    g = rng(3)
    copies = np.tile(train, COPIES)
    hide_train = random_ranks(g, len(copies)) < g.integers(0, 21, (len(copies), 1))  # ranks < k hides k features
    hide_val = random_ranks(g, len(val)) < g.integers(0, 21, (len(val), 1))
    mask_mlps = [MLP(seed).fit(masked(x[copies], hide_train), y[copies], masked(x[val], hide_val), y_val)
                 for seed in SEEDS]
    print("fitted the mask-trained MLP, epoch kept = " + "/".join(str(mlp.epoch) for mlp in mask_mlps))

    frequencies = x[train].mean(axis=0)     # mean imputation replaces a hidden one-hot block by these
    ranks = random_ranks(rng(4), len(test))  # one ranking per test row, so the hidden sets are nested in k
    rows = []
    for k in range(0, 21, 2):
        hide = ranks < k
        imputed = np.where(np.repeat(hide, CARDS, axis=1), frequencies, x[test])
        preds = {
            "NB-marg": [nb.predict(codes[test], hide)],
            "TAN-marg": [tan.predict(codes[test], hide)],
            "LR-mean": [lr.predict(imputed)],
            "MLP-mean": [mlp.predict(imputed) for mlp in mlps],
            "MLP-mask": [mlp.predict(masked(x[test], hide)) for mlp in mask_mlps],
        }
        point = scorer(y_test, preds, METRICS.values())()
        aurocs = scorer(y_test, preds, [auroc])

        def gap(w=None):  # AUROC of every method minus the AUROC of TAN-marg, on the same rows
            a = aurocs(w)[:, 0]
            return a - a[list(preds).index("TAN-marg")]

        low, high = bootstrap(gap, len(test))
        rows += [(method, k, *point[i], gap()[i], low[i], high[i]) for i, method in enumerate(preds)]
        print(f"k = {k:2d}: AUROC " + ", ".join(f"{m} {point[i, 0]:.3f}" for i, m in enumerate(preds)))
    columns = ["method", "k", *METRICS, "auroc_minus_tan", "gap_lo", "gap_hi"]
    pd.DataFrame(rows, columns=columns).to_csv(out / "missing_features.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
