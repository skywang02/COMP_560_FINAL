import numpy as np

from data import CARDS, OFFSETS, onehot, rng
from metrics import nll

# NaiveBayes and TAN read category codes [n, 21] and an optional boolean `missing` [n, 21];
# LogisticRegression and MLP read the one-hot matrix [n, 73]. Every predict() returns P(y = 1 | x).


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, codes, y):
        x = onehot(codes)
        n_y = np.array([np.sum(y == 0), np.sum(y == 1)])
        counts = np.stack([x[y == c].sum(axis=0) for c in (0, 1)])  # N(a, y), [2, 73]
        self.log_prior = np.log(n_y / n_y.sum())
        self.log_cpt = np.log(counts + self.alpha) - np.log(n_y[:, None] + self.alpha * np.repeat(CARDS, CARDS))
        return self

    def predict(self, codes, missing=None):
        x = onehot(codes)
        if missing is not None:
            x &= ~np.repeat(missing, CARDS, axis=1)  # dropping a feature's factor sums it out exactly
        log_joint = x @ self.log_cpt.T + self.log_prior  # log P(y) + log P(x_observed | y), [n, 2]
        return sigmoid(log_joint[:, 1] - log_joint[:, 0])


class TAN:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, codes, y):
        x = onehot(codes).astype(float)
        n_y = np.array([np.sum(y == 0), np.sum(y == 1)], dtype=float)
        n = n_y.sum()
        pair = np.stack([x[y == c].T @ x[y == c] for c in (0, 1)])  # pair[y, a, b] = N(a, b, y)
        single = np.stack([np.diag(p) for p in pair])               # single[y, a] = N(a, y)

        # Mutual information from empirical frequencies (0 log 0 = 0), summed over each feature's categories.
        with np.errstate(divide="ignore", invalid="ignore"):
            t = pair / n * np.log(pair * n_y[:, None, None] / (single[:, :, None] * single[:, None, :]))
            t = np.where(pair > 0, t, 0).sum(axis=0)
            cmi = np.add.reduceat(np.add.reduceat(t, OFFSETS[:-1], axis=0), OFFSETS[:-1], axis=1)
            cmi = np.triu(cmi, 1) + np.triu(cmi, 1).T               # I(X_i; X_j | Y), [21, 21]
            t = single / n * np.log(single * n / (single.sum(axis=0) * n_y[:, None]))
            mi = np.add.reduceat(np.where(single > 0, t, 0).sum(axis=0), OFFSETS[:-1])  # I(X_i; Y), [21]

        # Maximum-weight spanning tree under cmi (Prim's algorithm), rooted at the feature with the largest mi.
        d = len(CARDS)
        root = int(np.argmax(mi))
        self.parent, self.order = np.full(d, -1), [root]  # order: every parent comes before its children
        while len(self.order) < d:
            inside = np.array(self.order)
            outside = np.setdiff1d(np.arange(d), inside)
            w = cmi[np.ix_(inside, outside)]
            i, j = np.unravel_index(np.argmax(w), w.shape)
            self.parent[outside[j]] = inside[i]
            self.order.append(int(outside[j]))
        self.children = [np.flatnonzero(self.parent == i) for i in range(d)]

        # cpt[i][y, b, a] = P(x_i = a | x_parent = b, y); the root has one dummy parent value.
        self.log_prior = np.log(n_y / n)
        self.cpt = []
        for i, p in enumerate(self.parent):
            cols = slice(OFFSETS[i], OFFSETS[i + 1])
            counts = single[:, None, cols] if p < 0 else pair[:, OFFSETS[p]:OFFSETS[p + 1], cols]
            self.cpt.append((counts + self.alpha) / (counts.sum(axis=2, keepdims=True) + self.alpha * CARDS[i]))
        return self

    def predict(self, codes, missing=None):
        n = len(codes)
        if missing is None:
            missing = np.zeros(codes.shape, dtype=bool)
        log_joint = np.tile(self.log_prior, (n, 1))
        # Sum-product from the leaves up. Messages are normalized per row; the logs of the normalizers
        # add up to log P(x_observed | y).
        for c in (0, 1):
            message = {}
            for i in reversed(self.order):
                belief = np.where(missing[:, [i]], 1.0, np.eye(CARDS[i])[codes[:, i]])  # all ones if missing, [n, K_i]
                for child in self.children[i]:
                    belief *= message.pop(child)
                m = belief @ self.cpt[i][c].T  # [n, K_parent]
                message[i] = m / m.sum(axis=1, keepdims=True)
                log_joint[:, c] += np.log(m.sum(axis=1))
        return sigmoid(log_joint[:, 1] - log_joint[:, 0])


class LogisticRegression:
    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, x, y):
        x = np.hstack([x, np.ones((len(x), 1))])  # last column is the bias, which is not penalized
        n, d = x.shape
        penalty = np.append(np.full(d - 1, self.lam / n), 0.0)
        theta = np.zeros(d)
        for _ in range(100):
            p = sigmoid(x @ theta)
            grad = x.T @ (p - y) / n + penalty * theta
            if np.abs(grad).max() < 1e-8:
                break
            hessian = x.T @ (x * (p * (1 - p))[:, None]) / n + np.diag(penalty)
            theta -= np.linalg.solve(hessian, grad)
        else:
            raise RuntimeError("Newton's method did not converge")
        self.w, self.b = theta[:-1], theta[-1]
        return self

    def predict(self, x):
        return sigmoid(x @ self.w + self.b)


class MLP:
    def __init__(self, seed=0, hidden=64, epochs=50, batch=256, rate=0.1):
        self.seed, self.hidden, self.epochs, self.batch, self.rate = seed, hidden, epochs, batch, rate

    def fit(self, x, y, x_val, y_val):
        g = rng(1, self.seed)
        n, d = x.shape
        self.params = [g.normal(0, np.sqrt(2 / d), (d, self.hidden)), np.zeros(self.hidden),  # He initialization
                       g.normal(0, np.sqrt(2 / self.hidden), self.hidden),
                       np.log(y.mean() / (1 - y.mean()))]  # the output starts at the base rate
        best, best_loss = None, np.inf
        for epoch in range(1, self.epochs + 1):
            for rows in g.permutation(n)[:n // self.batch * self.batch].reshape(-1, self.batch):
                steps = self.gradients(x[rows], y[rows])
                self.params = [p - self.rate * s for p, s in zip(self.params, steps)]
            loss = nll(y_val, self.predict(x_val))
            if loss < best_loss:
                best, best_loss, self.epoch = self.params, loss, epoch
        self.params = best
        return self

    def gradients(self, x, y):
        w1, b1, w2, b2 = self.params
        h = np.maximum(x @ w1 + b1, 0)
        d_out = (sigmoid(h @ w2 + b2) - y) / len(y)  # d loss / d output logit, [n]
        d_hidden = np.outer(d_out, w2) * (h > 0)     # d loss / d hidden pre-activation, [n, hidden]
        return [x.T @ d_hidden, d_hidden.sum(axis=0), h.T @ d_out, d_out.sum()]

    def predict(self, x):
        w1, b1, w2, b2 = self.params
        return sigmoid(np.maximum(x @ w1 + b1, 0) @ w2 + b2)
