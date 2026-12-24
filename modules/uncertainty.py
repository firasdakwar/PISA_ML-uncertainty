"""Bootstrap ensemble of classifier chains with an uncertainty decomposition.

Each of the M members is a full probabilistic classifier chain of random forests
(the design of Lu et al. 2023) trained on its own bootstrap resample of the data.
With p_m(y|x) the joint phase distribution of member m,

    total     = H(mean_m p_m)      entropy of the averaged prediction
    aleatoric = mean_m H(p_m)      ambiguity the members themselves report
    epistemic = total - aleatoric  mutual information: disagreement of members

All entropies are in bits. min_samples_leaf must exceed the paper's value of 1,
otherwise leaves are pure and member probabilities reflect only tree voting.
"""

from itertools import product

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def entropy_bits(p, axis=-1):
    p = np.asarray(p, dtype=np.float64)
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=axis)


def decompose(member_probs):
    """(M, n, K) member distributions -> total, aleatoric, epistemic, each (n,)."""
    total = entropy_bits(member_probs.mean(axis=0))
    aleatoric = entropy_bits(member_probs).mean(axis=0)
    return total, aleatoric, total - aleatoric


class _Link:
    """Forest for P(y_i = 1 | x, y_1..y_{i-1}), stored as per-leaf lookup tables."""

    def __init__(self, x, y, n_trees, leaf, seed):
        # A resample may contain a single class (the 'other' label is rare).
        self.constant = float(y[0]) if (y == y[0]).all() else None
        if self.constant is not None:
            return
        rf = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=leaf,
                                    random_state=seed).fit(x, y)
        self.trees = []
        for est in rf.estimators_:
            v = est.tree_.value[:, 0, :]
            self.trees.append((est.tree_, v[:, 1] / v.sum(axis=1)))

    def p1(self, x32):
        if self.constant is not None:
            return np.full(len(x32), self.constant)
        return sum(lut[tree.apply(x32)] for tree, lut in self.trees) / len(self.trees)


class ChainEnsemble:
    def __init__(self, n_members=50, n_trees=25, min_samples_leaf=5, seed=1000,
                 bootstrap=True):
        self.n_members = n_members
        self.n_trees = n_trees
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.bootstrap = bootstrap

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y).astype(int)
        n, self.r_ = y.shape
        self.patterns_ = np.array(list(product([0, 1], repeat=self.r_)))
        self.members_ = []
        for m in range(self.n_members):
            rs = np.random.RandomState([self.seed, m])
            idx = rs.randint(0, n, n) if self.bootstrap else np.arange(n)
            xb, yb = x[idx], y[idx]
            self.members_.append([
                _Link(np.column_stack([xb, yb[:, :i]]), yb[:, i], self.n_trees,
                      self.min_samples_leaf, rs.randint(2 ** 31 - 1))
                for i in range(self.r_)])
        return self

    def member_probs(self, x):
        """(M, n, 2**r) joint phase distribution of every member."""
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        # Link i sees only 2**i label prefixes; stack them into one design matrix.
        designs = []
        for i in range(self.r_):
            pre = np.array(list(product([0, 1], repeat=i))).reshape(2 ** i, i)
            designs.append(np.column_stack([np.tile(x, (2 ** i, 1)),
                                            np.repeat(pre, n, axis=0)]).astype(np.float32))
        out = np.empty((len(self.members_), n, 2 ** self.r_))
        for m, links in enumerate(self.members_):
            joint = np.ones((1, n))
            for link, d in zip(links, designs):
                p1 = link.p1(d).reshape(-1, n)
                joint = np.stack([joint * (1 - p1), joint * p1], axis=1).reshape(-1, n)
            out[m] = joint.T
        return out

    def predict_full_proba(self, x):
        return self.member_probs(x).mean(axis=0)


def phase_index(y):
    """Row index of each label vector in the 2**r pattern list."""
    y = np.asarray(y).astype(int)
    return y @ (2 ** np.arange(y.shape[1])[::-1])


def losses(p, y, eps=1e-15):
    """Per-point full-phase error, hamming loss and log loss (bits), as in the paper."""
    y = np.asarray(y).astype(int)
    r = y.shape[1]
    patterns = np.array(list(product([0, 1], repeat=r)))
    k = p.argmax(axis=1)
    truth = phase_index(y)
    lik = np.clip(p[np.arange(len(p)), truth], eps, 1 - eps)
    return ((k != truth).astype(float), np.abs(patterns[k] - y).mean(axis=1), -np.log2(lik))
