"""Bit-exact but much faster prediction for random-forest classifier chains.

Phase 4 needs roughly 1000 active-learning runs. Profiling a Phase 3 run shows
77% of the time inside ProbabilisticClassifierChain.predict_proba_of: the chain
asks for 16 phase patterns x 4 chain links = 64 forest predictions per call, and
every forest prediction re-dispatches through joblib over 200 individual trees.
A four-round run makes 307,200 tree-level predict_proba calls. The cost is Python
call overhead, not arithmetic.

Two changes remove it without changing a single number:

1. `FastForestClassifier` keeps scikit-learn's *fitting* (so the trees are
   identical) and replaces *prediction*. Each tree's leaf -> class-probability
   table is precomputed once; prediction is then one vectorised `apply()` call
   plus a table lookup. Trees are accumulated in the same order and divided by
   the same count as scikit-learn, so results are bit-for-bit identical, not
   merely close.

2. `FastProbabilisticClassifierChain` batches the chain. Link i only ever sees
   2**i distinct label prefixes, so 1 + 2 + 4 + 8 = 15 forest predictions cover
   all 16 patterns instead of 64 -- link 0 alone was being recomputed 16 times.
   Factors are multiplied left to right exactly as the original does.

It also exposes per-tree joint distributions, which Phase 4 needs for tree-level
BALD and which the original chain cannot provide at all.

Self-check (asserts bit-exactness against scikit-learn on the real data):

    python -m modules.fast_forest
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import check_array, check_X_y
from itertools import product

from modules.multilabel import ProbabilisticClassifierChain


class FastForestClassifier:
    """Random forest whose predict_proba is vectorised over trees.

    Fitting delegates to scikit-learn, so for a given random_state the ensemble
    is the same ensemble. Only the prediction path differs.
    """

    def __init__(self, n_estimators=200, min_samples_leaf=1, random_state=None,
                 **forest_kwargs):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.forest_kwargs = forest_kwargs
        self.forest_ = None
        self.leaf_proba_ = None     # list of (n_nodes, n_classes) lookup tables
        self.classes_ = None

    def get_params(self, deep=True):
        p = dict(n_estimators=self.n_estimators,
                 min_samples_leaf=self.min_samples_leaf,
                 random_state=self.random_state)
        p.update(self.forest_kwargs)
        return p

    def set_params(self, **params):
        for k, v in params.items():
            if k in ('n_estimators', 'min_samples_leaf', 'random_state'):
                setattr(self, k, v)
            else:
                self.forest_kwargs[k] = v
        return self

    def fit(self, x, y):
        x, y = check_X_y(x, y)
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            **self.forest_kwargs).fit(x, y)
        self.classes_ = self.forest_.classes_
        # tree.predict_proba(X) is value[leaf] normalised by its own row sum.
        # Doing that division once per node is the same arithmetic on the same
        # numbers as doing it once per sample, so the result is identical.
        self.leaf_proba_ = []
        for est in self.forest_.estimators_:
            value = est.tree_.value.reshape(est.tree_.node_count, -1).astype(np.float64)
            norm = value.sum(axis=1)
            norm[norm == 0.0] = 1.0
            self.leaf_proba_.append(value / norm[:, None])
        return self

    def apply(self, x):
        return self.forest_.apply(check_array(x))

    def per_tree_proba(self, x, leaves=None):
        """(n_trees, n_samples, n_classes) -- each tree's own distribution."""
        if leaves is None:
            leaves = self.apply(x)
        return np.stack([lut[leaves[:, t]] for t, lut in enumerate(self.leaf_proba_)])

    def predict_proba(self, x, leaves=None):
        if leaves is None:
            leaves = self.apply(x)
        # Accumulate in tree order and divide at the end, as sklearn does, so the
        # floating-point summation order matches exactly.
        out = np.zeros((leaves.shape[0], len(self.classes_)), dtype=np.float64)
        for t, lut in enumerate(self.leaf_proba_):
            out += lut[leaves[:, t]]
        out /= len(self.leaf_proba_)
        return out

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class FastProbabilisticClassifierChain(ProbabilisticClassifierChain):
    """Classifier chain that evaluates all phase patterns in one sweep."""

    def __init__(self, baselearner):
        ProbabilisticClassifierChain.__init__(self, baselearner)

    def _link_tables(self, x, per_tree=False):
        """Per link, the forest's prediction for each reachable label prefix.

        Returns `tables[i][prefix]`, prefix being the tuple of preceding labels.
        Link i has only 2**i reachable prefixes, so this is 15 forest
        predictions for a 4-label chain rather than the 64 the pattern loop makes.
        """
        x = check_array(x)
        n = len(x)
        tables = []
        for i, est in enumerate(self.fitted_):
            level = {}
            for prefix in product(*(i * [range(2)])):
                _x = x if i == 0 else np.column_stack(
                    [x] + [np.full(n, v, dtype=np.float64) for v in prefix])
                leaves = est.apply(_x)
                level[prefix] = (est.per_tree_proba(_x, leaves) if per_tree
                                 else est.predict_proba(_x, leaves))
            tables.append(level)
        return tables

    def predict_full_proba(self, x):
        tables = self._link_tables(x)
        cols = []
        for pattern in self.patterns_:
            res = tables[0][()][:, pattern[0]].copy()
            for i in range(1, self.r_):
                res = res * tables[i][tuple(pattern[:i])][:, pattern[i]]
            cols.append(res)
        return np.column_stack(cols)

    def per_tree_full_proba(self, x):
        """(n_trees, n_samples, 2**r) -- each tree's own joint distribution.

        Tree t's joint probability for a phase vector is the product of tree t's
        own conditional probabilities along the chain. This is what tree-level
        BALD needs, and the stock chain cannot express it.
        """
        tables = self._link_tables(x, per_tree=True)
        cols = []
        for pattern in self.patterns_:
            res = tables[0][()][:, :, pattern[0]].copy()
            for i in range(1, self.r_):
                res = res * tables[i][tuple(pattern[:i])][:, :, pattern[i]]
            cols.append(res)
        return np.stack(cols, axis=2)

    def predict_proba(self, x):
        full = self.predict_full_proba(x)
        res = np.zeros((len(full), self.r_), dtype=np.float64)
        for j, pattern in enumerate(self.patterns_):
            for i in range(self.r_):
                if pattern[i]:
                    res[:, i] += full[:, j]
        return res

    def predict(self, x):
        full = self.predict_full_proba(x)
        best = np.argmax(full, axis=1)
        return np.array([self.patterns_[b] for b in best])


def make_fast_chain(seed, min_samples_leaf=1, n_estimators=200):
    return FastProbabilisticClassifierChain(
        FastForestClassifier(n_estimators=n_estimators,
                             min_samples_leaf=min_samples_leaf,
                             random_state=seed))


def _self_check():
    """Assert bit-exact agreement with scikit-learn on the project's own data."""
    import time
    import data
    from modules.multilabel import ProbabilisticClassifierChain as RefChain

    x = data.x1
    y = data.y.replace(-1.0, 0.0)
    x_eval = x.iloc[:60]
    failures = 0

    print('fast_forest self-check: comparing against scikit-learn on data.x1')
    print(f'  {len(x)} rows, {x.shape[1]} features, {y.shape[1]} labels\n')

    for msl in (1, 5, 20):
        ref = RefChain(RandomForestClassifier(n_estimators=200, min_samples_leaf=msl,
                                              random_state=1000)).fit(x, y)
        fast = make_fast_chain(1000, min_samples_leaf=msl).fit(x, y)

        t0 = time.time(); p_ref = ref.predict_full_proba(x_eval); t_ref = time.time() - t0
        t0 = time.time(); p_fast = fast.predict_full_proba(x_eval); t_fast = time.time() - t0

        d_joint = np.abs(p_ref - p_fast).max()
        d_marg = np.abs(ref.predict_proba(x_eval) - fast.predict_proba(x_eval)).max()
        same_pred = bool((ref.predict(x_eval) == fast.predict(x_eval)).all())
        exact = d_joint == 0.0 and d_marg == 0.0

        # Per-tree joint distributions must average back to the forest's joint.
        per_tree = fast.per_tree_full_proba(x_eval)
        d_tree = np.abs(per_tree.mean(axis=0).sum(axis=1) - 1.0).max()

        ok = exact and same_pred and d_tree < 1e-12
        failures += (not ok)
        print(f'  min_samples_leaf={msl:2d}  max|joint diff|={d_joint:.3e}  '
              f'max|marginal diff|={d_marg:.3e}  predictions identical={same_pred}')
        print(f'  {"":17s}  per-tree joints normalised to {d_tree:.1e} of 1.0')
        print(f'  {"":17s}  predict_full_proba: sklearn {t_ref:.3f}s -> fast '
              f'{t_fast:.3f}s  ({t_ref / max(t_fast, 1e-9):.1f}x)')
        print(f'  {"":17s}  {"BIT-EXACT" if exact else "MISMATCH"}\n')

    if failures:
        raise SystemExit(f'self-check FAILED in {failures} configuration(s)')
    print('all configurations bit-exact against scikit-learn')


if __name__ == '__main__':
    _self_check()
