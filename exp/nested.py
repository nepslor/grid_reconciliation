"""Nested random subsets, so that levels of an ablation axis differ by the level, not by a reshuffle."""
import numpy as np


def nested_choice(n, base, size, seed):
    """`size` of n items, nested across sizes and equal to `base` when size == len(base).

    The order is `base` in a random order, then the other items in a random order; the first `size` are taken.
    The order depends only on n, base and seed, so a smaller size is always a subset of a larger one.
    """
    aux = np.random.default_rng(seed)
    base = np.sort(np.asarray(base))
    order = np.r_[aux.permutation(base), aux.permutation(np.setdiff1d(np.arange(n), base))]
    return np.sort(order[:size])
