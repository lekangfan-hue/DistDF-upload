"""Five-fold reference plans with each training context used once as a query."""
from dataclasses import dataclass

import numpy as np

from ..data.dataset_splitter import assert_disjoint
from ..utils.reproducibility import rng_for


@dataclass(frozen=True)
class Fold:
    query: np.ndarray
    reference: np.ndarray


def make_folds(context_ids: np.ndarray, seed: int, size: int = 5) -> list[Fold]:
    indices = np.arange(len(context_ids))
    fold_query = np.array_split(rng_for(seed, 5010).permutation(indices), size)
    folds = [Fold(query, np.setdiff1d(indices, query)) for query in fold_query]
    if not np.array_equal(np.sort(np.concatenate(fold_query)), indices):
        raise AssertionError("Every training context must be a query exactly once")
    for fold in folds:
        assert_disjoint(context_ids[fold.query], context_ids[fold.reference])
    return folds
