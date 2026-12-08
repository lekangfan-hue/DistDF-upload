"""Array-only train and validation views and disjoint context identifiers."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observations:
    ids: np.ndarray
    history: np.ndarray
    future: np.ndarray

    def __post_init__(self) -> None:
        size = len(self.ids)
        if self.history.ndim != 3 or self.future.ndim != 3:
            raise ValueError("Each context requires one history and one future trajectory")
        if len(self.history) != size or len(self.future) != size:
            raise ValueError("Mismatched observation arrays")
        if len(np.unique(self.ids)) != size:
            raise ValueError("Duplicate context IDs")

    def __len__(self) -> int:
        return len(self.ids)


def combine(left: Observations, right: Observations) -> Observations:
    return Observations(
        np.concatenate([left.ids, right.ids]),
        np.concatenate([left.history, right.history]),
        np.concatenate([left.future, right.future]),
    )


def assert_disjoint(query_ids: np.ndarray, reference_ids: np.ndarray) -> None:
    if np.intersect1d(query_ids, reference_ids).size:
        raise ValueError("A query context occurs in its reference pool")
