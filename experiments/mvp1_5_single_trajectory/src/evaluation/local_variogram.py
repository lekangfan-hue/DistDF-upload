"""Local absolute-increment moment error."""
from ..distribution.variogram_score import variogram_error


def local_variogram_error(weights, truth, reference, pairs):
    return variogram_error(weights, truth, reference, pairs)
