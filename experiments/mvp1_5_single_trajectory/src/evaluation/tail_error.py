"""Marginal tail-quantile error over the requested levels."""
def local_tail_error(empirical, oracle):
    return (empirical - oracle).abs().mean(dim=(1, 2))
