"""Example solver adapter. This example returns a stationary permutation."""
import numpy as np


def solve(source, targets, config):
    count = source.shape[0] * source.shape[1]
    return np.tile(np.arange(count, dtype=np.intp), (len(targets), 1))
