"""Reference methods implementing solve(source, targets, config)."""
import numpy as np

from algorithms.baselines.obamify import PixelProblem
from benchmark.evaluation import validate_input


def stationary(source, targets, config):
    validate_input(source, targets)
    return np.tile(np.arange(source.shape[0] * source.shape[1]), (len(targets), 1))


def exact(source, targets, config):
    validate_input(source, targets)
    return np.stack([PixelProblem(source, target, config.proximity).exact() for target in targets])


def obamify_style(source, targets, config):
    validate_input(source, targets)
    return np.stack([
        PixelProblem(source, target, config.proximity).obamify_style(config.seed)
        for target in targets
    ])


def sequential_exact(source, targets, config):
    validate_input(source, targets)
    previous_positions = np.arange(source.shape[0] * source.shape[1])
    assignments = []
    for target in targets:
        problem = PixelProblem(source, target, config.proximity)
        row = problem.exact(previous_positions)
        assignments.append(row)
        previous_positions[row] = problem.ids
    return np.stack(assignments)
