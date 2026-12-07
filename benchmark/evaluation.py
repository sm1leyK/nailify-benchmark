"""Evaluate assignments of a fixed source pixel set to one or more frames."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate, uniform_filter

from benchmark.motion import motion_metrics

from algorithms.baselines.obamify import PixelProblem, reconstruct, validate_assignment


@dataclass(frozen=True)
class Config:
    proximity: int = 13
    seed: int = 12345


def validate_input(source, targets):
    if (source.ndim != 3 or source.shape[-1] != 3 or min(source.shape[:2]) == 0
            or targets.ndim != 4 or targets.shape[0] == 0
            or targets.shape[1:] != source.shape or source.dtype != np.uint8
            or targets.dtype != np.uint8):
        raise ValueError("expected nonempty uint8 RGB arrays of shape (H,W,3) and (T,H,W,3)")


def ssim_rgb(output, target):
    """Channel-wise SSIM using valid windows and population moments."""
    a, b = output.astype(np.float64), target.astype(np.float64)
    window = min(7, *a.shape[:2])
    if window % 2 == 0:
        window -= 1
    half = window // 2
    interior = slice(half, -half if half else None)

    def mean(values):
        return uniform_filter(values, size=(window, window, 1))[interior, interior]

    ma, mb = mean(a), mean(b)
    va, vb = mean(a * a) - ma * ma, mean(b * b) - mb * mb
    cov = mean(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2))
                         / ((ma * ma + mb * mb + c1) * (va + vb + c2))))


def gmsd(output, target):
    """Xue et al. (2014), equations 1–6 and section III-B."""
    kernel = np.tile([-1., 0., 1.], (3, 1)) / 3

    def gradient(image):
        luminance = image @ (np.array([0.299, 0.587, 0.114]) / 255)
        h, w = luminance.shape
        padded = np.pad(luminance, ((0, h % 2), (0, w % 2)), mode="edge")
        downsampled = padded.reshape((h + 1) // 2, 2, (w + 1) // 2, 2).mean(axis=(1, 3))
        return np.hypot(correlate(downsampled, kernel, mode="constant"),
                        correlate(downsampled, kernel.T, mode="constant"))

    a, b = gradient(output), gradient(target)
    c = 0.0026
    return float(np.std((2 * a * b + c) / (a * a + b * b + c)))


class InvalidAssignment(ValueError):
    pass


def validated_assignments(assignments, frames, count):
    array = np.asarray(assignments)
    if array.shape != (frames, count):
        raise InvalidAssignment(f"assignments must have shape ({frames}, {count})")
    for row in array:
        try:
            validate_assignment(row, count)
        except ValueError as error:
            raise InvalidAssignment(str(error)) from error
    return array.astype(np.intp, copy=False)


def evaluate(source, targets, assignments, config, reference=None):
    validate_input(source, targets)
    frame_count, height, width = targets.shape[:3]
    count = height * width
    assignments = validated_assignments(assignments, frame_count, count)
    if reference is not None:
        reference = validated_assignments(reference, frame_count, count)
    previous_positions = np.arange(count)
    objective = 0
    mse_total = 0.0
    ssim_total = 0.0
    gmsd_total = 0.0
    initial_move = None
    for index, (target, assignment) in enumerate(zip(targets, assignments)):
        problem = PixelProblem(source, target, config.proximity)
        objective += int(problem.costs(problem.ids, assignment, previous_positions).sum())
        if index == 0:
            initial_move = float(np.sqrt(problem.distance_squared(problem.ids, assignment)).mean())
        output = reconstruct(source, assignment)
        mse_total += float(np.mean((output.astype(np.int64) - target) ** 2))
        ssim_total += ssim_rgb(output, target)
        gmsd_total += gmsd(output, target)
        previous_positions[assignment] = problem.ids
    return {
        "objective": objective / (frame_count * count),
        "rgb_mse": mse_total / frame_count,
        "ssim": ssim_total / frame_count,
        "gmsd": gmsd_total / frame_count,
        "initial_mean_move_pixels": initial_move,
        "initial_mean_move_normalized": float(initial_move / np.hypot(height, width)),
        **motion_metrics(assignments, height, width, reference),
        "pixel_conservation": True,
    }
