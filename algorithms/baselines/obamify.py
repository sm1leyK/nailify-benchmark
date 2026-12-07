"""Static Obamify-style pixel assignment. See OBAMIFY_LICENSE.txt."""
import argparse
import json
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment


def validate_assignment(assignments, count):
    assignments = np.asarray(assignments)
    if (assignments.shape != (count,) or assignments.dtype.kind not in "iu"
            or not np.array_equal(np.sort(assignments), np.arange(count))):
        raise ValueError("assignments must be a permutation of source pixel IDs")
    return assignments


def reconstruct(source, assignments):
    pixels = source.reshape(-1, 3)
    return pixels[validate_assignment(assignments, len(pixels))].reshape(source.shape)


class PixelProblem:
    """RGB arrays on the same rectangular grid, indexed in row-major order."""

    def __init__(self, source, target, proximity):
        if (source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3
                or min(source.shape[:2]) == 0
                or source.dtype != np.uint8 or target.dtype != np.uint8):
            raise ValueError("source and target must be same-size uint8 RGB arrays")
        if not isinstance(proximity, int) or proximity < 0:
            raise ValueError("proximity must be a nonnegative integer")
        self.height, self.width = source.shape[:2]
        self.count = self.height * self.width
        self.proximity_squared = proximity ** 2
        self.edge_bound = 255 * 3 * 255 ** 2 + self.proximity_squared * ((self.height - 1) ** 2 + (self.width - 1) ** 2) ** 2
        if max(self.proximity_squared, self.edge_bound * self.count) > np.iinfo(np.int64).max:
            raise ValueError("objective could overflow int64")
        self.source = source.reshape(-1, 3).astype(np.int64)
        self.target = target.reshape(-1, 3).astype(np.int64)
        self.ids = np.arange(self.count, dtype=np.int64)
        self.y, self.x = np.divmod(self.ids, self.width)

    def distance_squared(self, j, i):
        return (self.x[j] - self.x[i]) ** 2 + (self.y[j] - self.y[i]) ** 2

    def costs(self, j, i, previous_positions=None):
        diff = self.target[j] - self.source[i]
        origin = i if previous_positions is None else previous_positions[i]
        return 255 * (diff ** 2).sum(axis=-1) + self.proximity_squared * self.distance_squared(j, origin) ** 2

    def objective(self, assignments):
        assignment = validate_assignment(assignments, self.count)
        return int(self.costs(self.ids, assignment).sum())

    def swap_delta(self, assignments, a, b):
        i, k = assignments[a], assignments[b]
        return self.costs(a, k) + self.costs(b, i) - self.costs(a, i) - self.costs(b, k)

    def exact(self, previous_positions=None):
        # SciPy's solver uses doubles. Bound the full integer objective as well.
        if self.edge_bound * self.count > 2 ** 53:
            raise ValueError("objective exceeds the exact integer range used for SciPy")
        matrix = np.empty((self.count, self.count), dtype=np.float64)
        for j in range(self.count):
            matrix[j] = self.costs(j, self.ids, previous_positions)
        rows, columns = linear_sum_assignment(matrix)
        assignment = np.empty(self.count, dtype=np.intp)
        assignment[rows] = columns
        return assignment

    def obamify_style(self, seed=12345):
        rng = np.random.default_rng(seed)
        assignment = self.ids.tolist()
        cached = self.costs(self.ids, self.ids).tolist()
        sx, sy = self.x.tolist(), self.y.tolist()
        source, target = self.source.tolist(), self.target.tolist()
        weight = self.proximity_squared

        def edge(j, i):
            r, g, b = source[i]
            tr, tg, tb = target[j]
            d2 = (sx[j] - sx[i]) ** 2 + (sy[j] - sy[i]) ** 2
            return 255 * ((r - tr) ** 2 + (g - tg) ** 2 + (b - tb) ** 2) + weight * d2 ** 2

        radius = max(self.height, self.width)
        trials = 128 * self.count
        while True:
            a = rng.integers(0, self.count, size=trials)
            dx, dy = rng.integers(-radius, radius + 1, size=(2, trials))
            x = np.clip(self.x[a] + dx, 0, self.width - 1)
            y = np.clip(self.y[a] + dy, 0, self.height - 1)
            b = y * self.width + x
            accepted = 0
            for left, right in zip(a.tolist(), b.tolist()):
                if left == right:
                    continue
                i, k = assignment[left], assignment[right]
                new_left, new_right = edge(left, k), edge(right, i)
                if new_left + new_right < cached[left] + cached[right]:
                    assignment[left], assignment[right] = k, i
                    cached[left], cached[right] = new_left, new_right
                    accepted += 1
            if radius < 4 and accepted < 10:
                return np.asarray(assignment, dtype=np.intp)
            radius = int(max(np.float32(radius) * np.float32(0.99), 2))


def load_rgb(path, side):
    with Image.open(path) as image:
        return np.asarray(ImageOps.fit(image.convert("RGB"), (side, side), Image.Resampling.LANCZOS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("output")
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--algorithm", choices=("exact", "obamify-style"), required=True)
    parser.add_argument("--proximity-importance", type=int, default=13)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.resolution < 1:
        parser.error("--resolution must be positive")
    source = load_rgb(args.source, args.resolution)
    target = load_rgb(args.target, args.resolution)
    problem = PixelProblem(source, target, args.proximity_importance)
    start = perf_counter()
    assignment = problem.exact() if args.algorithm == "exact" else problem.obamify_style(args.seed)
    seconds = perf_counter() - start
    output = reconstruct(source, assignment)
    Image.fromarray(output).save(args.output)
    error = output.astype(np.int64) - target
    distance = np.sqrt(problem.distance_squared(problem.ids, assignment))
    print(json.dumps({
        "objective": problem.objective(assignment),
        "rgb_mse": float(np.mean(error ** 2)),
        "mean_move_pixels": float(distance.mean()),
        "solve_seconds": seconds,
    }))


if __name__ == "__main__":
    main()
