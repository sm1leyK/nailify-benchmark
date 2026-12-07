"""Isolated solver subprocess. Receives input arrays without reference answers."""
from importlib import import_module
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from benchmark import references
from benchmark.evaluation import Config, InvalidAssignment, validated_assignments


METHODS = {
    "stationary": references.stationary,
    "exact": references.exact,
    "sequential-exact": references.sequential_exact,
    "obamify-style": references.obamify_style,
}


def load_solver(name):
    if name in METHODS:
        return METHODS[name]
    module, separator, function = name.partition(":")
    if not separator or not module or not function:
        raise ValueError("use a reference method or a Python module:callable")
    solver = getattr(import_module(module), function)
    if not callable(solver):
        raise ValueError(f"{name} is not callable")
    return solver


def write_json(directory, name, data):
    path = directory / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def main(directory, algorithm, proximity, seed):
    record = {"status": "ok", "failure_reason": None, "solve_seconds": None}
    try:
        source = np.load(directory / "source.npy", allow_pickle=False)
        targets = np.load(directory / "targets.npy", allow_pickle=False)
        frames, height, width = targets.shape[:3]
        solver = load_solver(algorithm)
        write_json(directory, "started.json", perf_counter())
        start = perf_counter()
        try:
            result = solver(source, targets, Config(int(proximity), int(seed)))
        finally:
            record["solve_seconds"] = perf_counter() - start
            write_json(directory, "finished.json", record["solve_seconds"])
        try:
            assignment = validated_assignments(result, frames, height * width)
        except (TypeError, ValueError) as error:
            raise InvalidAssignment(str(error)) from error
        np.save(directory / "assignments.npy", assignment, allow_pickle=False)
    except InvalidAssignment as error:
        record.update(status="invalid_assignment", failure_reason=str(error))
    except Exception as error:
        record.update(status="algorithm_error", failure_reason=f"{type(error).__name__}: {error}")
    scale = 1 if sys.platform == "darwin" else 1024
    record["worker_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    record["reaped_child_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    write_json(directory, "report.json", record)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
