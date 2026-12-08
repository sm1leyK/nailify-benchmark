"""Run one case or one suite with the Nailify v1.0-dev evaluator."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
from PIL import Image

from algorithms.baselines.obamify import reconstruct
from benchmark.dataset import (BUDGET_SECONDS, REAL, load_manifest, real_case,
                               save_case, select_suite, synthetic_case)
from benchmark.evaluation import Config, InvalidAssignment, evaluate
from benchmark.inputs import SPLIT_SEEDS, generated_case, local_case
from benchmark.runner import MIB, environment, run_solver


def write_outputs(directory, rows, summary):
    (directory / "metrics.json").write_text(json.dumps(rows[0] if len(rows) == 1 else rows,
                                                        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict)
                             else value for key, value in row.items()})
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


METRICS = (
    "objective", "rgb_mse", "ssim", "gmsd", "initial_mean_move_pixels",
    "initial_mean_move_normalized", "interframe_mean_move_pixels",
    "interframe_mean_move_normalized", "second_order_mean_pixels", "second_order_mean_normalized",
    "local_motion_difference_pixels", "local_motion_difference_normalized", "epe_pixels",
    "epe_normalized", "solve_seconds", "peak_rss_bytes", "data_load_seconds", "metric_seconds",
)


def aggregate(rows):
    statuses = Counter(row["status"] for row in rows)
    ok = [row for row in rows if row["status"] == "ok"]
    case_statuses = defaultdict(list)
    for row in rows:
        case_statuses[row["case_id"]].append(row["status"])
    completed_cases = sum(all(status == "ok" for status in statuses) for statuses in case_statuses.values())
    stats = {}
    for name in METRICS:
        samples = [row[name] for row in ok if row.get(name) is not None]
        if samples:
            stats[name] = {"n": len(samples), "mean": statistics.mean(samples),
                           "sample_stddev": statistics.stdev(samples) if len(samples) > 1 else None}
    return {"runs": len(rows), "completed_runs": len(ok), "completion_rate": len(ok) / len(rows),
            "instances": len(case_statuses), "completed_instances": completed_cases,
            "instance_completion_rate": completed_cases / len(case_statuses),
            "status_counts": dict(statuses),
            "failure_reasons": dict(Counter(row["failure_reason"] for row in rows
                                            if row.get("failure_reason"))),
            "metrics_on_success": stats}


def grouped_summary(rows):
    groups = defaultdict(list)
    cases = defaultdict(list)
    for row in rows:
        key = (row["type"], row["resolution"], row["frames"])
        groups[key].append(row)
        cases[row["case_id"]].append(row)
    return {
        "overall": aggregate(rows),
        "groups": [{"type": kind, "resolution": side, "frames": frames, **aggregate(values)}
                   for (kind, side, frames), values in groups.items()],
        "per_case": [{"case_id": case_id, **aggregate(values)} for case_id, values in cases.items()],
    }


def select_cases(args):
    manifest = load_manifest()
    if args.suite:
        return select_suite(manifest, args.suite.lower())
    if args.case:
        for row in manifest:
            if row["id"] == args.case:
                return [row]
        raise ValueError(f"unknown case: {args.case}")
    return [{"id": "local" if args.source else f"generated-{args.split}",
             "type": "local" if args.source else "generated",
             "split": "adhoc", "resolution": args.resolution, "frames": args.frames,
             "source": None if args.source else "generated-v0.1", "parameters": {}}]


def load_case(row, args):
    kind = row["type"]
    side, frames = row["resolution"], row["frames"]
    if kind in REAL:
        return real_case(row, args.assets_manifest)
    if kind == "local":
        source, targets, instance = local_case(args.source, args.target, side, frames)
        return source, targets, None, instance
    if kind == "generated":
        source, targets = generated_case(side, frames, args.split)
        return source, targets, None, {"kind": kind, "split": args.split,
                                       "instance_seed": SPLIT_SEEDS[args.split]}
    return (*synthetic_case(row), {"kind": kind, "case": row})


def save_render(directory, source, assignments):
    images = [Image.fromarray(reconstruct(source, row)) for row in assignments]
    if len(images) == 1:
        images[0].save(directory / "result.png")
    else:
        # Clear to transparent between opaque frames so Pillow retains repeated frames.
        frames = [image.convert("RGBA") for image in images]
        frames[0].save(directory / "result.png", save_all=True,
                       append_images=frames[1:], duration=100, loop=0, disposal=1)


def run_case(row, args, system, single_output):
    start = perf_counter()
    load_status = None
    try:
        source, targets, reference, details = load_case(row, args)
    except (OSError, ValueError, KeyError) as error:
        status = "missing_assets" if row["type"] in REAL and isinstance(error, FileNotFoundError) else "data_error"
        load_status = {"status": status, "failure_reason": str(error)}
        details = {"case": row}
    load_seconds = perf_counter() - start
    if not load_status and args.save_case_data:
        case_dir = args.output_dir / "case-data"
        case_dir.mkdir(exist_ok=True)
        save_case(case_dir / f"{row['id']}.npz", source, targets, reference)

    timeout = args.timeout_seconds if args.timeout_seconds is not None else BUDGET_SECONDS[row["resolution"]] * row["frames"]
    memory = args.memory_mib if args.memory_mib is not None else (1024 if row["split"] == "stress" else 512)
    rows = []
    for repeat in range(args.repeats):
        config = Config(args.proximity, args.seed + repeat)
        record = {
            "case_id": row["id"], "type": row["type"], "split": row["split"],
            "resolution": row["resolution"], "frames": row["frames"], "algorithm": args.algorithm,
            "proximity": config.proximity, "solver_seed": config.seed, "repeat": repeat + 1,
            "timeout_seconds": timeout, "memory_limit_bytes": memory * MIB, "environment": system,
            "instance": details, "data_load_seconds": load_seconds,
            **{key: None for key in METRICS if key != "data_load_seconds"},
            "pixel_conservation": None,
        }
        if load_status:
            record.update(load_status)
        else:
            try:
                execution, assignment = run_solver(source, targets, args.algorithm, config,
                                                   timeout, memory * MIB, args.threads)
                record.update(execution)
                if assignment is not None:
                    metric_start = perf_counter()
                    try:
                        record.update(evaluate(source, targets, assignment, config, reference))
                    finally:
                        record["metric_seconds"] = perf_counter() - metric_start
                    directory = args.output_dir if single_output else args.output_dir / row["id"] / f"run-{repeat + 1}"
                    directory.mkdir(parents=True, exist_ok=True)
                    np.save(directory / "assignments.npy", assignment, allow_pickle=False)
                    if args.render:
                        save_render(directory, source, assignment)
            except InvalidAssignment as error:
                record.update(status="invalid_assignment", failure_reason=str(error))
            except (ValueError, OSError) as error:
                record.update(status="evaluation_error", failure_reason=f"{type(error).__name__}: {error}")
        if record["status"] == "invalid_assignment":
            record["pixel_conservation"] = False
        rows.append(record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", default="stationary")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--case")
    selector.add_argument("--suite", type=str.lower, choices=("quick", "development"))
    parser.add_argument("--resolution", type=int, choices=(16, 32, 64, 128), default=16)
    parser.add_argument("--frames", type=int, choices=(1, 8, 16, 32), default=1)
    parser.add_argument("--proximity", type=int, default=13)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--repeats", type=int, choices=(1, 3), default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--split", choices=tuple(SPLIT_SEEDS), default="debug")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--assets-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save-case-data", action="store_true")
    args = parser.parse_args()
    if (args.source is None) != (args.target is None) or (args.source and (args.case or args.suite)):
        parser.error("use --source and --target together, without --case or --suite")
    if min(args.proximity, args.seed) < 0 or args.threads < 1:
        parser.error("require nonnegative proximity and seed and positive threads")
    if args.timeout_seconds is not None and not 0 < args.timeout_seconds < float("inf"):
        parser.error("require finite positive timeout")
    if args.memory_mib is not None and args.memory_mib < 1:
        parser.error("require positive memory budget")
    try:
        cases = select_cases(args)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "metrics.json").exists():
        parser.error("output directory already contains an evaluation; choose a new directory")
    system = environment(args.threads)
    single = len(cases) == 1 and args.repeats == 1
    rows = []
    for case in cases:
        rows.extend(run_case(case, args, system, single))
        # Preserve completed records if a later case is interrupted.
        write_outputs(args.output_dir, rows, grouped_summary(rows))
    if single:
        print(json.dumps(rows[0]))
        return int(rows[0]["status"] != "ok")
    print(json.dumps(grouped_summary(rows)["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
