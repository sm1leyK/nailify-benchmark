"""Candidate manifest and deterministic synthetic cases."""
import json
from pathlib import Path

import numpy as np

from benchmark.inputs import local_case
from benchmark.motion import trajectory


REAL = ("real-static", "real-dynamic")
BUDGET_SECONDS = {16: 2, 32: 5, 64: 20, 128: 60}


def load_manifest():
    return json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))


def select_suite(rows, suite):
    if suite == "quick":
        return [row for row in rows if row["quick"]]
    if suite == "development":
        return [row for row in rows if row["split"] == "development"]
    raise ValueError(f"unsupported development suite: {suite}")


def make_source(side, rng, pattern):
    y, x = np.indices((side, side))
    if pattern == "speckle":
        return rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
    if pattern == "stripes":
        indices = (x + y // 4) // max(1, side // 8)
    elif pattern == "blocks":
        indices = (x // (side // 4) + 4 * (y // (side // 4)))
    elif pattern == "rings":
        indices = np.hypot(y - side / 2, x - side / 2).astype(int) // 2
    elif pattern == "ramp":
        offset = rng.integers(0, 256, 3)
        return ((np.stack((x, y, x + y), axis=-1) * (255 // side) + offset) % 256).astype(np.uint8)
    else:
        raise ValueError(f"unknown pattern: {pattern}")
    palette = rng.integers(0, 256, (16, 3), dtype=np.uint8)
    return palette[indices % len(palette)]


def synthetic_case(row):
    p = row["parameters"]
    side, frames, kind = row["resolution"], row["frames"], row["type"]
    rng = np.random.default_rng(p["seed"])
    source = make_source(side, rng, p["pattern"])
    if kind == "color-mismatch":
        # Reserve disjoint red-channel ranges to make exact matching impossible.
        source[..., 0] //= 2
        targets = []
        for t in range(frames):
            target = np.roll(source, (p["dy"] * t, p["dx"] * t), axis=(0, 1)).copy()
            target[..., 0] += 128
            if p["variant"] % 2:
                target[..., 1] = 255 - target[..., 1]
            targets.append(target)
        return source, np.stack(targets), None

    identity = np.arange(side * side).reshape(side, side)
    assignments = []
    for t in range(frames):
        phase = t + 1
        grid = identity.copy()
        if kind == "shuffle":
            block = p["shuffle_block"]
            if not block:
                grid = rng.permutation(grid.ravel()).reshape(grid.shape)
            else:
                for y in range(0, side, block):
                    for x in range(0, side, block):
                        patch = grid[y:y + block, x:x + block]
                        patch[:] = rng.permutation(patch.ravel()).reshape(patch.shape)
        if kind in ("rotation", "compound"):
            turns = p["direction"] * (1 + t // p["rotation_period"])
            grid = np.rot90(grid, turns).copy()
        if kind in ("translation", "compound"):
            shift = (phase * p["step"] * p["dy"], phase * p["step"] * p["dx"])
            grid = np.roll(grid, shift, axis=(0, 1))
        if kind in ("local-warp", "compound"):
            y, x = p["patch_origin"]
            length = p["patch_side"]
            patch = grid[y:y + length, x:x + length]
            direction = p["step"] * phase * p["direction"]
            patch[:] = np.roll(patch, direction, axis=p["variant"] % 2)
        assignments.append(grid.ravel())
    reference = np.stack(assignments)
    targets = source.reshape(-1, 3)[reference].reshape(frames, side, side, 3)
    return source, targets, reference


def real_case(row, assets_manifest):
    if assets_manifest is None:
        raise FileNotFoundError("approved real assets not supplied")
    files = json.loads(assets_manifest.read_text(encoding="utf-8"))
    assets = files.get(row["id"])
    required = ("source", "target", "provenance", "license")
    if not assets or any(not assets.get(key) for key in required):
        raise FileNotFoundError("case requires source, target, provenance and license metadata")
    source, targets, _ = local_case(
        assets_manifest.parent / assets["source"], assets_manifest.parent / assets["target"],
        row["resolution"], row["frames"],
    )
    details = {"provenance": assets["provenance"], "license": assets["license"]}
    return source, targets, None, details


def save_case(path, source, targets, reference):
    """Evaluator-side artifact. Never passed to a solver."""
    arrays = {"source": source, "targets": targets}
    if reference is not None:
        arrays.update(reference_assignments=reference,
                      reference_trajectory=trajectory(reference, *source.shape[:2]))
    np.savez_compressed(path, **arrays)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Materialize synthetic cases for the evaluator.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("quick", "development"))
    args = parser.parse_args()
    manifest = load_manifest()
    rows = select_suite(manifest, args.suite) if args.suite else manifest
    args.output_dir.mkdir(parents=True, exist_ok=False)
    count = 0
    for row in rows:
        if row["type"] not in REAL:
            save_case(args.output_dir / f"{row['id']}.npz", *synthetic_case(row))
            count += 1
    print(f"Materialized {count} synthetic cases in {args.output_dir}")


if __name__ == "__main__":
    main()
