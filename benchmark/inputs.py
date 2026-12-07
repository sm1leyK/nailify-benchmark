"""Deterministic synthetic cases and shared preprocessing for local files."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


SPLIT_SEEDS = {"debug": 20260401}


def generated_case(side, frames, split):
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    source = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
    target = rng.integers(0, 256, source.shape, dtype=np.uint8)
    targets = np.stack([np.roll(target, step, axis=1) for step in range(frames)])
    return source, targets


def preprocess(image, side):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    return np.asarray(ImageOps.fit(rgb, (side, side), Image.Resampling.LANCZOS))


def local_case(source_path, target_path, side, frames):
    with Image.open(source_path) as image:
        source = preprocess(image, side)
    with Image.open(target_path) as image:
        count = getattr(image, "n_frames", 1)
        if frames > 1 and (image.format != "GIF" or count < frames):
            raise ValueError(f"dynamic input requires a GIF with at least {frames} frames")
        indices = [0] if frames == 1 else [k * (count - 1) // (frames - 1) for k in range(frames)]
        targets = []
        for index in indices:
            image.seek(index)
            targets.append(preprocess(image, side))
    return source, np.stack(targets), {
        "kind": "local",
        "source": Path(source_path).name,
        "target": Path(target_path).name,
        "target_frame_indices": indices,
    }
