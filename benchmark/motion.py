"""Metrics over row-major grids and stable source pixel identities."""
import numpy as np


def trajectory(assignments, height, width):
    """Return (T,N,2) coordinates in (y,x) order, indexed by source ID."""
    positions = np.empty(assignments.shape, dtype=np.intp)
    np.put_along_axis(positions, assignments, np.arange(height * width)[None, :], axis=1)
    return np.stack(np.divmod(positions, width), axis=-1)


def motion_metrics(assignments, height, width, reference=None):
    positions = trajectory(assignments, height, width)
    velocity = np.diff(positions, axis=0)
    epe = None
    if reference is not None:
        ref = trajectory(reference, height, width)
        epe = float(np.linalg.norm(positions - ref, axis=-1).mean())

    local = None
    if len(velocity):
        source_order = assignments[:-1, :, None]
        flow = np.take_along_axis(velocity, source_order, axis=1)
        flow = flow.reshape(-1, height, width, 2)
        horizontal = np.linalg.norm(np.diff(flow, axis=2), axis=-1)
        vertical = np.linalg.norm(np.diff(flow, axis=1), axis=-1)
        pairs = horizontal.size + vertical.size
        local = float((horizontal.sum() + vertical.sum()) / pairs) if pairs else None

    result = {
        "interframe_mean_move_pixels": float(np.linalg.norm(velocity, axis=-1).mean())
        if len(velocity) else None,
        "second_order_mean_pixels": float(np.linalg.norm(np.diff(velocity, axis=0), axis=-1).mean())
        if len(velocity) >= 2 else None,
        "local_motion_difference_pixels": local,
        "epe_pixels": epe,
    }
    diagonal = np.hypot(height, width)
    return result | {key.removesuffix("_pixels") + "_normalized":
                     float(value / diagonal) if value is not None else None
                     for key, value in result.items()}
