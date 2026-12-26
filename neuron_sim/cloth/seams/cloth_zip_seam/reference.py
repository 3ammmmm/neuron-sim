"""Progress-controlled stitches along two material polylines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam


class ClothZipSeam(NamedTuple):
    front: np.ndarray
    closure: np.ndarray
    change: np.ndarray
    point_position: np.ndarray
    point_velocity: np.ndarray
    gap: np.ndarray
    relative_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    energy: np.ndarray


def _locate(nodes, arc, sample, count):
    nodes = np.asarray(nodes)
    arc = np.asarray(arc, dtype=sample.dtype)
    if nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or len(nodes) < 2:
        raise ValueError('expected a polyline of integer node indices')
    if np.any(nodes < 0) or np.any(nodes >= count):
        raise IndexError('polyline node out of bounds')
    if arc.shape != nodes.shape or not np.all(np.isfinite(arc)) or not np.all(np.diff(arc) > 0):
        raise ValueError('expected strictly increasing finite material lengths per node')
    if not np.all((arc[0] <= sample) & (sample <= arc[-1])):
        raise ValueError('sample outside material polyline')
    end = np.maximum(1, np.searchsorted(arc, sample))
    fraction = (sample - arc[end - 1]) / (arc[end] - arc[end - 1])
    return nodes.astype(np.intp)[np.stack((end - 1, end), axis=1)], fraction


def cloth_zip_seam(position, velocity, lines, lengths, samples, bounds, progress, stiffness, damping,
                   *, reverse=False, previous_closure=0.0, fixed=False, rest_gap=0.0) -> ClothZipSeam:
    """Evaluate a zipper on shared (env, node, 3) states without mutating history.

    Each of the two lines lists node indices and has its own increasing
    material lengths. Each (stitch, 2) sample gives one length per side,
    in stitch order (either side may run backwards). Normalized bounds
    partition [0, 1] into one interval per stitch. Progress in [0, 1] and
    boolean reverse broadcast to (env,); front is measured from the left.

    The covered fraction of each interval scales both coefficients of
    cloth_seam. Pass closure (env, stitch) back as previous_closure to
    obtain signed engagement changes. Loads depend only on current coverage.
    Open stitches retain geometry but contribute no load or energy.
    """
    if position.ndim != 3:
        raise ValueError('expected (env, node, 3) positions')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    samples = np.asarray(samples, dtype=dtype)
    bounds = np.asarray(bounds, dtype=dtype)
    if len(lines) != 2 or len(lengths) != 2 or samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError('expected two polylines and (stitch, 2) material samples')
    if (bounds.shape != (len(samples) + 1,) or bounds[0] != 0 or bounds[-1] != 1
            or not np.all(np.diff(bounds) > 0)):
        raise ValueError('expected increasing stitch bounds from 0 to 1')
    sides = [_locate(lines[side], lengths[side], samples[:, side], position.shape[1]) for side in range(2)]
    edges, coordinate = (np.stack(pair, axis=1) for pair in zip(*sides, strict=True))

    progress = np.broadcast_to(np.asarray(progress, dtype=dtype), (len(position),))
    reverse = np.broadcast_to(reverse, progress.shape)
    if reverse.dtype != np.bool_:
        raise TypeError('expected boolean reverse')
    previous = np.broadcast_to(np.asarray(previous_closure, dtype=dtype), (len(position), len(samples)))
    if not np.all((progress >= 0) & (progress <= 1)) or not np.all((previous >= 0) & (previous <= 1)):
        raise ValueError('progress and previous closure must be in [0, 1]')
    front = np.where(reverse, 1 - progress, progress)
    covered = np.where(reverse[:, None], bounds[1:] - front[:, None], front[:, None] - bounds[:-1])
    closure = np.clip(covered / np.diff(bounds), 0, 1)
    active = closure > 0

    def scale(value):
        return closure * np.where(active, np.asarray(value, dtype=dtype), 0)

    seam = cloth_seam(position, velocity, edges, coordinate, scale(stiffness), scale(damping),
                      rest_gap=rest_gap, fixed=fixed, active=active)
    return ClothZipSeam(front, closure, closure - previous, *seam)
