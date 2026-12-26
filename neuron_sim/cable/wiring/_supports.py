"""Shared pieces of the cable support terms: the two ends of every live chain of the committed snapshot in
material order (end 0 holds the lowest node ``arc``), constants given per cable end, and the controls of the
bound frame on the committed slots."""

import numpy as np

from neuron_sim.cable.wiring import _sliders

timestep = _sliders.timestep
controls = _sliders.controls


def per_end(value, ncable, tail, dtype):
    """A constant shared by all environments as one value per cable end ``(ncable, 2, *tail)``."""
    return np.broadcast_to(np.asarray(value, dtype), (ncable, 2, *tail))


def per_row(value, count, tail, dtype):
    """A constant shared by all environments as one row per support ``(count, *tail)``."""
    return np.broadcast_to(np.asarray(value, dtype), (count, *tail))


def ends(group, snapshot):
    """Local node indices ``(row, 2)`` of the first and last node of every row of ``group`` in material order."""
    last = group.slots.shape[1] - 1
    first = np.where(np.asarray(snapshot['reverse'])[group.env, group.cable], last, 0)
    return np.stack((first, last - first), axis=1)


def neighbours(index):
    """For end node indices ``index``: the local index of the next node along the chain and of the segment
    between the two."""
    inner = np.where(index == 0, 1, index - 1)
    return inner, np.minimum(index, inner)


def pick(values, index):
    """``values[row, index[row, k]]`` for ``values`` (row, node or edge, ...) and ``index`` (row, k)."""
    return values[np.arange(len(index))[:, None], index]


def local(index, count):
    """Local indices ``index`` (negative ones count from the end) into a chain of ``count`` nodes, and whether
    all of them lie on it."""
    index = np.asarray(index, np.intp)
    inside = bool(np.all((index >= -count) & (index < count)))
    return index % count, inside


def connected(target, groups, dtype):
    """Initial ``cable_connected`` (env, cable, end): every cable end bound."""
    return np.ones((*np.shape(target['arc'])[:2], 2), dtype)
