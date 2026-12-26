"""Write already computed height-field candidates into reserved prism slots."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST

OPERATOR = Operator(
    name="hfield_candidate_scatter",
    summary="Write already computed height-field candidates into reserved prism slots.",
    reference=("scatter",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def scatter(cand_dist, cand_pos, cand_frame, intervals, env, prism, offset, dist, pos, frame):
    """Return candidate arrays, preserving slots outside the supplied intervals.

    intervals[prism] is (absolute start, width), shared across environments.
    Each sparse record addresses one (env, prism, offset); an absent record is
    inactive. Pair hits and margins belong to the caller, not the scatter.
    """
    intervals = np.asarray(intervals)
    if intervals.ndim != 2 or intervals.shape[1] != 2 or intervals.dtype.kind not in 'iu':
        raise ValueError('expected integer (start, width) intervals')
    nenv, ncand = cand_dist.shape
    start, width = intervals.T
    if np.any(start < 0) or np.any(start > ncand) or np.any(width < 0) or np.any(width > ncand - start):
        raise ValueError('interval outside candidate buffer')
    start, width = start.astype(np.intp), width.astype(np.intp)
    ordered = np.flatnonzero(width)[np.argsort(start[width > 0])]
    if np.any(start[ordered[:-1]] + width[ordered[:-1]] > start[ordered[1:]]):
        raise ValueError('overlapping prism intervals')

    env, prism, offset = map(np.asarray, (env, prism, offset))
    if any(index.ndim != 1 or index.dtype.kind not in 'iu' or index.shape != env.shape
           for index in (env, prism, offset)):
        raise ValueError('expected parallel integer record indices')
    if np.any(env < 0) or np.any(env >= nenv) or np.any(prism < 0) or np.any(prism >= len(start)):
        raise ValueError('invalid environment or prism')
    if np.any(offset < 0) or np.any(offset >= width[prism]):
        raise ValueError('record outside prism interval')
    slot = start[prism] + offset.astype(np.intp)
    if np.unique(np.ravel_multi_index((env, slot), (nenv, ncand))).size != slot.size:
        raise ValueError('duplicate candidate destination')

    result = {}
    for name, source, values, tail, fill in (
        ('cand_dist', cand_dist, dist, (), CONTACT_INACTIVE_DIST),
        ('cand_pos', cand_pos, pos, (3,), 0),
        ('cand_frame', cand_frame, frame, (3, 3), 0),
    ):
        if source.shape != (nenv, ncand, *tail) or np.shape(values) != (slot.size, *tail):
            raise ValueError(f'invalid {name} shape')
        target = source.copy()
        for first, count in zip(start, width, strict=True):
            target[:, first:first + count] = fill
        target[env, slot] = values
        result[name] = target
    return result
