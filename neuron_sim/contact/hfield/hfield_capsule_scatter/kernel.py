# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: emit resident interval writes; retain prism indices.
"""Scatter sparse, source-ordered records without compacting them."""

from operator import index

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield import hfield_interval_store as _hfield_interval_store


def emit(cx, cand_dist, cand_pos, cand_frame, intervals, keep, dist, pos, frame):
    """Update disjoint caller-owned tables. For every retained row, source[row] == row.

    intervals[row] is static and reserves at most one hit, at its first slot.
    A zero-width interval requires that its source never be retained.
    """
    intervals = tuple((index(start), index(width)) for start, width in intervals)
    count, capacity = len(intervals), cand_dist.shape[0]
    tables = (cand_dist, cand_pos, cand_frame)
    payload = (dist, pos, frame)
    if keep.shape != (count, 1) or any(table.shape != (capacity, cols) or field.shape != (count, cols)
                                       for table, field, cols in zip(tables, payload, (1, 3, 9), strict=True)):
        raise ValueError('expected candidate tables and one sparse record per prism')
    end = 0
    for start, width in sorted(intervals):
        if start < 0 or width < 0 or start + width > capacity:
            raise ValueError('interval outside candidate table')
        if width:
            if start < end:
                raise ValueError('overlapping prism intervals')
            end = start + width
    for prism, (start, width) in enumerate(intervals):
        if width:
            _hfield_interval_store.emit(cx, *tables, (start, 1), keep.rows(prism, 1),
                                        *(field.rows(prism, 1) for field in payload))
        if width > 1:
            for table, fill in zip(tables, (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
                tail = table.rows(start + 1, width - 1)
                cx.issue('fill', tail, tail, fill)
