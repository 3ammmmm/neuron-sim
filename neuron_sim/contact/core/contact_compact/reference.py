# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: masked batched top-k.
"""Assemble fixed contact slots from batched narrow-phase candidates."""

import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Data, Model


def assemble(layout, params, cand_dist, cand_pos, cand_frame, pair_hit, *, validity=()) -> dict:
    """Return contact fields and this call's per-environment contact_overflow delta."""
    nenv = cand_dist.shape[0]
    pair = np.empty(layout.ncand, dtype=np.int32)
    for entries in layout.candidates.values():
        for pair_id, start, width in entries:
            pair[start:start + width] = pair_id

    margin = params.includemargin.astype(cand_dist.dtype, copy=False)
    valid = cand_dist < margin
    for slots, detected in validity:
        valid[:, slots] = detected
    valid &= pair_hit[:, pair]
    selected = np.empty((nenv, layout.ncon_max), dtype=np.int32)
    for dim in np.unique(params.dim):
        candidates = np.flatnonzero(params.dim == dim)
        slots = np.flatnonzero(layout.contact_dim == dim)
        if len(candidates) > len(slots):
            depth = np.where(valid[:, candidates], cand_dist[:, candidates], np.inf)
            order = np.argsort(depth, axis=1, kind='stable')[:, :len(slots)]
            selected[:, slots] = candidates[order]
        else:
            selected[:, slots] = candidates

    active = np.take_along_axis(valid, selected, axis=1)
    ncon = active.sum(axis=1, dtype=np.int32)
    fields = dict(contact_cand=np.where(active, selected, -1), ncon=ncon,
                  contact_overflow=valid.sum(axis=1, dtype=np.int32) - ncon)
    for name, values, fill in (('dist', cand_dist, CONTACT_INACTIVE_DIST),
                               ('pos', cand_pos, 0), ('frame', cand_frame, 0)):
        axes = (...,) + (None,) * (values.ndim - 2)
        gathered = np.take_along_axis(values, selected[axes], axis=1)
        fields['contact_' + name] = np.where(active[axes], gathered, fill)
    for name in ('geom', 'dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp'):
        values = getattr(params, name)
        if values.dtype.kind == 'f':
            values = values.astype(cand_dist.dtype, copy=False)
        fields['contact_' + name] = values[selected]
    return fields


def compact(m: Model, d: Data, *, validity=()) -> Data:
    layout = make_contact_layout(m)
    if not layout.ncand:
        return d
    fields = assemble(layout, make_contact_params(m), d.cand_dist, d.cand_pos, d.cand_frame, d.pair_hit,
                      validity=validity)
    dropped = fields.pop('contact_overflow')
    counts = d.overflow_count.copy()
    counts[:, flags.counter_index('contact_overflow')] += dropped
    mask = (dropped > 0).astype(d.flags.dtype) << flags.bit('CONTACT_OVERFLOW')
    return d.replace(**fields, flags=d.flags | mask, overflow_count=counts)
