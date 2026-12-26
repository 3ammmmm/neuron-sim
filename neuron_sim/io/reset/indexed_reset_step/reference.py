"""Independent, copy-on-write indexed reset for host Data."""

from numbers import Integral
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.io.state.state_branch.reference import _ids
from neuron_sim.types import Data

BINDING = contract.BINDING


class ResetResult(NamedTuple):
    data: Data
    selected: np.ndarray
    request_index: np.ndarray


def indexed_reset_step(model, data, env_ids=None, *, initial=None, keyframe=None, qpos=None, qvel=None,
                       history_fields=None):
    """Return new Data and per-environment selection and winning request (-1 if absent).

    initial is a full same-model batch: copy only integration state, including
    warmstart. Otherwise warmstart is zero. Overrides have one row per request.
    Explicit extension histories reset to zero except schedule step IDs (-1).
    Unlisted arrays remain shared. No input is modified, even on rejection.
    """
    ids = np.arange(data.nenv) if env_ids is None else _ids(env_ids, data.nenv)
    winner = np.full(data.nenv, -1, dtype=np.intp)
    np.maximum.at(winner, ids, np.arange(len(ids)))
    selected = winner >= 0
    rows = np.flatnonzero(selected)
    if keyframe is not None:
        if initial is not None:
            raise ValueError('initial and keyframe are alternative sources')
        if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
            raise TypeError('keyframe must be an integer')
        if not 0 <= keyframe < model.nkey:
            raise IndexError('keyframe out of range')

    specs = layout.table(model)
    ports = contract.binding(history_fields) if history_fields is not None else BINDING
    updates = {}
    for name in ports.writes[:-len(contract.RECEIPT)]:
        current = getattr(data, name, None)
        if not isinstance(current, np.ndarray):
            raise ValueError(f'missing field {name}')
        if name in specs:
            spec = specs[name]
            shape, _ = layout.field_shapes(spec, model)
            dtype = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}[spec.kind]
            if current.shape != (data.nenv, *shape) or current.dtype != dtype:
                raise ValueError(f'invalid layout for {name}')
            fill = spec.zero
        else:
            fill = -1 if name in contract.EMPTY_STEP else 0
            if fill < 0 and current.dtype.kind != 'i':
                raise TypeError(f'{name} requires signed step IDs')
        updated = current.copy()
        updated[rows] = fill
        updates[name] = updated

    if initial is not None:
        for name in contract.STATE:
            source = getattr(initial, name, None)
            target = updates[name]
            if not isinstance(source, np.ndarray) or source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f'initial {name} must match the batch')
            target[rows] = source[rows]
    else:
        updates['eq_active'][rows] = model.eq_active0
        if keyframe is None:
            updates['qpos'][rows] = model.qpos0
            bodies = np.flatnonzero(model.body_mocapid >= 0)
            slots = model.body_mocapid[bodies]
            for name in ('pos', 'quat'):
                updates['mocap_' + name][np.ix_(rows, slots)] = getattr(model, 'body_' + name)[bodies]
        else:
            for name, key in contract.KEYFRAME:
                target = updates[name]
                target[rows] = getattr(model, key)[keyframe].reshape(target.shape[1:])

    for name, values in (('qpos', qpos), ('qvel', qvel)):
        if values is not None:
            if not isinstance(values, np.ndarray) or values.dtype != data.dtype:
                raise TypeError(f'{name} must be an array of dtype {data.dtype}')
            if values.shape != (len(ids), *updates[name].shape[1:]):
                raise ValueError(f'{name} must have one row per request')
            updates[name][rows] = values[winner[rows]]

    constraints = make_constraint_layout(model)
    fixed = constraints.ne + constraints.nf + constraints.nl
    for name in contract.FIXED:
        updates[name][rows, :fixed] = getattr(constraints, name)[:fixed]
    return ResetResult(data.replace(**updates), selected, winner)
