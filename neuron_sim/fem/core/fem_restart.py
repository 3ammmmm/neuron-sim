"""Logical FEM checkpoints. Local node, element and material slots are not identities."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_restart",
    summary="Export, check and restore logical FEM checkpoints by stable node, element and environment IDs.",
    reference=(),
    kernel=(),
    static=("Snapshot", "export", "check_compatible", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Snapshot:
    fields: dict[str, np.ndarray]
    checksum: bytes


def _checksum(fields):
    digest = sha256()
    for name in sorted(fields):
        value = fields[name]
        digest.update(repr((name, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.digest()


def _mesh(model):
    fields = dict(node_id=model.node_id, source_id=model.source_id, reference=model.reference,
                  element_id=model.element_id, corners=model.node_id[model.tets], material_id=model.material_id)
    for name in (*fem.ELASTIC, 'plastic', 'parameters'):
        fields[name] = getattr(model, name)[model.material_index]
    return fields


def export(model, data):
    """Detach persistent state and compatibility metadata, including disabled elements."""
    fem.validate(model, data)
    fields = {name: value.copy() for name, value in _mesh(model).items()}
    for name in ('env_id', 'valid', 'fixed', *fem.STATE):
        fields[name] = getattr(data, name).copy()
    return Snapshot(fields, _checksum(fields))


def _order(old, new, name):
    slots = {key: index for index, key in enumerate(old)}
    if slots.keys() != set(new):
        raise ValueError(f'incompatible {name}')
    return np.array([slots[key] for key in new], dtype=np.intp)


def check_compatible(saved, model, initial, reset=None):
    """Validate before committing; return target rows, source rows and source slot orders."""
    fem.validate(model, initial)
    fields = saved.fields
    if _checksum(fields) != saved.checksum:
        raise ValueError('FEM snapshot checksum mismatch')
    if fields['position'].dtype != initial.dtype:
        raise TypeError('snapshot precision mismatch')
    nodes = _order(fields['node_id'], model.node_id, 'node_id')
    elements = _order(fields['element_id'], model.element_id, 'element_id')
    for name, value in _mesh(model).items():
        order = nodes if name in ('node_id', 'source_id', 'reference') else elements
        if not np.array_equal(fields[name][order], value):
            raise ValueError(f'incompatible {name}')
    if reset is None:
        reset = np.zeros(initial.nenv, bool)
    if not isinstance(reset, np.ndarray) or reset.dtype != bool or reset.shape != (initial.nenv,):
        raise ValueError('expected boolean reset mask in destination order')
    envs = {key: index for index, key in enumerate(fields['env_id'])}
    rows = np.array([envs.get(key, -1) for key in initial.env_id], dtype=np.intp)
    target = np.flatnonzero(~reset & (rows >= 0))
    source = rows[target]
    if not np.array_equal(fields['valid'][np.ix_(source, elements)], initial.valid[target]):
        raise ValueError('incompatible valid mask')
    return target, source, nodes, elements


def restore(saved, model, initial, reset=None):
    """Keep target inputs and scratch. New/reset rows and newly pinned motion stay initial."""
    target, source, nodes, elements = check_compatible(saved, model, initial, reset)
    values = {spec.name: getattr(initial, spec.name).copy() for spec in fem.FIELDS}
    node_index = np.ix_(source, nodes)
    element_index = np.ix_(source, elements)
    pinned = initial.fixed[target] & ~saved.fields['fixed'][node_index]
    for name in fem.STATE:
        index = element_index if name in fem.HISTORY else node_index
        value = saved.fields[name][index]
        if name in fem.MOTION:
            value[pinned] = getattr(initial, name)[target][pinned]
        values[name][target] = value
    return initial.replace(**values)
