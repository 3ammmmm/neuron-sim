"""Exact cable step restart, not a remesh or a solver warm start."""

import numpy as np

from neuron_sim.cable.core import cable_step_state as step
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_restart",
    summary="Export and restore exact cable step state between batches with the same layout.",
    reference=(),
    kernel=(),
    static=("STAGES", "export", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

STAGES = ()


def export(model, data):
    """Snapshot the next step's inputs, including material-ordered endpoint IDs."""
    step.validate(model, data)
    return {name: data[name].copy() for name in step.BINDING.reads}


def _rows(selection, count):
    if selection is None:
        return range(count)
    rows = np.asarray(selection)
    if rows.dtype == bool and rows.shape == (count,):
        return np.flatnonzero(rows)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise ValueError('expected environment indices or a boolean mask')
    if np.any(rows < 0) or np.any(rows >= count) or np.unique(rows).size != rows.size:
        raise ValueError('invalid or duplicate environment index')
    return rows


def _cables(data, row):
    return {int(key): (row, slot) for slot, key in enumerate(data['cable_id'][row]) if key >= 0}


def _slots(data, index):
    nodes = np.flatnonzero(data['node_id'][index] >= 0)
    edges = nodes[:-1]
    if data['reverse'][index]:
        return nodes[::-1], edges[::-1]
    return nodes, edges


def _restore_cable(saved, source, result, dest):
    old_nodes, old_edges = _slots(saved, source)
    nodes, edges = _slots(result, dest)
    for name in (*step.READ_ONLY, 'moving'):
        if not np.array_equal(saved[name][source], result[name][dest]):
            raise ValueError(f'endpoint mismatch: {name}')
    for name in ('arc', 'node_id', 'fixed'):
        if not np.array_equal(saved[name][source][old_nodes], result[name][dest][nodes]):
            raise ValueError(f'incompatible material interval or node: {name}')
    for name in ('position', 'velocity'):
        result[name][dest][nodes] = saved[name][source][old_nodes]
    for name in step.STATE:
        if 'segment' in step.AXES[name]:
            result[name][dest][edges] = saved[name][source][old_edges]
    delta = np.diff(result['position'][dest][nodes], axis=0)
    result['actual_length'][dest][edges] = np.hypot.reduce(delta, axis=-1)


def restore(model, saved, target, env_ids=None):
    """Return independent data in target storage order for the same batch layout.

    Select same-numbered rows by index vector or boolean mask. Cable slots,
    holes and storage direction may differ, but not material cuts, identities
    or support roles. Keep target padding and unselected rows. Only geometric
    length is available before the next solve; invalidate all other outputs.
    """
    step.validate(model, target)
    if saved.keys() != set(step.BINDING.reads):
        raise ValueError('unexpected restart fields')
    for name, value in saved.items():
        if value.shape != target[name].shape or value.dtype != target[name].dtype:
            raise ValueError(f'incompatible restart layout: {name}')
    result = {name: value.copy() for name, value in target.items()}
    step.validate(model, {**saved, **{name: result[name] for name in step.SCRATCH}})
    for row in _rows(env_ids, len(target['arc'])):
        sources = _cables(saved, row)
        destinations = _cables(target, row)
        if sources.keys() != destinations.keys():
            raise ValueError('cable identity mismatch')
        for name in step.SCRATCH:
            result[name][row].fill(0)
        for key, dest in destinations.items():
            _restore_cable(saved, sources[key], result, dest)
    return result
