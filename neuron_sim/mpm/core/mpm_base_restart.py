"""In-memory checkpoints for the base MPM step, keyed by stable identities.

The target owns slot placement and inactive padding. Model options (gravity,
timestep) are external to the binding and must be kept by the caller.

A checkpoint holds the reads of the base binding only: identities, inputs and
particle history. It holds no field on the neighbor axis (those are scratch,
cleared on restore), so any stencil width works. Fields added by selected
operators and the simulation time are not part of it.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core import mpm_step_state as step
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_base_restart",
    summary="In-memory checkpoints of the base MPM step, keyed by environment and particle identities.",
    reference=(),
    kernel=(),
    static=("PERSIST", "CLEAR", "MATERIAL", "ENV_INPUTS", "Checkpoint", "project", "restore", "validate_restored"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

PERSIST = step.BINDING.reads
CLEAR = step.CLEAR
MATERIAL = tuple(name for name in batch.READ_ONLY if step.AXES[name] == ('particle',) and name != 'particle_valid')
ENV_INPUTS = tuple(name for name in batch.READ_ONLY if step.AXES[name][0] != 'particle')


@dataclass(frozen=True)
class Checkpoint:
    dimensions: batch.Dimensions
    fields: MappingProxyType


def _validate(plan, values, axes):
    # The base binding, or the binding of a wide step that keeps its bucket order (step.REBUCKETED): it reads
    # the same fields and only writes more, so its checkpoint is the same.
    if plan.binding.reads != step.BINDING.reads or plan.materials is not None:
        raise ValueError('expected base MPM binding')
    plan.validate(values, axes)


def _rows(labels, env_ids):
    lookup = {int(label): row for row, label in enumerate(labels)}
    if len(lookup) != len(labels) or (labels < 0).any():
        raise ValueError('invalid env_id')
    if env_ids is None:
        return lookup
    selected = {}
    for label in env_ids:
        if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)):
            raise TypeError('expected integer environment IDs')
        label = int(label)
        if label not in lookup or label in selected:
            raise ValueError('missing or duplicate env_id')
        selected[label] = lookup[label]
    return selected


def project(plan, values, axes, *, env_ids=None):
    """Freeze only formal reads, in requested environment order, without aliases."""
    _validate(plan, values, axes)
    rows = list(_rows(values['env_id'], env_ids).values())
    fields = {}
    for name in PERSIST:
        array = values[name][rows]
        fields[name] = np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)
    return Checkpoint(plan.dimensions, MappingProxyType(fields))


def _slots(fields, row):
    active = np.flatnonzero(fields['particle_valid'][row])
    ids = fields['particle_id'][row, active]
    if (ids < 0).any() or np.unique(ids).size != ids.size:
        raise ValueError('invalid active particle_id')
    order = np.argsort(ids)
    return ids[order], active[order]


def _mapping(plan, values, axes, saved, env_ids):
    _validate(plan, values, axes)
    fields = saved.fields
    if saved.dimensions != plan.dimensions or fields.keys() != set(PERSIST):
        raise ValueError('incompatible MPM dimensions or checkpoint fields')
    count = fields['env_id'].size
    for name, array in fields.items():
        if array.shape != (count, *plan.shapes[name][1:]) or array.dtype != plan.dtypes[name]:
            raise ValueError(f'incompatible checkpoint layout: {name}')
    sources = _rows(fields['env_id'], env_ids)
    targets = _rows(values['env_id'], sources)
    for label, source in sources.items():
        target = targets[label]
        old_ids, old = _slots(fields, source)
        new_ids, new = _slots(values, target)
        if not np.array_equal(old_ids, new_ids):
            raise ValueError(f'particle_id mismatch in environment {label}')
        for name in MATERIAL:
            if not np.array_equal(fields[name][source, old], values[name][target, new]):
                raise ValueError(f'{name}: material mismatch in environment {label}')
        yield source, target, old, new


def restore(plan, values, axes, saved, *, env_ids=None):
    """Return an independent frame. By default restore all saved environments."""
    mapping = list(_mapping(plan, values, axes, saved, env_ids))
    result = {name: array.copy() for name, array in values.items()}
    for source, target, old, new in mapping:
        for name in batch.STATE:
            result[name][target, new] = saved.fields[name][source, old]
        for name in ENV_INPUTS:
            result[name][target] = saved.fields[name][source]
        for name in CLEAR:
            result[name][target] = 0
    return result


def validate_restored(plan, values, axes, saved, *, env_ids=None):
    """Check compatibility, active history and every invalidated port before stepping."""
    for source, target, old, new in _mapping(plan, values, axes, saved, env_ids):
        for name in batch.STATE:
            if not np.array_equal(values[name][target, new], saved.fields[name][source, old], equal_nan=True):
                raise ValueError(f'{name}: particle history mismatch')
        for name in ENV_INPUTS:
            if not np.array_equal(values[name][target], saved.fields[name][source], equal_nan=True):
                raise ValueError(f'{name}: environment input mismatch')
        for name in CLEAR:
            if values[name][target].any():
                raise ValueError(f'{name}: stale scratch')
