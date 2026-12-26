"""Plan committed MPM/rigid exchange restores by stable identity, never by grid address.

The destination owns topology, physical inputs and initialization of new IDs.
Even a matching boundary needs a fresh contact and next-frame version.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime import layout, plan
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_rigid_restore",
    summary="Plan and apply restores of committed MPM and rigid exchange state by stable identity.",
    reference=(),
    kernel=(),
    static=(),
    host=("RIGID", "VERSIONS", "CLEAR", "RowPlan", "build", "restore"),
    device_entry=None,
    status="reference",
    internal=False,
)

RIGID = ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega')
VERSIONS = ('particle_version', 'grid_version', 'response_version')
CLEAR = (*state.CLEAR, 'grid_position', 'wall_velocity', 'body_impulse', 'angular_impulse',
         'enabled', 'point', 'normal', 'distance', 'friction')


@dataclass(frozen=True)
class RowPlan:
    """Slot pairs are (source, destination); group slots include their particle."""

    env_id: int
    source: int
    target: int
    particles: tuple
    groups: tuple
    bodies: tuple
    same_grid: bool
    replaced_boundaries: tuple


def _index(ids, name):
    result = {}
    for slot, key in enumerate(ids):
        if (isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer))
                or key < 0 or key in result):
            raise ValueError(f'invalid or duplicate {name}')
        result[int(key)] = slot
    return result


def _frame(model, data):
    extension = mpm_rigid_ports.build(model)
    declarations = plan.declarations(model)
    if getattr(type(data), '_step_owner', None) is not declarations:
        raise ValueError('batch does not belong to model')
    if not any(item == mpm_rigid_ports.build(model, item.binding.segment) for item in declarations):
        raise ValueError('missing MPM rigid exchange binding')
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
    for spec in extension.state:
        value = getattr(data, spec.name, None)
        shape = (data.nenv, *layout.field_shapes(spec, model)[0])
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != kinds[spec.kind]:
            raise ValueError(f'invalid exchange field: {spec.name}')
    return state.build(model, 1, data.dtype), _index(data.env_id, 'env_id')


def _row(schema, data, row):
    origin, spacing = data.grid_origin[row], data.grid_spacing[row]
    if not np.isfinite(origin).all() or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('invalid grid geometry')
    values = {name: getattr(data, name)[row:row + 1] for name in schema.shapes}
    values['neighbor_valid'] = np.zeros_like(values['neighbor_valid'])
    maps = schema.validate(values, schema.axes)
    particles = {key: slot[1] for key, slot in maps[0].items()}
    groups = {key: slot[1:] for key, slot in maps[1].items()} if len(maps) > 1 else {}
    bodies = _index(data.rigid_id[row], 'rigid_id')
    active = data.enabled[row]
    ids = _index(data.boundary_id[row, active], 'boundary_id')
    nodes = _index(data.boundary_node[row, active], 'boundary_node')
    if any(node >= schema.dimensions.nnode for node in nodes):
        raise ValueError('boundary_node outside grid')
    owners = dict(zip(ids, data.boundary_body_id[row, active], strict=True))
    if not bodies.keys() >= set(owners.values()):
        raise ValueError('unknown boundary_body_id')
    return particles, groups, bodies, owners


def _pairs(old, new):
    return tuple((old[key], slot) for key, slot in new.items() if key in old)


def _indices(slots):
    return tuple(np.asarray(slots).reshape(len(slots), -1).T)


def build(source_model, source, model, target, *, env_ids=None):
    """Select destination environment IDs (default all), validating before copying.

    Replaced boundaries are active IDs added, removed, or assigned a new body.
    Geometry changes are independent of particle and rigid history eligibility.
    """
    old, saved = _frame(source_model, source)
    new, current = _frame(model, target)
    if source.dtype != target.dtype:
        raise ValueError('restore requires matching precision')
    selected = current if env_ids is None else _index(env_ids, 'env_id')
    rows = []
    for key in selected:
        if key not in saved or key not in current:
            raise ValueError(f'unknown env_id: {key}')
        src, dst = saved[key], current[key]
        version = source.particle_version[src]
        if (not 0 <= version < np.iinfo(np.int32).max or source.grid_version[src] != version
                or source.response_version[src] != version):
            raise ValueError('expected committed source version with room to advance')
        particles, groups, bodies, owners = _row(old, source, src)
        points, fibers, rigid, boundaries = _row(new, target, dst)
        same_grid = (old.dimensions.grid_shape == new.dimensions.grid_shape
                     and np.array_equal(source.grid_origin[src], target.grid_origin[dst])
                     and np.array_equal(source.grid_spacing[src], target.grid_spacing[dst]))
        changed = tuple(sorted(identity for identity in owners.keys() | boundaries.keys()
                               if owners.get(identity) != boundaries.get(identity)))
        rows.append(RowPlan(key, src, dst, _pairs(particles, points), _pairs(groups, fibers),
                            _pairs(bodies, rigid), same_grid, changed))
    return tuple(rows)


def restore(source_model, source, model, target, *, env_ids=None):
    """Return independent exchange arrays. Unrelated extensions follow Data.replace."""
    rows = build(source_model, source, model, target, env_ids=env_ids)
    result = {spec.name: getattr(target, spec.name).copy() for spec in mpm_rigid_ports.build(model).state}
    for row in rows:
        src, dst = row.source, row.target
        for pairs, names in ((row.particles, batch.STATE), (row.groups, fiber.HISTORY), (row.bodies, RIGID)):
            if pairs:
                before, after = map(_indices, zip(*pairs, strict=True))
                for name in names:
                    result[name][dst][after] = getattr(source, name)[src][before]
        for name in CLEAR:
            result[name][dst] = 0
        for name in VERSIONS:
            result[name][dst] = source.particle_version[src]
        result['boundary_node'][dst] = -1
        result['contact_version'][dst] = -1
    return target.replace(**result)
