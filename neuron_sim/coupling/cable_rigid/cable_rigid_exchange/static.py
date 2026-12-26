"""Current cable snapshot, endpoint connections and one-step exchange ledger."""

from collections import namedtuple

import numpy as np

from neuron_sim.types import Binding, make_data_class

STAGES = ()
BINDING = Binding(
    'cable_rigid_exchange',
    ('cable_id', 'reverse', 'node_id', 'arc', 'position', 'velocity', 'connection_id', 'target_cable',
     'target_node', 'coordinate', 'body_id', 'anchor', 'rest_length', 'stiffness', 'damping',
     'xpos', 'xquat', 'body_velocity', 'omega', 'dt', 'frame', 'arc_frame', 'committed',
     'history_id', 'history_impulse'),
    ('active', 'cable_slot', 'left', 'right', 'fraction', 'material', 'point', 'point_velocity',
     'anchor_position', 'anchor_velocity', 'tension', 'point_force', 'node_force', 'body_force',
     'body_torque', 'node_impulse', 'body_impulse', 'angular_impulse', 'committed', 'history_id',
     'history_impulse'),
)
Exchange = namedtuple('Exchange', BINDING.writes)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))
_INT = {'cable_id', 'node_id', 'connection_id', 'target_cable', 'target_node', 'body_id', 'frame',
        'arc_frame', 'committed', 'history_id', 'left', 'right', 'cable_slot'}


def _shapes(cables, nodes, links, bodies):
    grid = (cables, nodes)
    return ((cables,), (cables,), grid, grid, (*grid, 3), (*grid, 3), *((links,),) * 5, (links, 3),
            *((links,),) * 3, (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3), (), (), (), (),
            (links,), (links, 3))


def _validate_ids(rows):
    for row in rows:
        live = row[row >= 0]
        if (row < -1).any() or len(set(live)) != len(live):
            raise ValueError('duplicate or invalid identity')


def pack(cable_id, reverse, node_id, arc, position, velocity, connection_id, target_cable, target_node,
         coordinate, body_id, anchor, rest_length, stiffness, damping, xpos, xquat, body_velocity, omega,
         dt, frame, arc_frame, committed, history_id, history_impulse):
    """Validate the snapshot without choosing a cable, interval or history slot."""
    values = locals().copy()
    count, cables, nodes = arc.shape
    links, bodies = connection_id.shape[1], xpos.shape[1]
    values['dt'] = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    for name, shape in zip(BINDING.reads, _shapes(cables, nodes, links, bodies), strict=True):
        array = values[name]
        if array.shape != (count, *shape):
            raise ValueError(f'invalid shape for {name}')
        if name in _INT:
            if array.dtype.kind != 'i' or (array < -2147483648).any() or (array > 2147483647).any():
                raise ValueError(f'expected signed int32 range for {name}')
        elif array.dtype != (np.bool_ if name == 'reverse' else np.float32):
            raise ValueError(f'invalid dtype for {name}')
    if (frame != arc_frame).any() or (frame <= committed).any() or (frame < 0).any():
        raise ValueError('stale interval or already committed frame')
    for rows in (cable_id, node_id.reshape(count * cables, nodes), connection_id, history_id):
        _validate_ids(rows)
    for env, row in enumerate(cable_id):
        for slot, identity in enumerate(row):
            grid = arc[env, slot, node_id[env, slot] >= 0]
            if reverse[env, slot]:
                grid = grid[::-1]
            if (identity < 0 and grid.size) or not np.isfinite(grid).all() or (grid[1:] <= grid[:-1]).any():
                raise ValueError('invalid material interval')
    enabled = connection_id >= 0
    if (enabled & ((body_id < 0) | (body_id >= bodies) | (target_cable < 0) | (target_node < -1))).any():
        raise ValueError('invalid connection target')
    if not np.isfinite(coordinate[enabled & (target_node == -1)]).all():
        raise ValueError('invalid coordinate')
    if not np.isfinite(values['dt']).all() or (values['dt'] <= 0).any():
        raise ValueError('invalid step')
    for name in BINDING.writes:
        if name in values:
            continue
        template = coordinate
        if name in ('point', 'point_velocity', 'anchor_position', 'anchor_velocity', 'point_force'):
            template = anchor
        elif name in ('node_force', 'node_impulse'):
            template = position
        elif name in ('body_force', 'body_torque', 'body_impulse', 'angular_impulse'):
            template = xpos
        dtype = np.bool_ if name == 'active' else np.int64 if name in _INT else np.float32
        values[name] = np.empty_like(template, dtype=dtype)
    return _Data(count, arc.dtype, **values)


def unpack(data):
    return Exchange(*(getattr(data, name) for name in BINDING.writes))
