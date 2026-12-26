"""Gather a committed SPH/free-body snapshot without replaying the exchange."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import Ports, bind_sph_rigid_ports
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as exchange
from neuron_sim.sph.core import sph_step_state as sph

OPERATOR = Operator(
    name="sph_coupling_shard",
    summary="Gather selected environments of a settled SPH/free-body exchange into a new shard with rebound ports.",
    reference=(),
    kernel=(),
    static=(),
    host=("CouplingShard", "migrate_sph_coupling"),
    device_entry=None,
    status="reference",
    internal=False,
)

_ROUTING = ('boundary_id', 'body_id', 'boundary_valid', 'wall_id', 'wall_body_id')
_TOPOLOGY = (*_ROUTING, 'env_id', 'attachment_id', 'boundary_local', 'boundary_mass')
_MOTION = tuple(name for name in exchange.STATE if name not in sph.STATE)


@dataclass(frozen=True)
class CouplingShard:
    """Stable keys use global env_id; ports use destination-local rows and slots."""

    state: dict[str, np.ndarray]
    ports: Ports
    boundary_to_point: dict[tuple[int, int], tuple[int, int, int]]
    point_to_boundary: dict[tuple[int, int, int], tuple[int, int]]


def _bind(frame, data, dtype):
    ports = bind_sph_rigid_ports(frame, **{name: data[name] for name in _ROUTING})
    valid = data['boundary_valid']
    ids = data['env_id']
    if (ids.shape != (len(valid),) or ids.dtype.kind not in 'iu' or (ids < 0).any()
            or np.unique(ids).size != len(ids)):
        raise ValueError('invalid or duplicate env_id')
    points = data['attachment_id']
    if points.shape != valid.shape or points.dtype.kind not in 'iu' or (points[valid] < 0).any():
        raise ValueError('invalid attachment_id')
    for name, tail in (('boundary_local', (3,)), ('boundary_mass', ())):
        value = data[name]
        if value.shape != valid.shape + tail or value.dtype != dtype or not np.isfinite(value[valid]).all():
            raise ValueError(f'invalid {name}')
    forward, reverse, slots = {}, {}, {}
    for route in ports.routes:
        env = int(ids[route.env])
        slot = route.env, route.sample
        boundary = env, route.boundary_id
        point = env, route.body_id, int(points[slot])
        if point in reverse:
            raise ValueError('duplicate attachment point')
        forward[boundary] = point
        reverse[point] = boundary
        slots[boundary] = slot
    return ports, forward, reverse, slots


def migrate_sph_coupling(source, target, ports: Ports) -> CouplingShard:
    """Gather selected live rows from one settled frame into a new shard.

    source holds the committed sph.STATE and exchange rigid motion, plus
    committed_step (last consumed ports.frame per row). Both mappings supply
    topology; attachment_id is stable within a body. Fluid slots move intact.
    Supply fresh boundary pairs and rebuild world samples, wall motion and
    search caches before the next step. Loads are never history.
    """
    dtype = source['pos'].dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 state')
    canonical, previous, _, old_slots = _bind(ports.frame, source, dtype)
    canonical.check(ports)
    committed = source['committed_step']
    if (committed.shape != source['env_id'].shape or committed.dtype.kind not in 'iu'
            or not np.all(committed == canonical.frame)):
        raise ValueError('unsettled or stale committed_step')
    upcoming, forward, reverse, slots = _bind(canonical.frame + 1, target, dtype)
    lookup = {int(identity): row for row, identity in enumerate(source['env_id'])}
    selected_ids = set(map(int, target['env_id']))
    if not selected_ids <= lookup.keys():
        raise ValueError('missing source environment')
    rows = np.array([lookup[int(identity)] for identity in target['env_id']], dtype=np.intp)
    if forward != {key: point for key, point in previous.items() if key[0] in selected_ids}:
        raise ValueError('boundary attachment mismatch')
    for key, slot in slots.items():
        for name in ('boundary_local', 'boundary_mass'):
            if not np.array_equal(source[name][old_slots[key]], target[name][slot]):
                raise ValueError(f'attachment mismatch: {name}')

    bodies = np.empty(target['body_id'].shape, dtype=np.intp)
    for row, origin in enumerate(rows):
        old = {int(identity): slot for slot, identity in enumerate(source['body_id'][origin])}
        current = list(map(int, target['body_id'][row]))
        if old.keys() != set(current):
            raise ValueError('body identity mismatch')
        bodies[row] = [old[identity] for identity in current]

    state = {name: target[name].copy() for name in _TOPOLOGY}
    state['committed_step'] = committed[rows]
    for name in sph.STATE:
        value = source[name]
        if value.shape[:1] != committed.shape:
            raise ValueError(f'invalid environment axis: {name}')
        state[name] = value[rows]
    for name in _MOTION:
        value = source[name]
        width = 4 if name == 'xquat' else 3
        if value.shape != source['body_id'].shape + (width,) or value.dtype != dtype:
            raise ValueError(f'invalid rigid state: {name}')
        state[name] = value[rows[:, None], bodies]
    return CouplingShard(state, upcoming, forward, reverse)
