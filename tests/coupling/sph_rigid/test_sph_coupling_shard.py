"""Independent object tables for a settled exchange and its next entry."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.coupling.sph_rigid.sph_coupling_shard import migrate_sph_coupling
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as exchange
from neuron_sim.sph.core import sph_step_state as sph
from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion

LARGE = 2**54 + 1
CONNECTIONS = {17: (81, 3), 22: (81, 4), LARGE: (81, 7), 9: (46, 3)}
LOCAL = {17: (1, 0, 0), 22: (0, 2, 0), LARGE: (0, 0, 3), 9: (-1, 2, 0)}


def topology(env_ids, dtype, moved=False):
    def rows(values, kind=np.int64):
        return np.repeat(np.array(values, dtype=kind)[None], len(env_ids), axis=0)

    samples = [9, LARGE, 17, 22, -1] if moved else [17, 22, -1, LARGE, 9]
    local = rows([LOCAL.get(key, (np.nan,) * 3) for key in samples], dtype)
    local[:, :, 0] += (env_ids % 5)[:, None]
    return dict(env_id=env_ids, body_id=rows([46, 55, 81] if moved else [81, 46, 55]),
                boundary_id=rows(samples), boundary_valid=rows([key != -1 for key in samples], bool),
                wall_id=rows([1, 0, 2, 2, -99] if moved else [0, 0, -99, 1, 2], np.int32),
                wall_body_id=rows([2, 0, 2] if moved else [0, 0, 1], np.int32),
                attachment_id=rows([3, 7, 3, 4, -1] if moved else [3, 4, -1, 7, 3]),
                boundary_mass=rows([4, 3, 1, 2, 0] if moved else [1, 2, 0, 3, 4], dtype), boundary_local=local)


def bind(data):
    names = ('boundary_id', 'body_id', 'boundary_valid', 'wall_id', 'wall_body_id')
    return bind_sph_rigid_ports(12, **{name: data[name] for name in names})


def batch(count=1, dtype=np.float32):
    env_ids = LARGE + np.arange(count, dtype=np.int64)
    source = topology(env_ids, dtype)
    target = topology(env_ids[::-1].copy(), dtype, True)
    index = np.arange(count * 3).reshape(count, 3)
    vector = np.repeat(index[..., None], 3, axis=2).astype(dtype)
    source.update(committed_step=np.full(count, 12), particle_id=LARGE + index, generation=index + 8,
                  next_id=LARGE + index[:, -1] + 1, valid=index >= 0, material_id=index % 2,
                  material_params=vector[..., :2] + 1, mass=vector[..., 0] + 1, temperature=vector[..., 1] + 2,
                  smoothing_length=vector[..., 2] + 3, crossings=vector.astype(np.int64), pos=vector + 4,
                  vel=vector - 5, xpos=vector + 6, velocity=vector + 7,
                  omega=np.broadcast_to(np.array([0, 0, 2], dtype), vector.shape).copy(),
                  xquat=np.tile(np.array([0, 0, 0, 1], dtype), (count, 3, 1)))
    return source, target


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_moving_boundary_and_settled_state(count, dtype):
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as sph_rigid_exchange
    from neuron_sim.sph.core import sph_step_entry

    source, target = batch(count, dtype)
    assert sph_rigid_exchange.BINDING == exchange.BINDING
    assert sph_step_entry.BINDING == sph.BINDING
    for name in (*sph.CACHE, *sph.SCRATCH, *exchange.BINDING.writes, *sph.INPUT):
        source.setdefault(name, np.full(count, np.nan, dtype))
    shard = migrate_sph_coupling(source, target, bind(source))
    state = shard.state
    expected = {(LARGE + row, sample): (LARGE + row, *point)
                for row in range(count) for sample, point in CONNECTIONS.items()}
    assert shard.boundary_to_point == expected
    assert shard.point_to_boundary == {value: key for key, value in expected.items()}
    assert shard.ports.frame == 13
    assert {link.target: link.source for link in shard.ports.next_state} == {
        'next.pos': 'sph.pos', 'next.vel': 'sph.vel', 'next.xpos': 'exchange.xpos',
        'next.xquat': 'exchange.xquat', 'next.velocity': 'exchange.velocity', 'next.omega': 'exchange.omega'}
    assert set(state) == {*target, *sph.STATE, *exchange.STATE, 'committed_step'}
    for name in target:
        np.testing.assert_array_equal(state[name], target[name], strict=True)
        assert not np.shares_memory(state[name], target[name])
    for name in (*sph.STATE, 'committed_step'):
        np.testing.assert_array_equal(state[name], source[name][::-1], strict=True)
        assert not np.shares_memory(state[name], source[name])
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(state[name], source[name][::-1, [1, 2, 0]], strict=True)
        assert not np.shares_memory(state[name], source[name])

    owners = np.full(state['boundary_id'].shape, -1, np.int32)
    for route in shard.ports.routes:
        owners[route.env, route.sample] = route.body
    motion = coupling_point_motion.run(state['xpos'], state['xquat'], np.zeros(3, dtype), state['velocity'],
                                       state['omega'], owners, state['boundary_local'], state['boundary_valid'], True)
    np.testing.assert_array_equal(motion.point_valid, target['boundary_valid'])
    for row in range(count):
        origin = count - 1 - row
        for slot, sample in enumerate((9, LARGE, 17, 22)):
            body = 1 if sample == 9 else 0
            offset, lateral, height = LOCAL[sample]
            arm = np.array([-(offset + (LARGE + origin) % 5), -lateral, height], dtype)
            center = 3 * origin + body + 6
            np.testing.assert_array_equal(motion.point_position[row, slot], center + arm)
            spin = np.array([-2 * arm[1], 2 * arm[0], 0], dtype)
            np.testing.assert_array_equal(motion.point_velocity[row, slot], center + 1 + spin)


def test_independent_body_orders_and_inactive_slots():
    source, target = batch(7)
    target['body_id'][1::2] = [81, 55, 46]
    target['wall_body_id'][1::2] = [0, 2, 0]
    source['boundary_valid'][4, 1] = target['boundary_valid'][2, 3] = False
    shard = migrate_sph_coupling(source, target, bind(source))
    assert (LARGE + 4, 22) not in shard.boundary_to_point
    assert (LARGE + 4, 81, 4) not in shard.point_to_boundary
    assert len(shard.ports.routes) == 27
    for row in range(7):
        order = [0, 2, 1] if row % 2 else [1, 2, 0]
        np.testing.assert_array_equal(shard.state['velocity'][row], source['velocity'][6 - row, order])


def test_tail_shard_and_second_migration():
    source, target = batch(129)
    tail = {name: value[:1] for name, value in target.items()}
    shard = migrate_sph_coupling(source, tail, bind(source))
    assert set(shard.boundary_to_point) == {(LARGE + 128, sample) for sample in CONNECTIONS}
    np.testing.assert_array_equal(shard.state['particle_id'], source['particle_id'][128:])
    with pytest.raises(ValueError, match='committed_step'):
        migrate_sph_coupling(shard.state, tail, shard.ports)


@pytest.mark.parametrize('width', [0, 5])
def test_empty_connections(width):
    source, target = batch(7)
    for data in (source, target):
        for name in ('boundary_id', 'boundary_valid', 'wall_id', 'boundary_mass', 'boundary_local', 'attachment_id'):
            data[name] = data[name][:, :width]
        data['boundary_valid'][:] = False
        data['wall_body_id'] = data['wall_body_id'][:, :0]
    shard = migrate_sph_coupling(source, target, bind(source))
    assert shard.boundary_to_point == shard.point_to_boundary == {}
    assert shard.ports.routes == ()
    np.testing.assert_array_equal(shard.state['velocity'], source['velocity'][::-1, [1, 2, 0]])


@pytest.mark.parametrize(('field', 'slot', 'value'), [
    ('attachment_id', 2, 8), ('attachment_id', 2, 4), ('boundary_local', 1, 9), ('boundary_mass', 0, 1),
    ('wall_body_id', 0, 1), ('boundary_valid', 0, False), ('body_id', 1, 77), ('boundary_id', 2, 99),
])
def test_attachment_mismatch(field, slot, value):
    source, target = batch(7)
    target[field][3, slot] = value
    with pytest.raises(ValueError, match='attachment|body identity'):
        migrate_sph_coupling(source, target, bind(source))


@pytest.mark.parametrize('phase', ['reaction', 'next_state'])
@pytest.mark.parametrize('same_target', [True, False])
def test_duplicate_settlement_source(phase, same_target):
    source, target = batch()
    ports = bind(source)
    links = getattr(ports, phase)
    invalid = (*links, links[-1]) if same_target else (*links[:-1], replace(links[-1], source=links[-2].source))
    with pytest.raises(ValueError, match='duplicate commit|invalid .* binding'):
        migrate_sph_coupling(source, target, replace(ports, **{phase: invalid}))


@pytest.mark.parametrize('side', ['source', 'target', 'unknown'])
def test_environment_ownership(side):
    source, target = batch(7)
    data = source if side == 'source' else target
    data['env_id'][0] = 44 if side == 'unknown' else data['env_id'][1]
    with pytest.raises(ValueError, match='env_id|missing source'):
        migrate_sph_coupling(source, target, bind(source))
