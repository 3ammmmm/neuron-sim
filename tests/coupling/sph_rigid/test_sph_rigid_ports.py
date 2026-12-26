"""Object tables and port expectations independent of the host resolver.
"""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.coupling.sph_rigid.sph_rigid_ports import _RIGID_READS, Route, bind_sph_rigid_ports
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as exchange
from neuron_sim.sph.core import sph_step_state as sph
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.reference import run

LARGE = 2**54 + 7


def objects(count=1):
    def rows(values, dtype=np.int64):
        return np.tile(np.array(values, dtype=dtype), (count, 1))

    return dict(boundary_id=rows([73, 4, LARGE, 19, -1]), body_id=rows([LARGE + 1, 42, 901]),
                boundary_valid=rows([1, 1, 1, 1, 0], bool), wall_id=rows([2, 0, 1, 2, -777], np.int32),
                wall_body_id=rows([2, 0, 2, -1], np.int32))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_independent_object_table(count):
    data = objects(count)
    data['wall_body_id'][1::2, 2] = 1
    ports = bind_sph_rigid_ports(8, **data)
    expected = []
    for env in range(count):
        owner, slot = (42, 1) if env % 2 else (901, 2)
        expected.extend([Route(env, 73, owner, 0, 2, slot), Route(env, 4, 901, 1, 0, 2),
                         Route(env, LARGE, LARGE + 1, 2, 1, 0), Route(env, 19, owner, 3, 2, slot)])
    assert ports.routes == tuple(expected)
    ports.check(bind_sph_rigid_ports(8, **data))


def test_slot_changes_rebind_both_directions():
    data = objects()
    old = bind_sph_rigid_ports(5, **data)
    data['body_id'][:] = [901, 42, LARGE + 1]
    data['boundary_id'][:] = [4, 19, LARGE, 73, -1]
    data['wall_id'][:] = [1, 0, 2, 0, -1]
    data['wall_body_id'][:] = [0, 0, 2, -1]
    new = bind_sph_rigid_ports(6, **data)
    assert new.routes == (Route(0, 4, 901, 0, 1, 0), Route(0, 19, 901, 1, 0, 0),
                          Route(0, LARGE, LARGE + 1, 2, 2, 2), Route(0, 73, 901, 3, 0, 0))
    assert old.routes[0] == Route(0, 73, 901, 0, 2, 2)
    with pytest.raises(ValueError, match='correspondence'):
        new.check(replace(new, routes=old.routes))


@pytest.mark.parametrize('size', [0, 5])
def test_no_live_boundary_ignores_poison(size):
    data = objects(7)
    for name in ('boundary_id', 'boundary_valid', 'wall_id'):
        data[name] = data[name][:, :size]
    data['boundary_valid'][:] = False
    data['wall_body_id'] = data['wall_body_id'][:, :0]
    data['body_id'] = data['body_id'][:, :0]
    ports = bind_sph_rigid_ports(0, **data)
    assert ports.routes == ()
    assert len(ports.next_state) == 6


def test_activation_rechecks_owner():
    data = objects()
    data['boundary_valid'][0, 0] = False
    data['boundary_id'][0, 0] = 4
    assert [row.boundary_id for row in bind_sph_rigid_ports(2, **data).routes] == [4, LARGE, 19]
    data['boundary_valid'][0, 0] = True
    with pytest.raises(ValueError, match='identity'):
        bind_sph_rigid_ports(3, **data)


@pytest.mark.parametrize(('name', 'value'), [('wall_id', -1), ('wall_id', 4), ('wall_body_id', -1),
                                           ('wall_body_id', 3), ('boundary_id', -2), ('body_id', 42)])
def test_bad_live_reference(name, value):
    data = objects(7)
    data[name][-1, 0] = value
    with pytest.raises(ValueError, match='range|identity'):
        bind_sph_rigid_ports(1, **data)


@pytest.mark.parametrize('name', ['boundary_id', 'body_id', 'boundary_valid', 'wall_id', 'wall_body_id'])
def test_wrong_dtype(name):
    data = objects()
    data[name] = data[name].astype(float)
    with pytest.raises(ValueError, match=name):
        bind_sph_rigid_ports(1, **data)


def test_no_environment_broadcast():
    data = objects(7)
    data['body_id'] = data['body_id'][:1]
    with pytest.raises(ValueError, match='body_id'):
        bind_sph_rigid_ports(1, **data)


def mapping(links):
    assert len({link.target for link in links}) == len(links)
    return {link.target: link.source for link in links}


@pytest.mark.simulator
def test_real_declarations_and_inputs():
    from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as sph_rigid_exchange
    from neuron_sim.sph.core import sph_step_entry

    ports = bind_sph_rigid_ports(9, **objects())
    assert _RIGID_READS == maximal_free_motion.BINDING.reads
    assert sph_step_entry.BINDING == sph.BINDING
    assert sph_rigid_exchange.BINDING == exchange.BINDING
    inputs = ports.current + ports.response
    expected = {name: 'sph.' + name for name in ('pos', 'vel', 'mass', 'valid', 'boundary_mass',
                                                'boundary_valid', 'wall_id', 'dt')}
    expected.update({name: 'rigid.' + name for name in ('xpos', 'xquat', 'velocity', 'omega', 'fixed', 'kinematic')})
    expected.update(body_mass='rigid.mass', inertia='rigid.body_inertia', fluid_density='sph.density',
                    boundary_local='boundary.boundary_local', wall_body_id='boundary.wall_body_id',
                    pair='sph.boundary_pair', pair_valid='sph.boundary_pair_valid', smoothing_length='sph.support',
                    reference_density='sph.material_params', pressure_coefficient='sph.material_params',
                    viscosity='model.viscosity')
    assert expected.keys() == set(exchange.BINDING.reads)
    actual = {link.target.split('.')[1]: link.source for link in inputs if link.target.startswith('exchange.')}
    assert actual == expected
    assert {link.target: link.channel for link in inputs if link.channel is not None} == {
        'exchange.reference_density': 0, 'exchange.pressure_coefficient': 1}
    assert mapping([link for link in ports.current if not link.target.startswith('exchange.')]) == {
        'sph.wall_center': 'rigid.xpos', 'sph.wall_vel': 'rigid.velocity', 'sph.wall_omega': 'rigid.omega',
        'sph.boundary_pos': 'exchange.boundary_pos', 'sample.boundary_vel': 'exchange.boundary_vel'}
    for link in (*inputs, *ports.reaction, *ports.next_state):
        assert link.frame == 9
        segment, field = link.source.split('.')
        if segment == 'rigid':
            assert field in maximal_free_motion.BINDING.reads
        if segment == 'exchange':
            assert field in exchange.BINDING.writes
        if segment == 'sph':
            assert field in (sph.BINDING.reads if link in ports.current else sph.BINDING.writes)


def test_response_axes_and_commit_ownership():
    ports = bind_sph_rigid_ports(0, **objects())
    assert mapping(ports.response) == {
        'exchange.fluid_density': 'sph.density', 'particle.density_increment': 'sph.density_increment',
        'particle.boundary_density': 'sph.boundary_density', 'particle.boundary_pressure': 'sph.boundary_pressure',
        'particle.boundary_pressure_force': 'sph.boundary_pressure_force',
        'particle.boundary_viscous_force': 'sph.boundary_viscous_force'}
    assert mapping(ports.reaction) == {
        'wall.reaction': 'sph.reaction', 'wall.torque': 'sph.torque', 'sample.reaction': 'exchange.reaction',
        'rigid.force': 'exchange.body_force', 'rigid.torque': 'exchange.body_torque'}
    assert mapping(ports.next_state) == {
        'next.pos': 'sph.pos', 'next.vel': 'sph.vel', 'next.xpos': 'exchange.xpos',
        'next.xquat': 'exchange.xquat', 'next.velocity': 'exchange.velocity', 'next.omega': 'exchange.omega'}
    assert {link.target[5:] for link in ports.next_state} == set(exchange.STATE)


def test_stale_velocity_only():
    ports = bind_sph_rigid_ports(7, **objects())
    old = bind_sph_rigid_ports(6, **objects())
    links = tuple(previous if link.target == 'sph.wall_vel' else link
                  for previous, link in zip(old.current, ports.current, strict=True))
    with pytest.raises(ValueError, match='current'):
        ports.check(replace(ports, current=links))


def test_misdirected_reaction():
    ports = bind_sph_rigid_ports(7, **objects())
    wrong = replace(ports.routes[0], body_id=42, body=1)
    with pytest.raises(ValueError, match='correspondence'):
        ports.check(replace(ports, routes=(wrong, *ports.routes[1:])))
    links = tuple(replace(link, source='sph.reaction') if link.target == 'rigid.force' else link
                  for link in ports.reaction)
    with pytest.raises(ValueError, match='reaction'):
        ports.check(replace(ports, reaction=links))


@pytest.mark.parametrize('phase', ['reaction', 'next_state'])
def test_duplicate_commit(phase):
    ports = bind_sph_rigid_ports(7, **objects())
    links = getattr(ports, phase)
    with pytest.raises(ValueError, match='duplicate commit'):
        ports.check(replace(ports, **{phase: (*links, links[-1])}))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exchange_consumes_bound_entry(dtype):
    data = objects()
    ports = bind_sph_rigid_ports(2, **data)
    fluid = dict(pos=np.zeros((1, 1, 3)), vel=np.zeros((1, 1, 3)), valid=[[True]], mass=[[1]],
                 material_params=[[[1., 0.]]], support=1., dt=.125, density=[[1.]], boundary_mass=[[1.] * 5],
                 boundary_pair=[[[0, 0]]], boundary_pair_valid=[[True]], wall_id=data['wall_id'],
                 boundary_valid=data['boundary_valid'])
    rigid = dict(xpos=[[[0, .25, 0]] * 3], xquat=[[[1., 0, 0, 0]] * 3], velocity=[[[1., 0, 0], [2, 0, 0], [4, 0, 0]]],
                 omega=np.zeros((1, 3, 3)), mass=[[1.] * 3], body_inertia=np.tile(np.eye(3), (1, 3, 1, 1)),
                 fixed=[[False] * 3], kinematic=[[True] * 3])
    boundary = dict(wall_body_id=data['wall_body_id'], boundary_local=np.zeros((1, 5, 3)))
    sources = dict(sph=fluid, rigid=rigid, boundary=boundary, model=dict(viscosity=.25))
    inputs = {}
    for link in (*ports.current, *ports.response):
        if link.target.startswith('exchange.'):
            segment, name = link.source.split('.')
            value = np.asarray(sources[segment][name])
            if value.dtype.kind == 'f':
                value = value.astype(dtype)
            inputs[link.target.split('.')[1]] = value if link.channel is None else value[..., link.channel]
    result = run(**inputs)
    assert result.boundary_vel.dtype == dtype
    np.testing.assert_array_equal(result.boundary_vel[0, :, 0], [4, 4, 1, 4, 0])
    assert result.reaction[0, 0, 0] < 0
    np.testing.assert_array_equal(result.body_force[0, 2], result.reaction[0, 0])
    np.testing.assert_array_equal(result.body_force[0, :2], 0)
