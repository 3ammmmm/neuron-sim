"""Independent object identities and entry geometry for static wall wiring."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.coupling.sph_rigid.sph_wall_binding import Attachment, bind_sph_wall
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.reference import run

BIG = 2**54 + 3


def scene(count=1):
    def batch(values, dtype=np.int64):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    attachments = []
    for env in range(count):
        attachments.extend((Attachment(env, 12, 40, 2, (0, .25, 0)),
                            Attachment(env, 13, 70, 2, (0, 0, .25)),
                            Attachment(env, BIG, 40, 1, (.25, 0, 0)),
                            Attachment(env, 11, 80, 1, (0, -.25, 0))))
    return dict(attachments=attachments, particle_id=batch([4, 6, 3, 5, -1]), valid=batch([1, 1, 1, 1, 0], bool),
                boundary_id=batch([BIG, 11, 12, 13, -1]), boundary_valid=batch([1, 1, 1, 1, 0], bool),
                body_id=batch([70, 80, 40]), fixed=batch([0, 1, 0], bool), wall_id=batch([1, 2, 1, 0, -99]),
                wall_body_id=batch([0, 2, 1, -1]), pair=batch([[2, 0], [0, 1], [3, 2], [1, 3], [-4, 99]]),
                pair_valid=batch([1, 1, 1, 1, 0], bool))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reorder', [False, True])
def test_exchange_by_identity(dtype, reorder):
    data = scene()
    if reorder:
        for name in ('particle_id', 'valid'):
            data[name] = data[name][:, ::-1]
        for name in ('boundary_id', 'boundary_valid', 'wall_id'):
            data[name] = data[name][:, [2, 3, 0, 1, 4]]
        data['pair'][0, :4] = [[2, 2], [4, 3], [1, 0], [3, 1]]
    binding = bind_sph_wall(7, dtype=dtype, **data)
    assert binding.ports.frame == 7
    assert {point.route.boundary_id: (point.route.body_id, point.point_id, point.fixed)
            for point in binding.points} == {BIG: (40, 1, False), 11: (80, 1, True),
                                            12: (40, 2, False), 13: (70, 2, False)}
    assert binding.boundary_local.dtype == dtype
    positions = np.array([[[0, 0, 0], [0, 0, 0], [0, .25, 0], [-.25, 0, 0], [0, 0, 0]]], dtype)
    ones = np.ones((1, 5), dtype)
    xpos = np.array([[[0, 0, .25], [0, -.25, 0], [0, 0, 0]]], dtype)
    velocity = np.array([[[0, 1, 0], [0, 0, 0], [1, 0, 0]]], dtype)
    result = run(**binding.exchange_inputs(), pos=positions[:, ::-1] if reorder else positions,
                 vel=np.zeros_like(positions), mass=ones, fluid_density=ones, boundary_mass=ones, xpos=xpos,
                 xquat=np.array([[[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]]], dtype), velocity=velocity,
                 omega=np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 2]]], dtype), body_mass=1,
                 inertia=np.eye(3, dtype=dtype), smoothing_length=1, reference_density=1,
                 pressure_coefficient=2, viscosity=0, dt=.01)
    samples = [2, 3, 0, 1] if reorder else [0, 1, 2, 3]
    np.testing.assert_array_equal(result.boundary_pos[0, samples],
                                  [[-.25, 0, 0], [0, -.5, 0], [0, -.25, 0], [0, 0, .5]])
    np.testing.assert_array_equal(result.boundary_vel[0, samples], [[1, -.5, 0], [0, 0, 0], [1.5, 0, 0], [0, 1, 0]])
    force = result.force[0, ::-1] if reorder else result.force[0]
    assert np.all(np.linalg.norm(force[:4], axis=1) > 0)
    np.testing.assert_array_equal(result.reaction[0, samples], -force[[2, 0, 3, 1]])
    np.testing.assert_array_equal(result.body_force[0], [-force[1], -force[0], -force[2] - force[3]])
    torque = .25 * (force[2, 1] - force[3, 0])
    assert torque != 0
    np.testing.assert_array_equal(result.body_torque[0], [[0, 0, 0], [0, 0, 0], [0, 0, torque]])
    np.testing.assert_array_equal(result.xpos[0, 1], xpos[0, 1])
    np.testing.assert_array_equal(result.velocity[0, 1], velocity[0, 1])


def test_environment_local_snapshot():
    data = scene(129)
    data['body_id'][1::2] = [40, 80, 70]
    data['wall_body_id'][1::2] = [2, 0, 1, -1]
    data['attachments'][-2] = replace(data['attachments'][-2], local=(2, 3, 4))
    data['pair'][0, 1] = [2, 0]
    binding = bind_sph_wall(0, **data)
    assert [point.route.body for point in binding.points[::4]] == [2, 0] * 64 + [2]
    np.testing.assert_array_equal(binding.boundary_local[-1, 0], [2, 3, 4])
    np.testing.assert_array_equal(binding.boundary_local[0, 0], [.25, 0, 0])
    data['pair'][:] = -1
    data['particle_id'][:] = -1
    np.testing.assert_array_equal(binding.pair[0, :2], [[2, 0], [2, 0]])
    assert binding.particle_id[0, 0] == 4
    assert all(not array.flags.writeable for array in binding.exchange_inputs().values())


@pytest.mark.parametrize('size', [0, 5])
def test_empty_mapping(size):
    data = scene(7)
    data['attachments'] = []
    data['boundary_valid'][:] = False
    data['pair_valid'][:] = False
    for name in ('boundary_valid', 'boundary_id', 'wall_id'):
        data[name] = data[name][:, :size]
    for name in ('body_id', 'wall_body_id', 'fixed'):
        data[name] = data[name][:, :0]
    binding = bind_sph_wall(0, **data)
    assert binding.points == binding.ports.routes == ()
    assert binding.boundary_local.shape == (7, size, 3)
    assert not binding.boundary_local.any()


@pytest.mark.parametrize(('name', 'value'), [('particle_id', 6), ('particle_id', BIG), ('particle_id', -1),
                                            ('boundary_id', 11), ('body_id', 80), ('wall_id', 2),
                                            ('wall_id', -1), ('wall_body_id', 3), ('wall_body_id', 1),
                                            ('pair', [-1, 1]), ('pair', [2, 5]), ('pair', [4, 1]),
                                            ('pair', [0, 4])])
def test_invalid_live_slot(name, value):
    data = scene(7)
    data[name][-1, 0] = value
    with pytest.raises(ValueError):
        bind_sph_wall(0, **data)


@pytest.mark.parametrize('change', [dict(boundary_id=BIG), dict(point_id=1), dict(point_id=-1),
                                    dict(body_id=70, point_id=5), dict(local=(1, 2)), dict(local=(1, np.nan, 0)),
                                    dict(local=(0, 1e50, 1)), dict(env=2)])
def test_invalid_attachment(change):
    data = scene()
    data['attachments'][0] = replace(data['attachments'][0], **change)
    with pytest.raises(ValueError):
        bind_sph_wall(0, dtype=np.float32, **data)


@pytest.mark.parametrize('extra', [True, False])
def test_exact_attachment_set(extra):
    data = scene()
    if extra:
        data['attachments'].append(Attachment(0, 22, 40, 9, (0, 0, 0)))
    else:
        data['attachments'].pop()
    with pytest.raises(ValueError):
        bind_sph_wall(0, **data)


@pytest.mark.parametrize('name', ['valid', 'fixed', 'pair_valid', 'particle_id', 'boundary_valid', 'pair'])
def test_wrong_column_type(name):
    data = scene()
    data[name] = data[name].astype(float)
    with pytest.raises(ValueError):
        bind_sph_wall(0, **data)


@pytest.mark.parametrize('name', ['valid', 'fixed', 'pair_valid', 'particle_id', 'boundary_valid', 'pair'])
def test_mismatched_slot_count(name):
    data = scene(7)
    data[name] = data[name][:, :-1]
    with pytest.raises(ValueError):
        bind_sph_wall(0, **data)
