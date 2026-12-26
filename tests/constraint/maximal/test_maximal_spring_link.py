"""Independent energy gradients, point kinematics and rigid-body integration.

Compare all physical ports, including the two response masks.

Run the lowered trn2 program, never the Python simulator, for level two.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_spring_link.reference import run
from neuron_sim.constraint.maximal.maximal_spring_link import reference as numpy_ref
from tests.support.chip_probe import resources
from tests.support import compiled as compiled_support


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual - expected) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    assert np.max(ratio) <= 1, np.max(ratio)


def _pair(dtype):
    xpos = np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    return dict(xpos=xpos, xquat=np.array([[[1, 0, 0, 0]] * 2], dtype=dtype),
                velocity=np.zeros_like(xpos), omega=np.zeros_like(xpos), mass=np.array([2, 4], dtype=dtype),
                inertia=np.eye(3, dtype=dtype), body_id=[[0, 1]], local_anchor=np.zeros((1, 2, 3), dtype=dtype),
                rest_length=1, stiffness=4, damping=2, dt=0.125)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rest,rate,unilateral,load', [
    (1, 1, False, 6), (3, 0, False, -4), (3, 4, True, 0), (1, -3, True, 0),
    (1, -1, True, 2), (1, -3, False, -2), (2, 0, False, 0), (2, 1, True, 2),
])
def test_axial_law(dtype, rest, rate, unilateral, load):
    data = _pair(dtype)
    data.update(rest_length=rest, tension_only=unilateral)
    data['velocity'][0, 1] = [rate, 5, -2]
    result = run(**data)
    np.testing.assert_array_equal(result.speed, rate)
    np.testing.assert_array_equal(result.tension, load)
    np.testing.assert_array_equal(result.force[0], [[load, 0, 0], [-load, 0, 0]])
    np.testing.assert_array_equal(result.torque, 0)
    np.testing.assert_array_equal(result.velocity[0], [[load / 16, 0, 0], [rate - load / 32, 5, -2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_damping(dtype):
    data = _pair(dtype)
    data.update(stiffness=0)
    data['local_anchor'][:] = [0, 1, 0]
    data['omega'][0, :, 2] = [2, -1]
    result = run(**data)
    np.testing.assert_array_equal(result.point_velocity[0, 0], [[-2, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(result.tension, 6)
    np.testing.assert_array_equal(result.torque[0], [[0, 0, -6], [0, 0, 6]])
    np.testing.assert_array_equal(result.omega[0, :, 2], [1.25, -0.25])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rigid_motion(dtype):
    data = _pair(dtype)
    data['local_anchor'][:] = [[0, 1, 0], [1, 1, 0]]
    data['omega'][:] = [0, 0, 2]
    data['velocity'][:] = [[1, 1, 1], [1, 5, 1]]
    data.update(rest_length=3)
    result = run(**data)
    np.testing.assert_array_equal(result.speed, 0)
    np.testing.assert_array_equal(result.force, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['world_first', 'world_last', 'fixed', 'massless'])
def test_prescribed_end(dtype, mode):
    data = _pair(dtype)
    data['velocity'][0, 0, 0] = 1
    data['omega'][0, 0, 2] = 2
    data['local_anchor'][:] = [0, 1, 0]
    if mode.startswith('world'):
        data.update(body_id=[[-1, 1] if mode == 'world_first' else [1, -1]])
        data['xpos'][0, 0] = [7, 8, 9]
        data.update(fixed=[True, False])
    elif mode == 'fixed':
        data.update(fixed=[True, False])
    else:
        data['mass'][0] = 0
    result = run(**data)
    for name in ('xpos', 'xquat', 'omega', 'velocity'):
        np.testing.assert_array_equal(getattr(result, name)[:, 0], data[name][:, 0])
    world = mode.startswith('world')
    load = 4 if world else 6
    np.testing.assert_array_equal(result.force[0, 1], [-load, 0, 0])
    np.testing.assert_array_equal(result.torque[0, 1], [0, 0, load])
    np.testing.assert_array_equal(result.force[0, 0], [0 if world else load, 0, 0])
    if world:
        end = int(mode == 'world_last')
        np.testing.assert_array_equal(result.anchors[0, 0, end], [0, 1, 0])
        np.testing.assert_array_equal(result.point_velocity[0, 0, end], 0)
        np.testing.assert_array_equal(result.endpoint_torque[0, 0, end], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['coincident', 'disabled', 'empty'])
def test_no_load(dtype, mode):
    data = _pair(dtype)
    data['velocity'][0, 1] = [3, 1, 0]
    if mode == 'coincident':
        data['local_anchor'][0, 0, 0] = 2
    elif mode == 'disabled':
        data.update(valid=False)
    else:
        data.update(body_id=np.empty((0, 2), int))
    with np.errstate(all='raise'):
        result = run(**data)
    for field in (result.tension, result.force, result.torque, result.endpoint_force, result.endpoint_torque):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.xpos, data['xpos'] + data['dt'] * data['velocity'])
    if mode != 'empty':
        np.testing.assert_array_equal(result.speed, 0 if mode == 'coincident' else 3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_links_at_equal_velocity(dtype):
    data = _pair(dtype)
    data['velocity'][:] = [1, -3, 2]
    data.update(body_id=[[0, 1], [1, 0], [0, 1], [1, 0]], rest_length=[1, 3, 3, 0],
                stiffness=[3, 2, 4, 8], tension_only=[True, False, True, False],
                valid=[True, True, True, False])
    result = run(**data)
    np.testing.assert_array_equal(result.speed, 0)
    np.testing.assert_array_equal(result.tension, [[3, -2, 0, 0]])
    np.testing.assert_array_equal(result.force[0], [[1, 0, 0], [-1, 0, 0]])


def _gradient(anchors, stiffness, rest):
    step = 1e-20
    gradient = np.empty_like(anchors)
    for end, axis in np.ndindex(2, 3):
        trial = anchors.astype(complex)
        trial[..., end, axis] += 1j * step
        separation = trial[..., 1, :] - trial[..., 0, :]
        distance = np.sqrt(np.sum(separation ** 2, axis=-1))
        energy = 0.5 * stiffness * (distance - rest) ** 2
        gradient[..., end, axis] = energy.imag / step
    return gradient


def _verify_step(data, result):
    inputs = {name: value.astype(np.float64) for name, value in data.items()}
    ids = data['body_id']
    position, quat = inputs['xpos'], inputs['xquat']
    velocity, omega = inputs['velocity'], inputs['omega']
    rotation = np.empty(position.shape + (3,))
    for index in np.ndindex(position.shape[:2]):
        mujoco.mju_quat2Mat(rotation[index].ravel(), quat[index])
    arms = np.einsum('elbij,elbj->elbi', rotation[:, ids], inputs['local_anchor'])
    anchors = position[:, ids] + arms
    points = velocity[:, ids] + np.cross(omega[:, ids], arms)
    delta = anchors[:, :, 1] - anchors[:, :, 0]
    length = np.linalg.norm(delta, axis=-1)
    relative = points[:, :, 1] - points[:, :, 0]
    speed = np.einsum('eli,eli->el', relative, delta) / length
    elastic = -_gradient(anchors, inputs['stiffness'], inputs['rest_length'])
    damping = inputs['damping'] * speed
    drag = (damping / length)[..., None] * delta
    loads = elastic + np.stack([drag, -drag], axis=2)
    moments = np.cross(arms, loads)
    stretch = inputs['stiffness'] * (length - inputs['rest_length'])
    _check(result.anchors, anchors)
    _check(result.point_velocity, points)
    _check(result.length, length)
    _check(result.speed, speed)
    _check(result.tension, stretch + damping, abs(stretch) + abs(damping))
    _check(result.endpoint_force, loads)
    _check(result.endpoint_torque, moments)
    incidence = np.eye(position.shape[1])[ids]
    force, torque = (np.einsum('elbq,lbn->enq', field, incidence) for field in (loads, moments))
    _check(result.force, force, np.einsum('elbq,lbn->enq', abs(loads), incidence))
    _check(result.torque, torque, np.einsum('elbq,lbn->enq', abs(moments), incidence))

    step = inputs['dt'][:, None, None]
    linear = velocity + step * force / inputs['mass'][..., None]
    spin = np.empty_like(omega)
    orientation = np.empty_like(quat)
    for env, body in np.ndindex(position.shape[:2]):
        frame = rotation[env, body]
        local = frame.T @ omega[env, body]
        inertia = inputs['inertia'][body]
        net = frame.T @ torque[env, body] - np.cross(local, inertia @ local)
        dt = inputs['dt'][env]
        spin[env, body] = omega[env, body] + dt * (frame @ np.linalg.solve(inertia, net))
        updated = quat[env, body].copy()
        mujoco.mju_quatIntegrate(updated, frame.T @ spin[env, body], dt)
        orientation[env, body] = updated / np.linalg.norm(updated)
    _check(result.velocity, linear)
    _check(result.omega, spin)
    _check(result.xpos, position + step * linear)
    _check(result.xquat, orientation)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_two_steps(dtype, nenv):
    rng = np.random.default_rng(2703)
    ids = np.array([[0, 1], [2, 0], [1, 2], [0, 1]])
    shape = (nenv, 3, 3)
    quat = rng.normal(size=(nenv, 3, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = rng.uniform(-0.5, 0.5, shape[1:] + (3,))
    fields = dict(xpos=np.eye(3) + rng.uniform(-0.2, 0.2, shape), xquat=quat,
                  velocity=rng.uniform(-0.5, 0.5, shape), omega=rng.uniform(-1, 1, shape),
                  mass=rng.uniform(0.5, 2, shape[:2]), inertia=np.eye(3) + basis @ basis.transpose(0, 2, 1),
                  local_anchor=rng.uniform(-0.3, 0.3, (nenv, len(ids), 2, 3)),
                  rest_length=rng.uniform(0.5, 2, len(ids)), stiffness=rng.uniform(0.5, 1.5, (nenv, len(ids))),
                  damping=rng.uniform(0.1, 0.6, len(ids)), dt=rng.uniform(0.01, 0.05, nenv))
    data = {name: value.astype(dtype) for name, value in fields.items()} | {'body_id': ids}
    for _ in range(2):
        before = {name: value.copy() for name, value in data.items()}
        result = run(**data)
        for name, value in before.items():
            np.testing.assert_array_equal(data[name], value)
        assert all(field.dtype == dtype for field in result)
        _verify_step(data, result)
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            data[name] = getattr(result, name)


BOUND = 16 * np.finfo(np.float32).eps
STATE = ('velocity', 'omega', 'xpos', 'xquat')


def network(nenv, seed=127):
    rng = np.random.default_rng(seed)
    ids = np.array([[0, 1], [2, 0], [1, 2], [0, 1], [-1, 0], [2, -1]])
    bodies, links = (nenv, 3), (nenv, len(ids))
    quat = rng.normal(size=(*bodies, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = rng.uniform(-.5, .5, (*bodies, 3, 3))
    fixed = np.zeros(bodies, bool)
    fixed[1::4, 1] = True
    mass = rng.uniform(.5, 2, bodies)
    mass[2::4, 2] = 0
    inertia = np.eye(3) + basis @ basis.swapaxes(-1, -2)
    inertia[fixed | (mass == 0)] = 0
    valid = np.ones(links, bool)
    valid[3::4, 0] = False
    fields = dict(xpos=np.eye(3) + rng.uniform(-.2, .2, (*bodies, 3)), xquat=quat,
                  velocity=rng.uniform(-.5, .5, (*bodies, 3)), omega=rng.uniform(-1, 1, (*bodies, 3)),
                  mass=mass, inertia=inertia, local_anchor=rng.uniform(-.3, .3, (*links, 2, 3)),
                  rest_length=rng.uniform(.5, 2, links), stiffness=rng.uniform(.5, 1.5, links),
                  damping=rng.uniform(.1, .6, links), dt=rng.uniform(.01, .05, nenv))
    return {name: value.astype(np.float32) for name, value in fields.items()} | dict(
        body_id=ids, valid=valid, fixed=fixed, tension_only=np.array([False, True, False, True, False, False]))


def axial(rest, rate, unilateral=True, valid=True, coincident=False):
    data = _pair(np.float32)
    data.update(rest_length=rest, tension_only=unilateral, valid=valid)
    data['velocity'][0, 1] = [rate, 5, -2]
    if coincident:
        data['xpos'].fill(0)
    return data


def compare(data, got):
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    ref = numpy_ref.run(**data)
    prepared = spring.prepare(**data)
    dynamic = (prepared.mass > 0) & ~prepared.fixed
    elastic = prepared.stiffness * (ref.length - prepared.rest_length)
    drag = prepared.damping * ref.speed
    active = prepared.valid & (ref.length > 0) & (
        ~prepared.tension_only | ((ref.length >= prepared.rest_length) & (elastic + drag > 0)))
    for actual, expected in ((got.active, active), (got.dynamic, dynamic), (got.failed, np.zeros_like(dynamic))):
        assert actual.dtype == np.int32
        np.testing.assert_array_equal(actual, expected)
    for name in STATE:
        np.testing.assert_array_equal(getattr(got, name)[~dynamic].view(np.uint32),
                                      data[name][~dynamic].view(np.uint32))
    for name in ('tension', 'endpoint_force', 'endpoint_torque'):
        np.testing.assert_array_equal(getattr(got, name)[~active], 0)
    ids = np.asarray(data['body_id'])
    world = ids == -1
    np.testing.assert_array_equal(got.anchors[:, world], prepared.local_anchor[:, world])
    np.testing.assert_array_equal(got.point_velocity[:, world], 0)
    np.testing.assert_array_equal(got.endpoint_torque[:, world], 0)
    scales = {'tension': abs(elastic.astype(float)) + abs(drag.astype(float))}
    for name in ('force', 'torque'):
        parts = abs(getattr(ref, 'endpoint_' + name).astype(float))
        scales[name] = np.stack([parts[:, ids == body].sum(axis=1) for body in range(dynamic.shape[1])], axis=1)
    for name in ref._fields:
        actual, expected = getattr(got, name), getattr(ref, name)
        assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
        diff = abs(actual.astype(float) - expected)
        ratio = diff / (BOUND * (1 + scales.get(name, abs(expected.astype(float)))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], expected[worst])


def simulate(data):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    with _testing.simulator_only():
        got = spring.run(**data)
    compare(data, got)
    return got


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotating_network(nenv):
    data = network(nenv)
    before = data['xquat'].copy()
    result = simulate(data)
    np.testing.assert_array_equal(data['xquat'], before)
    data.update({name: getattr(result, name) for name in STATE})
    advanced = simulate(data)
    assert not np.array_equal(result.anchors, advanced.anchors)


@pytest.mark.simulator
@pytest.mark.parametrize('rest,rate,unilateral,expected', [
    (1, 1, False, 6), (3, 0, False, -4), (3, 4, True, 0), (1, -3, True, 0),
    (1, -1, True, 2), (1, -3, False, -2), (2, 0, False, 0), (2, 1, True, 2),
])
def test_axial(rest, rate, unilateral, expected):
    result = simulate(axial(rest, rate, unilateral))
    np.testing.assert_array_equal(result.tension, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['coincident', 'disabled', 'fixed', 'massless', 'spin'])
def test_response(mode):
    data = axial(1, 1, valid=mode != 'disabled', coincident=mode == 'coincident')
    data['local_anchor'][:] = [0, 1, 0]
    data['omega'][0, :, 2] = [2, -1]
    if mode == 'fixed':
        data['fixed'] = [False, True]
    if mode == 'massless':
        data['mass'][1] = 0
    result = simulate(data)
    if mode == 'spin':
        np.testing.assert_array_equal(result.torque[0, :, 2], [-12, 12])


def rigid_motion():
    data = _pair(np.float32)
    data['xquat'][:] = [.5, .5, .5, .5]
    data['local_anchor'][:] = [[1, 0, 0], [1, 0, 1]]
    data['omega'][:] = [0, 0, 2]
    data['velocity'][:] = [[1, 1, 1], [1, 5, 1]]
    data.update(rest_length=3, stiffness=0)
    return data


@pytest.mark.simulator
def test_rigid_rotation_has_no_axial_damping():
    result = simulate(rigid_motion())
    np.testing.assert_array_equal(result.speed, 0)
    np.testing.assert_array_equal(result.force, 0)
    np.testing.assert_array_equal(result.anchors[0, 0], [[0, 1, 0], [3, 1, 0]])


@pytest.mark.simulator
def test_bad_inertia_is_reported():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    data = _pair(np.float32)
    data['inertia'][2, 2] = -1
    with pytest.raises(ValueError, match='positive definite'), _testing.simulator_only():
        spring.run(**data)


@pytest.mark.simulator
def test_padding_isolated():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    data = network(129)
    leaf = spring.build(nbody=3, body_id=data['body_id'])
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY and leaf.instructions['DMA'] == 30
    first, tail = leaf.batches(spring.prepare(**data))
    original = leaf.simulate_batch(*tail)
    for source, target in zip(first, tail, strict=True):
        target[1:] = source[1:]
    for before, after in zip(original, leaf.simulate_batch(*tail), strict=True):
        np.testing.assert_array_equal(before[0].view(np.uint32), after[0].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('ids', [[[0, 0]], [[-1, -1]], [[0, 2]], [[-2, 0]], [[0., 1.]], [0, 1]])
def test_invalid_table(ids):
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    with pytest.raises(ValueError):
        spring.build(nbody=2, body_id=ids)


def compiled(data, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.maximal.maximal_spring_link import kernel as spring

    compiler = compiled_support.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def with_allocation_dump(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

    compiler._compile_bir_to_neff = with_allocation_dump
    leaf = spring.build(nbody=data['xpos'].shape[1], body_id=data['body_id'])
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    prepared = spring.prepare(**data)
    batches = []
    for index, args in enumerate(leaf.batches(prepared)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert (artifacts / 'sg00/instruction_stats.txt').stat().st_size > 0
        stats = resources(artifacts)
        assert 0 < stats['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
        assert stats['instructions']['DMA'] <= leaf.instructions['DMA']
        batches.append(outputs)
    assert len(batches) == (prepared.nenv + 127) // 128
    result = spring.collect(prepared, batches)
    compare(data, result)
    return result


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_network(nenv, tmp_path):
    compiled(network(nenv), tmp_path)


@pytest.mark.compiled
def test_compiled_rigid_rotation(tmp_path):
    result = compiled(rigid_motion(), tmp_path)
    np.testing.assert_array_equal(result.speed, 0)
    np.testing.assert_array_equal(result.force, 0)


CASES = [(1, 1, False, True, False, 6), (3, 0, False, True, False, -4),
         (3, 4, True, True, False, 0), (1, -3, True, True, False, 0),
         (1, -1, True, True, False, 2), (1, -3, False, True, False, -2),
         (2, 0, False, True, False, 0), (2, 1, True, True, False, 2),
         (1, 1, True, False, False, 0), (1, 1, False, True, True, 0),
         (0, 0, True, True, False, 8), (1, -2, True, True, False, 0),
         (1, -2, False, True, False, 0)]


@pytest.fixture(scope='module')
def axial_batch(tmp_path_factory):
    rows = [axial(*case[:-1]) for case in CASES]
    data = rows[0].copy()
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        data[name] = np.concatenate([row[name] for row in rows])
    for name in ('rest_length', 'valid', 'tension_only'):
        data[name] = np.array([[row[name]] for row in rows])
    return compiled(data, tmp_path_factory.mktemp('axial'))


@pytest.mark.compiled
@pytest.mark.parametrize('row', range(len(CASES)))
def test_compiled_axial(axial_batch, row):
    expected = CASES[row][-1]
    np.testing.assert_array_equal(axial_batch.tension[row], expected)
    np.testing.assert_array_equal(axial_batch.force[row, :, 0], [expected, -expected])
