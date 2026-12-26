"""Closed-form slider cases and an independent world-space impulse balance.

All slider ports, ordered updates and state carried across launches.
"""

import inspect
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.coupling.cable_rigid.cable_rigid_slider import static as ports
from neuron_sim.coupling.cable_rigid.cable_rigid_slider import reference as slider
from neuron_sim.coupling.cable_rigid.cable_rigid_slider import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def sample(dtype, count=1):
    def batch(value):
        return np.repeat(np.array([value], dtype=dtype), count, axis=0)

    return dict(position=batch([[0, 0, 0], [2, 0, 0]]), velocity=batch([[0, 0, 0], [0, 0, 0]]),
                inv_mass=1, rest_length=1, xpos=batch([[1, 0, 0]]), xquat=batch([[1, 0, 0, 0]]),
                body_velocity=batch([[0, 0, 0]]), omega=batch([[0, 0, 0]]), body_inv_mass=1,
                inv_inertia=np.eye(3, dtype=dtype), body_id=0, anchor=[0, 0, 0], arc_length=batch([0.5]), dt=0.25)


def test_ports():
    assert ports.STAGES == () and ports.BINDING is slider.BINDING
    assert ports.BINDING.segment == 'cable_rigid_slider'
    assert ports.BINDING.reads == tuple(inspect.signature(slider.run).parameters)
    assert ports.BINDING.writes == slider.SliderStep._fields


def test_free_transport(dtype):
    data = sample(dtype)
    data['velocity'][0] = [[1, 2, 0], [3, 0, 2]]
    data['body_velocity'][0] = [3, 1, 1]
    result = slider.run(**data)
    exact(result.relative_velocity, [[[1, 0, 0]]])
    exact(result.arc_length, [[0.625]])
    exact(result.relative_speed, 1)
    exact(result.impulse, 0)
    exact(result.velocity, data['velocity'])
    exact(result.body_velocity, data['body_velocity'])


@pytest.mark.parametrize('fixed,inv_mass', [([True, False], 1), (False, [0, 1])])
def test_fixed_reaction(dtype, fixed, inv_mass):
    data = sample(dtype)
    data.update(fixed=fixed, inv_mass=inv_mass)
    data['body_velocity'][0] = [0, 5, -2.5]
    result = slider.run(**data)
    exact(result.impulse, [[[0, -4, 2]]])
    exact(result.reaction, [[[0, -2, 1], [0, 0, 0]]])
    exact(result.velocity, [[[0, 0, 0], [0, 2, -1]]])
    exact(result.body_velocity, [[[0, 1, -0.5]]])
    exact(result.node_impulse.sum(1), -result.body_impulse[:, 0])


def test_eccentric_spin(dtype):
    data = sample(dtype)
    data.update(anchor=[1, 0, 0], fixed=True)
    data['xpos'][:] = 0
    data['omega'][0] = [0, 0, 4]
    result = slider.run(**data)
    exact(result.point, result.anchor_position)
    exact(result.relative_velocity, [[[0, 4, 0]]])
    exact(result.body_velocity, [[[0, -2, 0]]])
    exact(result.angular_impulse, [[[0, 0, -2]]])
    exact(result.omega, [[[0, 0, 2]]])


def test_prescribed_body(dtype):
    data = sample(dtype)
    data.update(body_inv_mass=0, anchor=[0, 1, 0])
    data['body_velocity'][0] = [0, 0, 2]
    result = slider.run(**data)
    exact(result.velocity, [[[0, 0, 2], [0, 0, 2]]])
    exact(result.body_reaction, [[[0, 0, 4]]])
    exact(result.angular_reaction, [[[4, 0, 0]]])
    exact(result.body_velocity, data['body_velocity'])
    exact(result.omega, data['omega'])
    locked = slider.run(**data, fixed=True)
    exact(locked.impulse, 0)
    exact(locked.velocity, data['velocity'])
    exact(locked.arc_length, data['arc_length'])


@pytest.mark.parametrize('arc,rate,end,stop', [(0, -1, 0, True), (1, 1, 1, True), (0.75, 2, 1, True),
                                               (0.25, -3, 0, True), (0, 1, 0.125, False), (1, -1, 0.875, False)])
def test_end_stop(dtype, arc, rate, end, stop):
    data = sample(dtype)
    data.update(arc_length=[[arc]], fixed=True, anchor=[1, 1, 0])
    data['body_velocity'][0] = [rate, 0, 0]
    result = slider.run(**data)
    exact(result.arc_length, [[end]])
    exact(result.stopped, stop)
    exact(result.relative_speed, 0 if stop else rate)
    expected = np.array([-2 * rate, -rate, 0]) / 3 if stop else np.zeros(3)
    exact(result.impulse[0, 0], expected.astype(dtype))
    exact(result.reaction.sum(1)[0], expected.astype(dtype))


def test_mobile_stop(dtype):
    data = sample(dtype)
    data['body_velocity'][0] = [6, 3, 0]
    result = slider.run(**data)
    exact(result.stopped, True)
    exact(result.arc_length, 1)
    exact(result.relative_speed, 0)
    exact(result.impulse, [[[-4, -2, 0]]])
    exact(result.body_velocity, [[[2, 1, 0]]])
    exact(result.velocity, [[[2, 1, 0], [2, 1, 0]]])
    exact(result.reaction, 0)


def test_cross_and_rebind(dtype):
    data = sample(dtype)
    data.update(position=np.array([[[0, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 4]]], dtype=dtype),
                velocity=np.zeros((1, 4, 3), dtype=dtype), rest_length=[1, 3, 2], fixed=True, dt=1)
    data['body_velocity'][0] = [3, 2, 0]
    first = slider.run(**data)
    exact(first.segment, 0)
    exact(first.next_segment, 2)
    exact(first.next_fraction, 0.25)
    exact(first.arc_length, 4.5)
    exact(first.node_impulse[0, :, 1], [1, 1, 0, 0])
    data.update(arc_length=first.arc_length, body_velocity=first.body_velocity)
    second = slider.run(**data)
    exact(second.point, [[[2, 1, 1]]])
    exact(second.node_impulse[0, :, 0], [0, 0, 2.25, 0.75])
    data['body_velocity'][0] = [0, 0, -3]
    back = slider.run(**data)
    exact(back.arc_length, 0.5)
    exact(back.next_segment, 0)


def test_collapsed_span(dtype):
    data = sample(dtype, 2)
    data.update(position=np.tile(np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 2, 0]], dtype=dtype),
                                 (2, 1, 1)), velocity=np.zeros((2, 4, 3), dtype=dtype),
                arc_length=[[0.5], [1.5]], rest_length=[1, 1, 4], dt=1)
    data['body_velocity'][:] = [1, 0, 0]
    result = slider.run(**data)
    exact(result.next_segment, [[2], [-1]])
    exact(result.next_fraction, [[0.25], [0]])
    exact(result.arc_length, [[3], [1.5]])
    exact(result.impulse, 0)
    data['position'][1, 2, 1] = 1
    reopened = slider.run(**data)
    exact(reopened.segment[1], [1])
    assert reopened.impulse[1, 0, 0] < 0


def test_knot_sweep(dtype):
    data = sample(dtype, 129)
    offsets = np.arange(-64, 65, dtype=dtype) / 1024
    data.update(position=np.tile(np.array([[0, 0, 0], [2, 0, 0], [2, 0, 0], [2, 4, 0]], dtype=dtype),
                                 (129, 1, 1)), velocity=np.zeros((129, 4, 3), dtype=dtype),
                arc_length=1 + offsets[:, None], rest_length=[1, 0, 2], fixed=True)
    data['body_velocity'][:, 0, 2] = 1
    result = slider.run(**data)
    exact(result.segment[:, 0], np.where(offsets < 0, 0, 2))
    exact(result.fraction[:, 0], np.where(offsets < 0, 1 + offsets, offsets / 2))
    exact(result.point[:, 0, 0], 2 + 2 * np.minimum(offsets, 0))
    exact(result.point[:, 0, 1], 2 * np.maximum(offsets, 0))
    exact(result.reaction[:, :, 2], -result.node_impulse[:, :, 2])
    exact(result.node_impulse[:, :, 2].sum(1), 1)


@pytest.mark.parametrize('case', ['released', 'inactive', 'zero_dt', 'collapsed', 'no_material'])
def test_pass_through(dtype, case):
    data = sample(dtype)
    data['body_velocity'][:] = 2
    data.update(dict(released=dict(body_id=-1), inactive=dict(active=False), zero_dt=dict(dt=0),
                     collapsed=dict(position=np.zeros_like(data['position'])), no_material=dict(rest_length=0))[case])
    result = slider.run(**data)
    for name in ('velocity', 'body_velocity', 'omega', 'arc_length'):
        exact(getattr(result, name), data[name])
    exact(result.segment, -1)
    exact(result.next_segment, -1)
    for field in result[7:]:
        exact(field, 0)


def test_release_after_load(dtype):
    data = sample(dtype, 2)
    for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data.update(body_id=[[1], [0]], fixed=True)
    data['body_velocity'][:, :, 1] = [1, 2]
    bound = slider.run(**data)
    exact(bound.body_impulse[:, :, 1], [[0, -2], [-1, 0]])
    data.update(arc_length=bound.arc_length, velocity=bound.velocity, body_velocity=bound.body_velocity,
                omega=bound.omega, active=[[False], [True]])
    data['velocity'][:, :, 1] = 3
    released = slider.run(**data)
    exact(released.body_velocity[:, :, 1], [[1, 0], [3, 2]])
    exact(released.reaction[0], 0)
    exact(released.reaction[1, :, 1], [1.5, 1.5])
    exact(released.segment, [[-1], [0]])


def test_repeated_slots(dtype):
    data = sample(dtype)
    data.update(arc_length=[[0, 1, 1]], body_id=[0, 0, 0])
    data['body_velocity'][0] = [0, 4, 0]
    result = slider.run(**data)
    exact(result.impulse[0, :, 1], [-2, -1, 0])
    exact(result.node_impulse[0, :, 1], [2, 1])
    exact(result.body_impulse[0, :, 1], [-3])
    exact(result.body_velocity[0, :, 1], [1])
    exact(data['body_velocity'][0, :, 1], [4])
    exact(data['velocity'], 0)


def test_random_balance(dtype):
    rng = np.random.default_rng(6109)
    data = sample(dtype, 129)
    quat = rng.normal(size=(129, 1, 4))
    data['xquat'] = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(dtype)
    for name in ('velocity', 'body_velocity', 'omega'):
        data[name][:] = rng.uniform(-0.5, 0.5, data[name].shape)
    data['position'][:, 1] = [1, 2, -2]
    data.update(anchor=rng.uniform(-0.5, 0.5, (129, 1, 3)).astype(dtype), dt=0.125,
                inv_mass=[0.5, 1], body_inv_mass=0.5, inv_inertia=np.diag([1, 0.5, 0.25]).astype(dtype),
                arc_length=rng.uniform(0.25, 0.75, (129, 1)).astype(dtype))
    arms = []
    for env in range(129):
        arm = np.empty(3)
        mujoco.mju_rotVecQuat(arm, data['anchor'][env, 0].astype(float), data['xquat'][env, 0].astype(float))
        arms.append(arm)
        data['xpos'][env, 0] = data['arc_length'][env, 0] * data['position'][env, 1] - arm
    result = slider.run(**data)
    for field in result:
        if field.dtype.kind == 'f':
            assert field.dtype == dtype and np.isfinite(field).all()
    exact(result.stopped, False)
    exact(result.segment, 0)
    exact(result.next_segment, 0)
    for support in (result.reaction, result.body_reaction, result.angular_reaction):
        exact(support, 0)
    worst = {}

    def check(name, actual, expected):
        reference = np.asarray(expected, dtype=float)
        bound = 16 * float(np.finfo(dtype).eps) * (1 + abs(reference))
        ratio = np.max(abs(np.asarray(actual, dtype=float) - reference) / bound)
        assert ratio <= 1, (name, actual, expected, ratio)
        worst[name] = max(worst.get(name, 0), float(ratio))

    for env, arm in enumerate(arms):
        arc = float(data['arc_length'][env, 0])
        weights = np.array([1 - arc, arc])
        nodes = data['position'][env].astype(float)
        center = data['xpos'][env, 0].astype(float)
        wire = data['velocity'][env].astype(float)
        linear = data['body_velocity'][env, 0].astype(float)
        spin = data['omega'][env, 0].astype(float)
        tangent = nodes[1] / 3
        inertia = np.array([1, 2, 4])
        masses = np.array([[2], [1]])
        relative = linear + np.cross(spin, arm) - weights @ wire
        system = np.zeros((4, 4))
        for axis, unit in enumerate(np.eye(3)):
            change = np.cross(np.cross(arm, unit) / inertia, arm)
            system[:3, axis] = change + unit * (0.5 + weights[0]**2 / 2 + weights[1]**2)
        system[:3, 3] = -tangent
        system[3, :3] = tangent
        solution = np.linalg.solve(system, np.r_[-relative, 0])
        impulse, speed = solution[:3], solution[3]
        moment = np.cross(arm, impulse)
        loads = -weights[:, None] * impulse
        check('point', result.point[env, 0], weights @ nodes)
        check('anchor', result.anchor_position[env, 0], center + arm)
        check('relative', result.relative_velocity[env, 0], relative)
        check('impulse', result.impulse[env, 0], impulse)
        check('body', result.body_impulse[env, 0], impulse)
        check('angular', result.angular_impulse[env, 0], moment)
        check('nodes', result.node_impulse[env], loads)
        check('speed', result.relative_speed[env, 0], speed)
        check('arc', result.arc_length[env, 0], arc + speed / 24)
        check('fraction', result.next_fraction[env, 0], arc + speed / 24)
        final_wire = result.velocity[env].astype(float)
        final_linear = result.body_velocity[env, 0].astype(float)
        final_spin = result.omega[env, 0].astype(float)
        check('wire', final_wire, wire + loads / masses)
        check('linear', final_linear, linear + impulse / 2)
        check('spin', final_spin, spin + moment / inertia)
        check('slip', final_linear + np.cross(final_spin, arm) - weights @ final_wire, speed * tangent)
        check('momentum', 2 * final_linear + (masses * final_wire).sum(0), 2 * linear + (masses * wire).sum(0))
        check('angular momentum', np.cross(center, 2 * final_linear) + inertia * final_spin
              + np.cross(nodes, masses * final_wire).sum(0),
              np.cross(center, 2 * linear) + inertia * spin + np.cross(nodes, masses * wire).sum(0))


def _inputs(case):
    count = {'random': 129, 'knots': 129, 'collapsed': 3, 'stop': 4, 'disabled': 5}.get(case, 1)

    def batch(value):
        return np.repeat(np.array([value], np.float32), count, axis=0)

    position = batch([[0, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 4]])
    data = dict(position=position, velocity=np.zeros_like(position), inv_mass=1, rest_length=[1, 3, 2],
                xpos=batch([[1, 0, 0]]), xquat=batch([[1, 0, 0, 0]]), body_velocity=batch([[1, 3, -2]]),
                omega=batch([[0, 0, 0]]), body_inv_mass=1, inv_inertia=np.eye(3), body_id=0,
                anchor=[0, 0, 0], arc_length=batch([0.5]), dt=0.25)
    if case == 'free':
        data['body_velocity'][:] = [1, 0, 0]
    elif case == 'cross':
        data.update(dt=1, fixed=True, anchor=[0.5, 0, 0])
        data['body_velocity'][:] = [3, 2, 0]
        data['omega'][:] = [0, 0, 2]
    elif case == 'backward':
        data.update(dt=1, arc_length=[[4.5]])
        data['body_velocity'][:] = [1, 2, -3]
    elif case == 'fixed':
        data.update(fixed=[True, False, False, False], inv_mass=[2, 0.5, 0, 1])
    elif case in ('support', 'locked'):
        data.update(body_inv_mass=0, fixed=case == 'locked', anchor=[0.5, -1, 0.25])
    elif case == 'stop':
        data.update(arc_length=[[0], [6], [0.5], [4.5]], dt=1, anchor=[1, 1, 0])
        data['body_velocity'][:, 0] = [[-1, 0, 0], [0, 0, 3], [10, 1, 0], [0, 1, -8]]
    elif case == 'collapsed':
        position[:, 2] = position[:, 1]
        position[2] = 0
        data.update(dt=2, arc_length=[[0.5], [1.5], [-5]])
    elif case == 'knots':
        data.update(rest_length=[1, 0, 2], arc_length=1 + np.arange(-64, 65)[:, None] / 1024)
    elif case == 'disabled':
        data.update(dt=[0, 1, 1, 1, 1], body_id=[[0], [-1], [0], [0], [0]],
                    active=[[True], [True], [False], [True], [True]], arc_length=batch([-2]),
                    rest_length=[[1, 1, 1]] * 3 + [[0, 0, 0], [0, 1, 0]])
    elif case == 'shared':
        data.update(arc_length=[[0.75, 1.5]], anchor=[[0, 0.5, 0], [0.5, 0, 0]], dt=0.1)
    elif case == 'release':
        data.update(anchor=[0, 0.5, 0], fixed=True)
    elif case == 'random':
        rng = np.random.default_rng(161)

        def array(*shape):
            return rng.uniform(-1, 1, (count, *shape)).astype(np.float32)

        quat = array(2, 4)
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        matrix = array(2, 3, 3) * 0.3
        data.update(position=position + array(4, 3) * 0.2, velocity=array(4, 3), xpos=array(2, 3), xquat=quat,
                    body_velocity=array(2, 3), omega=array(2, 3), body_id=rng.integers(0, 2, (count, 2)),
                    anchor=array(2, 3) * 0.5, inv_inertia=matrix @ matrix.swapaxes(-1, -2) + np.eye(3),
                    inv_mass=1 + 0.5 * array(4), body_inv_mass=1 + 0.5 * array(2), arc_length=3 + 3 * array(2),
                    fixed=array(4) > 0.6, dt=0.4 + array() * 0.2)
    else:
        raise AssertionError(case)
    return data


def _compiled(data, folder):
    from nki import _config

    from neuron_sim.coupling.cable_rigid.cable_rigid_slider import kernel as slider
    from neuron_sim.runtime import conv as _conv

    kernel = slider.build(data.position.shape[1], data.xpos.shape[1], data.arc_length.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        stats = resources(artifacts)
        assert Path(neff).stat().st_size > 0 and '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batches.append(outputs)
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(parts)[:data.nenv]
        assert physical.dtype == (np.int32 if host.dtype == bool else host.dtype)
        if host.dtype == bool:
            assert np.isin(physical, [0, 1]).all()
        result.append(physical.reshape(host.shape).astype(host.dtype, copy=False))
    return slider.SliderStep(*result)


def _compare(got, want, data):
    worst = (0., '')
    for name, actual, expected in zip(numpy_ref.BINDING.writes, got, want, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
        if expected.dtype != np.float32:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            continue
        assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
        error = np.abs(actual.astype(np.float64) - expected)
        ratio = error / ((np.abs(expected.astype(np.float64)) + 1) * 16 * np.finfo(np.float32).eps)
        worst = max(worst, (float(ratio.max()), name))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        inactive = (want.segment == -1).all(axis=1)
        np.testing.assert_array_equal(actual[inactive], expected[inactive], err_msg=name)
    fixed = data.fixed | (data.inv_mass == 0)
    support = data.body_inv_mass == 0
    for name, mask in [('velocity', fixed), ('omega', support), ('body_velocity', support)]:
        np.testing.assert_array_equal(getattr(got, name)[mask].view(np.uint32),
                                      getattr(data, name)[mask].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['free', 'cross', 'backward', 'fixed', 'support', 'locked', 'stop', 'collapsed',
                                  'knots', 'disabled', 'shared', 'release', 'random'])
def test_slider(case, level, tmp_path):
    from neuron_sim.coupling.cable_rigid.cable_rigid_slider import kernel as slider
    from tests.support.kernel_contract_checks import simulator_only

    assert slider.BINDING is numpy_ref.BINDING
    inputs = _inputs(case)
    for step in range({'cross': 2, 'release': 3}.get(case, 1)):
        if case == 'release':
            inputs.update(active=step != 1)
            if step == 2:
                inputs.update(arc_length=[[4.25]], anchor=[0.25, 0, 0])
        want = numpy_ref.run(**inputs)
        data = slider.pack(**inputs)
        if level == 'nki':
            with simulator_only():
                got = slider.run(**inputs)
        else:
            got = _compiled(data, tmp_path / str(step))
        _compare(got, want, data)
        if case == 'cross':
            assert got.segment.item() == (0 if step == 0 else 2) and got.next_segment.item() == 2
            assert np.any(got.omega)
        if case == 'release':
            assert got.segment.item() == [0, -1, 2][step]
            assert np.any(got.impulse) == (step != 1)
        if case == 'stop':
            assert got.stopped.all()
        if case == 'free':
            np.testing.assert_array_equal(got.arc_length, [[0.625]])
        if case == 'locked':
            for name in ('arc_length', 'velocity', 'body_velocity', 'omega'):
                np.testing.assert_array_equal(getattr(got, name).view(np.uint32), getattr(data, name).view(np.uint32))
            np.testing.assert_array_equal(got.impulse, 0)
        inputs.update(velocity=got.velocity, body_velocity=got.body_velocity, omega=got.omega,
                      arc_length=got.arc_length)
