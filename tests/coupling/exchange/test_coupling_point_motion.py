"""Compare rigid boundary samples with same-frame MuJoCo sites, then the kernel against the reference.

The kernel cases replay rigid point-motion snapshots against both the float32 reference and MuJoCo sites.
"""

import inspect
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.exchange.coupling_point_motion.static import BINDING
from neuron_sim.coupling.exchange.coupling_point_motion import reference as motion
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.coupling.exchange.coupling_point_motion import reference as numpy_ref
from tests.support import compiled

dtypes = pytest.mark.parametrize('dtype', [np.float64, np.float32])
environments = pytest.mark.parametrize('nenv', [4, 129])


def _snapshot(nenv, dtype, mode='mixed'):
    body = '''<body><freejoint/>
      <inertial pos=".25 -.125 .0625" mass="1" diaginertia=".2 .3 .4"/>
      <site pos="-.25 .125 .5"/><site pos="0 0 0"/><site pos=".25 -.125 .0625"/>
    </body>'''
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{body * 3}</worldbody></mujoco>')
    data = mujoco.MjData(model)
    rng = np.random.default_rng(860)
    pose = rng.uniform(-1, 1, (nenv, 3, 7))
    quat = rng.normal(size=(nenv, 3, 4))
    pose[..., 3:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    rates = rng.uniform(-1, 1, (nenv, 3, 6)).astype(dtype)
    rates[:, 2] = 0
    if mode == 'translation':
        rates[..., 3:] = 0
    if mode == 'rotation':
        rates[..., :3] = 0
    twists = np.empty_like(rates)
    position = np.empty((nenv, model.nsite, 3))
    velocity = np.empty_like(position)
    twist = np.empty(6)
    for env in range(nenv):
        data.qpos[:] = pose[env].ravel()
        data.qvel[:] = rates[env].ravel()
        mujoco.mj_forward(model, data)
        for slot in range(3):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, slot + 1, twist, 0)
            twists[env, slot] = twist
        position[env] = data.site_xpos
        for site in range(model.nsite):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, twist, 0)
            velocity[env, site] = twist[3:]
    order = np.stack([rng.permutation(model.nsite) for _ in range(nenv)])
    inputs = dict(xpos=pose[..., :3].astype(dtype), xquat=pose[..., 3:].astype(dtype),
                  body_ipos=model.body_ipos[1:].astype(dtype), body_velocity=twists[..., 3:], omega=twists[..., :3],
                  body_id=model.site_bodyid[order] - 1, local_anchor=model.site_pos[order].astype(dtype),
                  valid=np.ones_like(order, bool), active=np.ones_like(order, bool))
    indices = np.arange(nenv)[:, None], order
    return inputs, position[indices], velocity[indices]


def _reference_check(inputs, position, velocity, enabled):
    for value in inputs.values():
        value.flags.writeable = False
    result = motion.run(**inputs)
    assert result.point_valid.dtype == bool
    np.testing.assert_array_equal(result.point_valid, enabled)
    dtype = inputs['xpos'].dtype
    for actual, expected in ((result.point_position, position), (result.point_velocity, velocity)):
        assert actual.dtype == dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual[~enabled], 0)
        reference = expected[enabled]
        ratio = abs(actual[enabled] - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        maximum = ratio.max(initial=0)
        assert maximum <= 1
    return result


@environments
@dtypes
@pytest.mark.parametrize('mode', ['translation', 'rotation', 'mixed'])
def test_instantaneous_sites(nenv, dtype, mode):
    inputs, position, velocity = _snapshot(nenv, dtype, mode)
    assert motion.BINDING is BINDING
    assert tuple(inspect.signature(motion.run).parameters) == BINDING.reads
    result = _reference_check(inputs, position, velocity, inputs['valid'])
    assert result._fields == BINDING.writes
    np.testing.assert_array_equal(result.point_velocity[inputs['body_id'] == 2], 0)


@environments
@dtypes
def test_world_frame(nenv, dtype):
    inputs, position, velocity = _snapshot(nenv, dtype)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    shift = np.array([.5, -.25, .125], dtype=dtype)
    inputs['xpos'] = inputs['xpos'] @ rotation.T + shift
    for name in ('body_velocity', 'omega'):
        inputs[name] = inputs[name] @ rotation.T
    rotated = np.empty(4)
    for quat in inputs['xquat'].reshape(-1, 4):
        mujoco.mju_mulQuat(rotated, np.full(4, .5), quat.astype(float))
        quat[:] = rotated
    _reference_check(inputs, position @ rotation.T + shift, velocity @ rotation.T, inputs['valid'])


@environments
@dtypes
def test_sign_and_reordering(nenv, dtype):
    inputs, position, velocity = _snapshot(nenv, dtype)
    inputs['xquat'][:, ::2] *= -1
    for name in ('body_id', 'valid', 'active', 'local_anchor'):
        inputs[name] = inputs[name][:, ::-1]
    _reference_check(inputs, position[:, ::-1], velocity[:, ::-1], inputs['valid'])


@environments
@dtypes
def test_com_origin_moving_support(nenv, dtype):
    center = np.zeros((nenv, 1, 3), dtype)
    center[:, 0] = [1, 2, 3]
    quat = np.zeros((nenv, 1, 4), dtype)
    quat[..., 0] = 1
    linear = np.full_like(center, .5)
    spin = np.zeros_like(center)
    spin[..., 2] = 2
    anchors = np.array([[0, 0, 0], [1, 0, 0], [0, -.5, 0]], dtype)
    result = motion.run(center, quat, np.zeros((1, 3), dtype), linear, spin,
                        np.zeros((nenv, 3), int), anchors, True, True)
    np.testing.assert_array_equal(result.point_valid, True)
    np.testing.assert_array_equal(result.point_position, center + anchors)
    np.testing.assert_array_equal(result.point_velocity, linear + [[0, 0, 0], [0, 2, 0], [1, 0, 0]])


@environments
@dtypes
def test_release_and_rebind(nenv, dtype):
    inputs, position, velocity = _snapshot(nenv, dtype)
    _reference_check(inputs, position, velocity, inputs['valid'])
    released = inputs['active'].copy()
    released[::2, ::2] = False
    released[1::2] = False
    _reference_check(dict(inputs, active=released), position, velocity, released)
    _reference_check(inputs, position, velocity, inputs['valid'])


@environments
@dtypes
def test_invalid_slots(nenv, dtype):
    inputs, position, velocity = _snapshot(nenv, dtype)
    inputs['body_id'][:, :2] = [-1, 3]
    inputs['valid'][:, 2] = False
    inputs['active'][:, 3] = False
    inputs['local_anchor'][:, :4] = np.nan
    enabled = np.ones_like(inputs['valid'])
    enabled[:, :4] = False
    _reference_check(inputs, position, velocity, enabled)


@environments
@dtypes
def test_empty_body_table(nenv, dtype):
    empty = np.empty((nenv, 0, 3), dtype)
    result = motion.run(empty, np.empty((nenv, 0, 4), dtype), empty, empty, empty,
                        np.zeros((nenv, 2), int), np.full((2, 3), np.nan, dtype), True, True)
    np.testing.assert_array_equal(result.point_valid, np.zeros((nenv, 2), bool))
    for field in result[:2]:
        np.testing.assert_array_equal(field, np.zeros((nenv, 2, 3), dtype))


CASES = ('single', 'mixed', 'translation', 'rotation', 'support', 'fixed', 'sign', 'invalid', 'release',
         'rebind', 'full', 'tail', 'groups', 'wide', 'empty_bodies', 'empty_points', 'poison')


def _frames(case):
    batch = {'single': 1, 'full': 128, 'tail': 129, 'groups': 129}.get(case, 4)
    data, position, velocity = _snapshot(batch, np.float32, case)
    enabled = data['valid'].copy()
    if case == 'support':
        center = np.full((batch, 1, 3), [1, 2, 3], np.float32)
        anchors = np.array([[0, 0, 0], [1, 0, 0], [0, -.5, 0]], np.float32)
        data = dict(xpos=center, xquat=np.full((batch, 1, 4), [1, 0, 0, 0], np.float32),
                    body_ipos=np.zeros(3, np.float32), body_velocity=np.full_like(center, .5),
                    omega=np.full_like(center, [0, 0, 2]), body_id=np.zeros((batch, 3), int),
                    local_anchor=anchors, valid=True, active=np.ones(3, bool))
        position = center + anchors
        velocity = data['body_velocity'] + [[0, 0, 0], [0, 2, 0], [1, 0, 0]]
        enabled = np.ones((batch, 3), bool)
    elif case == 'fixed':
        data['body_velocity'][:] = data['omega'][:] = 0
        velocity[:] = 0
    elif case == 'sign':
        data['xquat'][::2, ::2] *= -1
    elif case == 'invalid':
        data['body_id'][:, :2] = [-1, 3]
        data['valid'][:, 2] = data['active'][:, 3] = False
        enabled[:, :4] = False
        data['local_anchor'][:, :4] = np.nan
    elif case == 'wide':
        data['body_id'] = data['body_id'].astype(np.uint64)
        data['body_id'][:, :2] = [2**32, 2**64 - 1]
        enabled[:, :2] = False
    elif case in ('release', 'tail', 'groups'):
        data['active'][::2, ::2] = False
        data['valid'][1::2, 1::2] = False
        data['active'][-1] = True
        enabled = data['active'] & data['valid']
    elif case == 'poison':
        enabled = data['body_id'] != 1
        data['active'] = enabled.copy()
        for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
            data[name][:, 1] = np.nan
    elif case == 'empty_bodies':
        for name in BINDING.reads[:5]:
            data[name] = data[name][..., :0, :]
        enabled[:] = False
    elif case == 'empty_points':
        for name in BINDING.reads[5:]:
            data[name] = data[name][:, :0]
        position, velocity, enabled = position[:, :0], velocity[:, :0], enabled[:, :0]
    elif case == 'rebind':
        yield data, position, velocity, enabled
        data['active'][:, ::2] = False
        yield data, position, velocity, data['active']
        for name in ('xpos', 'xquat', 'body_velocity', 'omega', 'body_id', 'local_anchor'):
            data[name] = data[name][::-1]
        data['active'][:] = True
        position, velocity = position[::-1], velocity[::-1]
    yield data, position, velocity, enabled


def _kernel_check(actual, reference, enabled, source):
    assert actual._fields == BINDING.writes and actual.point_valid.dtype == bool
    np.testing.assert_array_equal(actual.point_valid, enabled)
    worst = (0., '', 0)
    for name, got, want in zip(BINDING.writes[:2], actual[:2], reference, strict=True):
        assert got.dtype == np.float32 and got.shape == want.shape
        np.testing.assert_array_equal(got[~enabled], 0)
        want = np.where(enabled[..., None], want, 0).astype(float)
        ratio = abs(got - want) / ((1 + abs(want)) * 16 * np.finfo(np.float32).eps)
        assert (ratio <= 1).all(), (source, name, ratio.max())
        if ratio.size:
            worst = max(worst, (float(ratio.max()), name, int(ratio.max((1, 2)).argmax())))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_motion(case, level, tmp_path):
    from neuron_sim.coupling.exchange.coupling_point_motion import kernel
    from tests.support.kernel_contract_checks import simulator_only

    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    program = None
    launches = 0

    def launch(current, *args):
        nonlocal launches
        assert current is program
        launches += 1
        if level == 'nki':
            outputs = current.simulate_batch(*args)
        else:
            folder = tmp_path / str(launches)
            folder.mkdir()
            compiler = compiled.namespace()
            neff, outputs = compiler['compile_trn2'](current.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[2], [0, 1]).all()
        return outputs

    previous = None
    for frame, (data, position, velocity, enabled) in enumerate(_frames(case)):
        if program is None:
            sizes = tuple(max(1, data[name].shape[1]) for name in ('xpos', 'body_id'))
            program = kernel.build(sizes, G=2 if case == 'groups' else 1)
            assert program.reads == BINDING.reads and program.writes == BINDING.writes
            assert 0 < program.sbuf_peak <= 212984
        expected = numpy_ref.run(**data)
        with simulator_only() if level == 'nki' else nullcontext():
            actual = kernel.run(**data, program=program, launch=launch)
        _kernel_check(actual, expected[:2], expected.point_valid, 'reference')
        _kernel_check(actual, (position, velocity), enabled, 'sites/closed')
        if case == 'rebind' and frame == 2:
            wrong = numpy_ref.run(**dict(data, xquat=previous))
            assert not np.allclose(actual.point_position, wrong.point_position)
        if case == 'rotation':
            wrong = numpy_ref.run(**dict(data, omega=_math.rotate(data['omega'], data['xquat'])))
            assert not np.allclose(actual.point_velocity, wrong.point_velocity)
        if case == 'tail':
            wrong = numpy_ref.run(**dict(data, body_id=np.roll(data['body_id'], 1, axis=0)))
            assert not np.allclose(actual.point_position[-1], wrong.point_position[-1])
        previous = data['xquat'].copy()
    assert launches == {'tail': 2, 'rebind': 3}.get(case, 1)
