"""Closed-form contacts and an independent row-space split-impulse reference.

Compare both NKI execution paths with the five reference exits.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.pgs.pgs_split_impulse.reference import pgs_split_impulse
from neuron_sim.solver.pgs.pgs_split_impulse.reference import pgs_split_impulse as reference
from tests.support.chip_probe import resources


def _scene(dtype, nenv=1, rows=1):
    normal = np.zeros((nenv, rows, 3, 6), dtype)
    normal[:, :, :2, 0] = [-1, 1]
    qpos = np.zeros((nenv, 3, 7), dtype)
    qpos[..., 0] = [-1, 2, 3]
    qpos[..., 3] = 1
    qvel = np.arange(nenv * 18, dtype=dtype).reshape(nenv, 3, 6) - 8
    return dict(efc_J=normal, response=normal.copy(), penetration=np.full((nenv, rows), 0.625, dtype),
                slop=np.full((nenv, rows), 0.125, dtype), efc_active=np.ones((nenv, rows), bool),
                qpos=qpos, qvel=qvel, dt=0.125, beta=0.5, max_speed=4, iterations=1)


def _run(scene):
    snapshots = {key: value.copy() for key, value in scene.items() if isinstance(value, np.ndarray)}
    with np.errstate(divide='raise', invalid='raise'):
        result = pgs_split_impulse(**scene)
    for key, before in snapshots.items():
        np.testing.assert_array_equal(scene[key], before)
    for field in result:
        assert field.dtype == scene['qvel'].dtype
    np.testing.assert_array_equal(result[4], snapshots['qvel'])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('depth, cap, speed', [
    (-1, 4, 0), (0, 4, 0), (0.0625, 4, 0), (0.125, 4, 0),
    (0.625, 4, 2), (1.125, 4, 4), (3, 0.5, 0.5), (1, 0, 0),
])
def test_single_contact(dtype, depth, cap, speed):
    scene = _scene(dtype)
    scene['penetration'].fill(depth)
    scene['max_speed'] = cap
    scene['response'][0, 0, :2, 0] = [-0.5, 1.5]
    bias, impulse, pseudo, corrected, _ = _run(scene)
    np.testing.assert_array_equal(bias, [[speed]])
    np.testing.assert_array_equal(impulse, [[speed / 2]])
    expected = np.zeros_like(pseudo)
    expected[0, :, 0] = [-speed / 4, 3 * speed / 4, 0]
    np.testing.assert_array_equal(pseudo, expected)
    pose = scene['qpos'].copy()
    pose[..., :3] += expected[..., :3] / 8
    np.testing.assert_array_equal(corrected, pose)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_physical_velocity_is_not_a_seed(dtype):
    scene = _scene(dtype, 3)
    scene['qvel'].fill(0)
    scene['qvel'][:, 1, 0] = [-50, 0, 50]
    _, impulse, pseudo, corrected, _ = _run(scene)
    np.testing.assert_array_equal(impulse, np.ones((3, 1)))
    np.testing.assert_array_equal(pseudo[..., 0], [[-1, 1, 0]] * 3)
    np.testing.assert_array_equal(corrected[..., 0], [[-1.125, 2.125, 3]] * 3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [1, 2])
def test_fixed_bodies(dtype, fixed):
    scene = _scene(dtype)
    scene['response'][:, :, :fixed] = 0
    bias, impulse, pseudo, corrected, _ = _run(scene)
    speed = 2 if fixed == 1 else 0
    np.testing.assert_array_equal(bias, [[speed]])
    np.testing.assert_array_equal(impulse, [[speed]])
    np.testing.assert_array_equal(pseudo[..., 0], [[0, speed, 0]])
    np.testing.assert_array_equal(corrected[:, :fixed], scene['qpos'][:, :fixed])


def _reference(efc_J, response, penetration, slop, efc_active, qpos, qvel, dt, beta, max_speed, iterations):
    normal, mass, depth, gap, pose = (array.astype(np.float64) for array in
                                      (efc_J, response, penetration, slop, qpos))
    bias = np.zeros_like(depth)
    impulse = np.zeros_like(depth)
    pseudo = np.zeros(qvel.shape, np.float64)
    for env in range(len(depth)):
        rows = np.flatnonzero(efc_active[env] & (depth[env] > gap[env]))
        jac = normal[env, rows].reshape(len(rows), qvel[env].size)
        columns = mass[env, rows].reshape(jac.shape).T
        block = jac @ columns
        for index, row in enumerate(rows):
            if block[index, index] > 0:
                bias[env, row] = min(max_speed, (depth[env, row] - gap[env, row]) * beta / dt)
        for _ in range(iterations):
            for index, row in enumerate(rows):
                if block[index, index] > 0:
                    other = sum(block[index, col] * impulse[env, slot]
                                for col, slot in enumerate(rows) if col != index)
                    impulse[env, row] = max(0, (bias[env, row] - other) / block[index, index])
        pseudo[env] = (columns @ impulse[env, rows]).reshape(qvel[env].shape)
        for body, velocity in enumerate(pseudo[env]):
            pose[env, body, :3] += dt * velocity[:3]
            if np.any(velocity[3:]):
                mujoco.mju_quatIntegrate(pose[env, body, 3:], velocity[3:], dt)
    return bias, impulse, pseudo, pose


def _compare(scene):
    bias, impulse, pseudo, pose = _reference(**scene)
    actual = _run(scene)
    np.testing.assert_array_equal(actual[0], bias)
    np.testing.assert_array_equal(actual[1], impulse)
    np.testing.assert_array_equal(actual[2], pseudo)
    testing.assert_fields({'qpos': actual[3]}, {'qpos': pose}, 'integrate_euler', dtype=scene['qpos'].dtype)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_shared_body_chain(dtype, nenv, iterations):
    scene = _scene(dtype, nenv, 3)
    scene['iterations'] = iterations
    scene['efc_J'][:, 2, :, 0] = [0, -1, 1]
    scene['efc_J'][1::2, 2] *= -1
    scene['response'][:] = scene['efc_J']
    scene['penetration'][:, 0] = (np.arange(nenv) % 8 + 2) / 16
    scene['penetration'][-1, 0] = 0.375
    scene['efc_active'][:, 1] = False
    scene['efc_active'][2::5, :] = False
    for key in ('efc_J', 'response', 'penetration', 'slop'):
        scene[key][~scene['efc_active']] = np.nan
    _compare(scene)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [1, 3])
def test_off_center_contacts(dtype, iterations):
    scene = _scene(dtype, rows=3)
    scene['iterations'] = iterations
    scene['efc_J'][0, :, 1, 5] = [-1, 1, 1]
    scene['efc_J'][0, 1:, :, 0] = 0
    scene['efc_J'][0, 1:, :2, 1] = [-1, 1]
    scene['response'][:] = scene['efc_J']
    scene['response'][:, :, 0] = 0
    scene['penetration'][0] = [0.625, 0.375, -0.25]
    _, impulse, pseudo, _, _ = _compare(scene)
    if iterations == 1:
        np.testing.assert_array_equal(impulse, [[1, 1, 0]])
        np.testing.assert_array_equal(pseudo[0, 1], [1, 1, 0, 0, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_accumulated_impulse(dtype):
    scene = _scene(dtype, rows=2)
    scene['penetration'][0] = [0.375, 0.875]
    first = _compare(scene)
    np.testing.assert_array_equal(first[1], [[0.5, 1]])
    scene['iterations'] = 2
    second = _compare(scene)
    np.testing.assert_array_equal(second[1], [[0, 1.5]])
    np.testing.assert_array_equal(second[2][0, :, 0], [-1.5, 1.5, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('second_depth', [-0.25, 0.375])
def test_two_frames_local_rotation(dtype, second_depth):
    scene = _scene(dtype)
    scene['qpos'][0, 1, 3:] = [0.5, -0.5, 0.5, 0.5]
    scene['efc_J'][0, 0, 1, 5] = -1
    scene['response'][:] = scene['efc_J']
    scene['response'][0, 0, 0] = 0
    _, _, pseudo, pose, velocity = _compare(scene)
    np.testing.assert_array_equal(pseudo[0, 1], [1, 0, 0, 0, 0, -1])
    scene.update(qpos=pose, qvel=velocity)
    scene['penetration'].fill(second_depth)
    second = _compare(scene)
    if second_depth < 0:
        np.testing.assert_array_equal(second[2], 0)
        np.testing.assert_array_equal(second[3], pose)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_rows(dtype):
    scene = _scene(dtype, 7, 0)
    bias, impulse, pseudo, corrected, _ = _run(scene)
    assert bias.shape == impulse.shape == (7, 0)
    np.testing.assert_array_equal(pseudo, 0)
    np.testing.assert_array_equal(corrected, scene['qpos'])


@dataclass(frozen=True)
class Ports:
    efc_J: np.ndarray
    response: np.ndarray
    penetration: np.ndarray
    slop: np.ndarray
    efc_active: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    bias: np.ndarray
    impulse: np.ndarray
    pseudo_velocity: np.ndarray

    replace = replace

    @property
    def nenv(self):
        return len(self.qpos)

    @property
    def dtype(self):
        return self.qpos.dtype


def _kernel_scene(nenv, rows=3, bodies=3):
    rng = np.random.default_rng(126 + nenv)
    normal = rng.normal(size=(nenv, rows, bodies, 6)).astype(np.float32)
    response = normal * rng.uniform(.25, 1.5, (nenv, 1, bodies, 6)).astype(np.float32)
    response[:, :, -1] = 0
    depth = rng.uniform(.15, .9, (nenv, rows)).astype(np.float32)
    pose = rng.standard_normal((nenv, bodies, 7), dtype=np.float32)
    pose[..., 3:] /= np.linalg.norm(pose[..., 3:], axis=-1, keepdims=True)
    velocity = rng.standard_normal((nenv, bodies, 6), dtype=np.float32)
    return Ports(normal, response, depth, np.float32(.125), np.ones_like(depth, bool), pose, velocity,
                 np.full_like(depth, np.nan), np.full_like(depth, np.nan), np.full_like(velocity, np.nan))


def _compiled(kernel, data, folder):
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_allocation_dump(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    batches = []
    for index, args in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        with patch.object(compiled, '_compile_bir_to_neff', with_allocation_dump):
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
        batches.append(dict(zip(kernel.output_names, outputs, strict=True)))
    assert len(batches) == (data.nenv + 127) // 128
    results = {}
    for name in kernel.writes:
        shape = getattr(data, name).shape
        if name not in kernel.output_names:
            assert shape[1] == 0
            results[name] = np.empty(shape, np.float32)
        else:
            results[name] = np.concatenate([batch[name] for batch in batches])[:data.nenv].reshape(shape)
    return data.replace(**results)


def _kernel_compare(name, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    if not actual.size:
        return
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    ratio = np.zeros(expected.shape, np.float64)
    values = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - values) / (np.abs(values) + 1)
    location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, location, ratio.max())


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_split_impulse import kernel as pgs_split_impulse

    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')

    def check(data, iterations=2, stage='first'):
        controls = dict(dt=.125, beta=.5, max_speed=2., iterations=iterations)
        rows, bodies = data.efc_J.shape[1:3]
        kernel = pgs_split_impulse.build(rows=rows, bodies=bodies, **controls)
        assert kernel.writes == ('bias', 'impulse', 'pseudo_velocity', 'qpos', 'qvel')
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        inputs = {name: np.copy(getattr(data, name)) for name in kernel.reads}
        if request.param == 'level1':
            with _testing.simulator_only():
                result = kernel.simulate(data)
        else:
            result = _compiled(kernel, data, tmp_path / stage)
        for name, original in inputs.items():
            np.testing.assert_array_equal(getattr(data, name), original)
        expected = reference(**inputs, **controls)
        for name, target in zip(kernel.writes, expected, strict=True):
            _kernel_compare(name, getattr(result, name), target)
        np.testing.assert_array_equal(result.qvel.view(np.uint32), data.qvel.view(np.uint32))
        still = (expected[2] == 0).all(axis=-1)
        for actual, target in ((result.pseudo_velocity, expected[2]), (result.qpos, expected[3])):
            np.testing.assert_array_equal(actual[still].view(np.uint32), target[still].view(np.uint32))
        for actual, target in zip((result.bias, result.impulse), expected[:2], strict=True):
            np.testing.assert_array_equal(actual[expected[0] == 0], target[expected[0] == 0])
        return result

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_eccentric_chain(run, nenv):
    data = _kernel_scene(nenv)
    data.efc_active[1::2, 1] = False
    data.penetration[-1, 0] = 1.
    result = run(data)
    assert result.bias[-1, 0] == 2.
    assert np.all(np.any(result.pseudo_velocity[..., 3:] != 0, axis=(1, 2)))
    for env, body in np.ndindex(nenv, 2):
        quat = data.qpos[env, body, 3:].astype(np.float64)
        mujoco.mju_quatIntegrate(quat, result.pseudo_velocity[env, body, 3:].astype(np.float64), .125)
        np.testing.assert_allclose(result.qpos[env, body, 3:], quat, atol=16 * np.finfo(np.float32).eps, rtol=0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_order_and_release(run, nenv):
    data = _kernel_scene(nenv, 2, 2)
    data.efc_J.fill(0)
    data.efc_J[:, :, 0, 0] = 1
    data.efc_J[:, 1, 0, 1] = 1
    data.response[:] = data.efc_J
    data.penetration[:] = [.25, .625]
    first = run(data, 1)
    np.testing.assert_array_equal(first.impulse, np.tile([.5, .75], (nenv, 1)))
    np.testing.assert_array_equal(first.pseudo_velocity[:, 0, :2], np.tile([1.25, .75], (nenv, 1)))
    second = run(data, 2, 'release')
    np.testing.assert_array_equal(second.impulse, np.tile([0., 1.], (nenv, 1)))
    swapped = data.replace(**{name: getattr(data, name)[:, ::-1] for name in
                              ('efc_J', 'response', 'penetration', 'efc_active')})
    reverse = run(swapped, 1, 'swapped')
    np.testing.assert_array_equal(reverse.impulse, np.tile([1., 0.], (nenv, 1)))
    np.testing.assert_array_equal(reverse.pseudo_velocity[:, 0, :2], np.ones((nenv, 2)))
    np.testing.assert_array_equal(reverse.qpos[:, :, 3:], data.qpos[:, :, 3:])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_disabled_and_nonfinite(run, nenv):
    data = _kernel_scene(nenv, 5)
    data.efc_active[:, 0] = False
    data.efc_J[:, 0] = np.nan
    data.response[:, 0] = np.inf
    data.penetration[:, :3] = [np.nan, .125, -.25]
    data.response[:, 3] = 0
    data.qvel[-1, 0, :3] = [np.nan, np.inf, -np.inf]
    result = run(data.replace(slop=np.full_like(data.penetration, .125)))
    assert np.all(result.bias[:, :4] == 0) and np.all(result.impulse[:, 4] > 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_restart(run, nenv):
    data = _kernel_scene(nenv)
    first = run(data)
    assert np.any(first.pseudo_velocity != 0)
    second = run(first.replace(efc_active=np.zeros_like(data.efc_active)), stage='next')
    assert not second.impulse.any() and not second.pseudo_velocity.any()
    np.testing.assert_array_equal(second.qpos, first.qpos)


@pytest.mark.simulator
@pytest.mark.parametrize('rows,iterations', [(0, 2), (1, 0)])
def test_no_sweeps(run, rows, iterations):
    data = _kernel_scene(7, rows)
    result = run(data, iterations)
    assert np.all(result.bias > 0) and not result.impulse.any() and not result.pseudo_velocity.any()
    np.testing.assert_array_equal(result.qpos, data.qpos)
