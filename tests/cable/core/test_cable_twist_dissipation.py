"""Analytic rotors and independent material-frame checks for viscous twist.

Compare both device execution paths to all twist dissipation reference fields.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_twist_dissipation.reference import run
from neuron_sim.cable.core.cable_twist_dissipation import reference as numpy_ref
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(name, actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('speeds,inverse,fixed,damping,dt', [
    ((-2, 2), (1, 1), (False, False), 2, 0.25),
    ((3, -1), (0.25, 2), (False, False), 0.5, 0.125),
    ((2, 2), (1, 2), (False, False), 3, 1),
    ((0, 0), (1, 2), (False, False), 3, 1),
    ((0, 3), (1, 0.5), (True, False), 2, 0.25),
    ((1, -2), (0.25, 1), (False, True), 1, 0.5),
    ((2, 1), (1, 1), (True, True), 3, 0.25),
    ((1, 0), (0, 2), (False, False), 2, 0.5),
    ((1, 3), (1, 2), (False, False), 0, 0.125),
    ((1, 3), (1, 2), (False, False), 2, 0),
    ((-1, 2), (1, 2), (False, False), 32, 8),
    ((1, -1), (1, 2), (False, False), 1, 2**-25),
])
def test_rotors(dtype, speeds, inverse, fixed, damping, dt):
    position = np.array([[[0, 0, 0], [0, 0, 2], [0, 0, 3]]], dtype)
    omega = np.array([[[1, 2, speeds[0]], [-3, 1, speeds[1]]]], dtype)
    result = run(position, [[0, 1], [1, 2]], [[1, 0, 0], [0, 1, 0]], omega,
                 damping, inverse, [10, 12, 14], [1, 4, 2], dt, fixed)
    locked = np.asarray(fixed) | (np.asarray(inverse) == 0)
    mobility = np.where(locked, 0, inverse)
    difference = speeds[1] - speeds[0]
    moment = damping * difference
    load = np.array([[[0, 0, moment], [0, 0, -moment]]], dtype)
    power = -np.dot(load[0, :, 2], speeds)
    np.testing.assert_array_equal(result.frame_valid, [[True, True]])
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])
    np.testing.assert_array_equal(result.relative_spin, [[0, difference, 0]])
    np.testing.assert_array_equal(result.edge_torque, load, strict=True)
    np.testing.assert_array_equal(result.hinge_torque, [[[0, 0, 0], [0, 0, moment], [0, 0, 0]]])
    np.testing.assert_array_equal(result.reaction, np.where(locked[:, None], -load, 0), strict=True)
    np.testing.assert_array_equal(result.power, [[0, power, 0]])
    expected = omega.astype(np.float64)
    if mobility.sum():
        remaining = difference * math.exp(-damping * mobility.sum() * dt)
        center = (mobility[1] * speeds[0] + mobility[0] * speeds[1]) / mobility.sum()
        expected[0, :, 2] = center + np.array([-mobility[0], mobility[1]]) * remaining / mobility.sum()
        heat = (difference**2 - remaining**2) / (2 * mobility.sum())
    else:
        heat = power * dt
    check('next_omega', result.next_omega, expected, dtype)
    check('heat', result.heat, [[0, heat, 0]], dtype)
    check('next_temperature', result.next_temperature, [[10, 12 + heat / 4, 14]], dtype)
    np.testing.assert_array_equal(result.next_omega[:, locked], omega[:, locked], strict=True)
    np.testing.assert_array_equal(result.next_omega[..., :2], omega[..., :2], strict=True)
    if not power * dt:
        np.testing.assert_array_equal(result.next_omega, omega, strict=True)
        np.testing.assert_array_equal(result.heat, 0)
        np.testing.assert_array_equal(result.next_temperature, [[10, 12, 14]])
    else:
        assert result.heat[0, 1] > 0


def test_common_rotation(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 2]]], dtype)
    material = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    omega = np.array([[[2, 3, 1], [3, 1, 2], [1, 2, 3]]], dtype)
    result = run(position, [[0, 1], [1, 2], [2, 3]], material, omega, 2, 1, 20, 2, 1)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, True, False]])
    for field in result[2:8]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.next_omega, omega, strict=True)
    np.testing.assert_array_equal(result.next_temperature, 20)


def test_disconnected_sections(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]]], dtype)
    omega = np.array([[[1, -0., 3], [0, 2, -1]]], dtype)
    temperature = np.array([[12, -0., 4, 7]], dtype)
    result = run(position, [[0, 1], [2, 3]], [0, 0, 1], omega, 2, 1, temperature, 3, 0.5)
    np.testing.assert_array_equal(result.frame_valid, True)
    np.testing.assert_array_equal(result.hinge_valid, False)
    for field in result[2:8]:
        np.testing.assert_array_equal(field, 0)
    assert result.next_omega.tobytes() == omega.tobytes()
    assert result.next_temperature.tobytes() == temperature.tobytes()


def basis(tangent, material):
    normal = material - tangent * (tangent @ material)
    normal /= np.linalg.norm(normal)
    return np.column_stack((normal, np.cross(tangent, normal), tangent))


def reference(position, material, omega, damping, inverse, temperature, capacity, dt, fixed):
    tangent = np.diff(position, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    frames = [basis(axis, seed) for axis, seed in zip(tangent, material, strict=True)]
    world = np.array([frame @ speed for frame, speed in zip(frames, omega, strict=True)])
    current = world.copy()
    spin, power, heat = np.zeros((3, len(position)))
    moment = np.zeros_like(position)
    load = np.zeros_like(omega)
    for node in range(1, len(position) - 1):
        left, right = node - 1, node
        first, second = tangent[left], tangent[right]
        angle = math.acos(first @ second)
        bisector = math.sin(angle / 2) / math.sin(angle) * (first + second)
        scale = 1 / math.cos(angle / 2)
        spin[node] = scale * (bisector @ world[right] - bisector @ world[left])
        moment[node] = damping[node] * spin[node] * scale * bisector
        load[left] += moment[node]
        load[right] -= moment[node]
        power[node] = moment[node] @ (world[right] - world[left])
        speed = bisector @ (current[right] - current[left])
        weight = sum(inverse[edge] for edge in (left, right) if not fixed[edge])
        final = speed * math.exp(-weight * damping[node] * scale**2 * dt)
        heat[node] = (speed**2 - final**2) / (2 * weight)
        for edge, sign in ((left, 1), (right, -1)):
            if not fixed[edge]:
                current[edge] += sign * inverse[edge] / weight * (speed - final) * bisector
    updated = np.array([frame.T @ speed for frame, speed in zip(frames, current, strict=True)])
    return spin, moment, load, np.where(fixed[:, None], -load, 0), power, heat, updated, temperature + heat / capacity


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_bent_chain(dtype, nenv):
    rng = np.random.default_rng(4107)
    position = np.array([[0, 0, 0], [1, 0, 0], [1.5, 1, 0], [1.5, 1.5, 1], [2.5, 1.5, 1.5]])
    material = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
    inputs = [position @ rotation, (material + rng.uniform(-0.25, 0.25, (nenv, 4, 3))) @ rotation,
              rng.uniform(-1, 1, (nenv, 4, 3)), rng.uniform(0.2, 1, (nenv, 5)),
              rng.uniform(0.25, 2, (nenv, 4)), rng.uniform(5, 30, (nenv, 5)),
              rng.uniform(0.5, 2, (nenv, 5)), rng.uniform(0.05, 0.5, nenv)]
    inputs = [value.astype(dtype) for value in inputs]
    fixed = np.zeros((nenv, 4), bool)
    fixed[::2, 2] = True
    expected = [reference(*(value[env].astype(np.float64) for value in inputs), fixed[env]) for env in range(nenv)]
    order = [2, 0, 3, 1]
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])[order]
    position, material, omega, damping, inverse, temperature, capacity, dt = inputs
    result = run(position, edges, material[:, order], omega[:, order], damping, inverse[:, order],
                 temperature, capacity, dt, fixed[:, order])
    np.testing.assert_array_equal(result.frame_valid, np.ones_like(fixed))
    np.testing.assert_array_equal(result.hinge_valid, np.tile([False, True, True, True, False], (nenv, 1)))
    for name, values in zip(result._fields[2:], zip(*expected, strict=True), strict=True):
        target = np.stack(values)
        if name in ('edge_torque', 'reaction', 'next_omega'):
            target = target[:, order]
        check(name, getattr(result, name), target, dtype)
    np.testing.assert_array_equal(result.next_omega[fixed[:, order]], omega[:, order][fixed[:, order]], strict=True)
    assert np.all(result.heat >= 0)


@pytest.mark.parametrize('end,seed,valid', [
    ([1, 0, 0], [0, 1, 0], False), ([0, 0, 0], [0, 1, 0], True), ([2, 0, 0], [1, 0, 0], False),
])
def test_disabled_hinge(dtype, end, seed, valid):
    position = np.array([[[0, 0, 0], [1, 0, 0], end]], dtype)
    omega = np.array([[[1, 2, 3], [3, 2, -1]]], dtype)
    result = run(position, [[0, 1], [1, 2]], [[0, 1, 0], seed], omega, 1, 2, 20, 4, 0.5)
    np.testing.assert_array_equal(result.frame_valid, [[True, valid]])
    np.testing.assert_array_equal(result.hinge_valid, False)
    for field in result[2:8]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.next_omega, omega, strict=True)
    np.testing.assert_array_equal(result.next_temperature, 20)


EDGES = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
CASES = [('common', 1), ('rigid', 7), ('opposite', 7), ('bent', 7), ('material', 7), ('clamped', 7), ('locked', 1),
         ('disabled', 7), ('fold', 7), ('tiny', 7), ('stiff', 7), ('tail', 129)]


def _inputs(case, nenv):
    def batch(value):
        return np.repeat(np.array(value, np.float32)[None], nenv, axis=0)

    position = batch([[0, 0, 0], [1, 0, 0], [2, 1, 0], [2, 2, 1], [3, 2, 2]])
    material = batch([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
    omega = batch([[.5, -.25, 1], [1, .5, -.5], [.25, .75, -.75], [-.5, .25, .75]])
    damping = batch([0, .25, 1.5, .75, 0])
    inverse = batch([.75, 1, 2, .5])
    temperature = batch([10, 20, 30, 40, 50])
    capacity = batch([1, 2, 3, 4, 5])
    dt = np.linspace(.02, .25, nenv, dtype=np.float32)
    fixed = np.zeros_like(inverse, bool)
    omega[:, 0, 2] += np.arange(nenv, dtype=np.float32) / 128
    if case in ('common', 'opposite'):
        position[:] = np.arange(5)[:, None] * np.array([1, 0, 0])
        material[:] = [0, 1, 0]
        omega[:] = [.25, -.5, 1]
        if case == 'opposite':
            omega[:, 3, 2] = -1
    elif case == 'rigid':
        position[:] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]]
        omega[:] = [[1, 2, 3], [2, 3, 1], [2, 3, 1], [3, 1, 2]]
    elif case == 'material':
        material[:, 0] = [0, 1, -1]
        material[::2, 3] = [1, -1, .5]
    elif case == 'clamped':
        fixed[:, 3] = True
        inverse[:, 2] = 0
    elif case == 'locked':
        fixed[:] = True
    elif case == 'disabled':
        dt[0] = 0
        damping[1, :] = 0
        material[2, 1] = [1, 0, 0]
        position[3, 3] = position[3, 2]
        material[4, 3] = 0
    elif case == 'fold':
        position[:, 2] = position[:, 0]
    elif case == 'tiny':
        dt *= 1.e-6
    elif case == 'stiff':
        dt *= 100
    elif case == 'tail':
        position[-1, 2] = [1, 1, .5]
        material[-1, 0] = [0, 1, 0]
        fixed[-1, 0] = True
        capacity[-1, 2] = .25
    return position, material, omega, damping, inverse, temperature, capacity, dt, fixed


def _check(actual, inputs, case):
    expected = numpy_ref.run(inputs[0], EDGES, *inputs[1:])
    assert actual._fields == expected._fields
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == np.bool_:
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all()
        reference = target.astype(np.float64)
        error = np.abs(value - reference) / (1 + np.abs(reference))
        ratio = error.max() / (16 * np.finfo(np.float32).eps)
        env = np.unravel_index(error.argmax(), error.shape)[0]
        assert ratio <= 1, (case, name, env, ratio)
    clamped = inputs[-1] | (inputs[4] == 0) | ~expected.frame_valid | (inputs[-2][:, None] == 0)
    clamped |= (inputs[3] == 0).all(axis=1)[:, None]
    if case in ('common', 'rigid'):
        clamped[:] = True
        for value in actual[2:8]:
            np.testing.assert_array_equal(value, 0.)
    cold = expected.heat == 0
    for value, source, mask in ((actual.next_omega, inputs[2], clamped), (actual.next_temperature, inputs[5], cold)):
        np.testing.assert_array_equal(value[mask].view(np.uint32), source[mask].view(np.uint32))
    np.testing.assert_array_equal(actual.reaction[~clamped], 0.)
    for value in (actual.relative_spin, actual.hinge_torque, actual.power, actual.heat):
        np.testing.assert_array_equal(value[~expected.hinge_valid], 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    import nki

    from neuron_sim.cable.core.cable_twist_dissipation import kernel as cable

    inputs = _inputs(case, nenv)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulator, \
            patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
        actual = cable.run(inputs[0], EDGES, *inputs[1:])
    assert simulator.call_count == (nenv + 127) // 128
    _check(actual, inputs, case)


@pytest.mark.simulator
@pytest.mark.parametrize('edges', [np.empty((0, 2), int), np.array([[0, 1], [2, 3]])])
def test_nki_no_hinges(edges):
    from neuron_sim.cable.core.cable_twist_dissipation import kernel as cable

    position = _inputs('bent', 1)[0]
    args = (position, edges, [0, 0, 1], [1, -0., 3], 2, 1, -0., 3, .5)
    actual = cable.run(*args)
    for value, target in zip(actual, numpy_ref.run(*args), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
    assert actual.next_temperature.tobytes() == np.full((1, 5), -0., np.float32).tobytes()


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.cable.core.cable_twist_dissipation import kernel as cable
    from tests.support import compiled

    folder = tmp_path_factory.mktemp('twist-dissipation')
    kernel = cable.build(5, EDGES)
    data = SimpleNamespace(nenv=1, **dict(zip(kernel.reads, _inputs('common', 1), strict=True)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compiled.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                              artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0 and len(initial) == 10
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= 212984
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    files = [work / f'value_output_{index}-birsim.npy' for index in range(10)]

    def execute(inputs):
        data = SimpleNamespace(nenv=len(inputs[0]), **dict(zip(kernel.reads, inputs, strict=True)))
        batches = []
        for ports in kernel.batches(data):
            for name, port in zip(kernel.reads, ports, strict=True):
                np.save(work / f'{name}.npy', port)
            for path in files:
                path.unlink()
            result = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60)
            assert (result.stdout + result.stderr).count('bir_sim_0 finished') == 1
            batches.append([np.load(path) for path in files])
        outputs = []
        for index, parts in enumerate(zip(*batches, strict=True)):
            tile = np.concatenate(parts)[:data.nenv, 0]
            if index < 2:
                assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
                tile = tile.astype(bool)
            outputs.append(tile[..., 0] if tile.shape[-1] == 1 else tile)
        return cable.CableTwistDissipation(*outputs)

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(compiled, case, nenv):
    inputs = _inputs(case, nenv)
    _check(compiled(inputs), inputs, case)
