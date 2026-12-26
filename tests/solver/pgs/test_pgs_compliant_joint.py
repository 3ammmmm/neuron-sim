"""Closed-form spring impulses and a scalar row-space reference, then the same compliant rows in NKI and in a reusable scheduled trn2 program."""

import subprocess
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_compliant_joint.reference import pgs_compliant_joint
from neuron_sim.solver.pgs.pgs_compliant_joint.reference import pgs_compliant_joint as reference
from neuron_sim.types import make_data_class
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _anchors(dtype, nenv):
    jac = np.zeros((nenv, 2, 3, 6), dtype=dtype)
    jac[:, 0, 0, 3] = -1
    jac[:, 0, 1, 3] = 1
    jac[:, 0, 1, :3] = np.cross([0, -1, 0], [1, 0, 0])
    jac[:, 1, 1, 3] = -1
    jac[:, 1, 2, 3] = 1
    response = jac.copy()
    response[:, :, 0] = 0
    response[:, :, 1, 2] *= 2
    response[:, :, 2, 3] *= 2
    return jac, response


@pytest.mark.parametrize('step, spring, damper, error, speed', [
    (0.25, 8, 2, 0.75, 4), (0.5, 8, 2, 0.75, 4),
    (0.25, 16, 0, -0.5, 0), (0.25, 0, 4, 2, -3),
    (0.25, 0, 0, 1, 2), (0.25, 8, 2, 0, 0),
])
def test_single_closed_form(dtype, step, spring, damper, error, speed):
    jac, response = _anchors(dtype, 1)
    velocity = np.zeros((1, 3, 6), dtype=dtype)
    velocity[0, 1, 2] = speed
    position = np.array([[error]], dtype=dtype)
    result = pgs_compliant_joint(
        velocity, jac[:, :1], response[:, :1], position, np.full_like(position, spring),
        np.full_like(position, damper), np.ones_like(position, bool), step, 4,
    )
    drag = step * damper + step**2 * spring
    root = -(step * spring * error + drag * speed) / (1 + 3 * drag)
    expected = np.zeros_like(velocity)
    expected[0, 1, 2] = speed + 2 * root
    expected[0, 1, 3] = root
    np.testing.assert_array_equal(result.impulse, [[root]])
    np.testing.assert_array_equal(result.round_delta, [[[root], [0], [0], [0]]])
    np.testing.assert_array_equal(result.cvel, expected)


def _batch(dtype, nenv):
    jac, response = _anchors(dtype, nenv)
    rng = np.random.default_rng(83)
    velocity = rng.integers(-12, 13, (nenv, 3, 6)).astype(dtype) / 8
    position = rng.integers(-8, 9, (nenv, 2)).astype(dtype) / 8
    step = np.resize(np.array([0.25, 0.125], dtype=dtype), nenv)
    spring = np.array([2, 4], dtype=dtype) / step[:, None]
    damper = 1 / step[:, None] - step[:, None] * spring
    if dtype == np.float32:
        step[::3] = 0.17
        damper[::3] += 0.31
    active = np.ones_like(position, bool)
    active[1::7, 0] = False
    active[2::7, 1] = False
    active[3::7] = False
    response[4::7] = 0
    jac[~active] = response[~active] = position[~active] = np.nan
    return velocity, jac, response, position, spring, damper, active, step


def _scalar(velocity, position, spring, damper, active, step, iterations):
    """Eliminate each unknown in the impulse system with J M^-1 J.T = [[3,-1],[-1,3]]."""
    free = (velocity[1, 2] + velocity[1, 3] - velocity[0, 3], velocity[2, 3] - velocity[1, 3])
    history = np.zeros((iterations + 1, 2))
    for sweep in range(1, iterations + 1):
        history[sweep] = history[sweep - 1]
        for row in range(2):
            if active[row]:
                drag = step * damper[row] + step**2 * spring[row]
                rhs = drag * (history[sweep, 1 - row] - free[row]) - step * spring[row] * position[row]
                history[sweep, row] = rhs / (1 + 3 * drag)
    first, second = history[-1]
    exit_vel = velocity.copy()
    exit_vel[1, 2] += 2 * first
    exit_vel[1, 3] += first - second
    exit_vel[2, 3] += 2 * second
    return history, exit_vel


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_shared_velocity(dtype, nenv, iterations, record_property):
    inputs = _batch(dtype, nenv)
    for array in inputs:
        array.flags.writeable = False
    velocity, _, _, position, spring, damper, active, step = inputs
    live = active.copy()
    live[4::7] = False
    reference = [array.astype(float) for array in (velocity, position, spring, damper)]
    history, exit_vel = map(np.stack, zip(*[
        _scalar(*env, iterations) for env in zip(*reference, live, step.astype(float), strict=True)
    ], strict=True))
    result = pgs_compliant_joint(*inputs, iterations)
    expected = history[:, -1], np.diff(history, axis=1), exit_vel
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            scale = abs(target) + 1
            if name == 'round_delta':
                rounds = np.arange(1, iterations + 1)[None, :, None]
                scale = rounds * (abs(history[:, 1:]) + abs(history[:, :-1]) + 1)
            ratio = abs(actual - target) / (16 * np.finfo(np.float32).eps * scale)
            record_property(name, float(ratio.max(initial=0)))
            assert np.all(ratio <= 1)
    np.testing.assert_array_equal(result.impulse[~live], 0)
    np.testing.assert_array_equal(result.round_delta.swapaxes(1, 2)[~live], 0)
    np.testing.assert_array_equal(result.cvel[:, 0], velocity[:, 0])
    idle = ~live.any(axis=1)
    np.testing.assert_array_equal(result.cvel[idle], velocity[idle])


def test_last_environment_isolated(dtype):
    inputs = _batch(dtype, 129)
    before = pgs_compliant_joint(*inputs, 3)
    inputs[3][-1, 0] += 5
    after = pgs_compliant_joint(*inputs, 3)
    for original, changed in zip(before, after, strict=True):
        np.testing.assert_array_equal(original[:-1], changed[:-1])
        assert not np.array_equal(original[-1], changed[-1])


PORTS = ('cvel', 'efc_J', 'response', 'efc_pos', 'stiffness', 'damping', 'efc_active', 'timestep')
Data = make_data_class((*PORTS, 'impulse', 'round_delta'))


def _compiled(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]

    def launch(*args):
        if not work.exists():
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                outputs, _, counts = compile_program(kernel, args, folder)
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            return outputs
        program, = work.glob('bir_debug.*after-hbm_usage*.json')
        for name, value in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return launch


def _runner(level, folder, rows, iterations, bodies=3):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_compliant_joint import kernel as pgs_compliant_joint

    kernel = pgs_compliant_joint.build(rows=rows, bodies=bodies, iterations=iterations)
    assert kernel.reads == PORTS and kernel.writes == ('impulse', 'round_delta', 'cvel')
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    launch = kernel.simulate_batch if level == 'nki' else _compiled(kernel, folder)

    def run(inputs):
        nenv = len(inputs[0])
        data = Data(nenv, np.float32, *inputs, np.empty_like(inputs[3]), np.empty((nenv, iterations, rows), np.float32))
        witness = _testing.simulator_only() if level == 'nki' else nullcontext()
        with witness, patch.object(kernel, 'simulate_batch', wraps=launch) as launches:
            actual = kernel.simulate(data)
        assert launches.call_count == (nenv + 127) // 128
        _check(actual, data, reference(*inputs, iterations))
        return actual

    return run


def _check(actual, data, expected):
    for name, target in zip(expected._fields, expected, strict=True):
        result = getattr(actual, name)
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        scale = 1 + abs(target.astype(float))
        if name == 'round_delta':
            history = np.cumsum(target, axis=1, dtype=float)
            scale = (1 + abs(history) + abs(history - target)) * np.arange(1, target.shape[1] + 1)[None, :, None]
        error = abs(result.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        assert np.all(ratio <= 1), (name, ratio.max())
    idle = ~data.efc_active | ~data.response.any(axis=(2, 3)) | ((data.stiffness == 0) & (data.damping == 0))
    np.testing.assert_array_equal(actual.impulse[idle], 0)
    np.testing.assert_array_equal(actual.round_delta.swapaxes(1, 2)[idle], 0)
    np.testing.assert_array_equal(actual.cvel[:, 0], data.cvel[:, 0])
    np.testing.assert_array_equal(actual.cvel[idle.all(axis=1)], data.cvel[idle.all(axis=1)])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('nenv,iterations', [(1, 0), (1, 1), (7, 1), (7, 5), (129, 5)])
def test_kernel_shared_velocity(level, tmp_path, nenv, iterations):
    inputs = _batch(np.float32, nenv)
    if nenv > 1:
        inputs[4][5] = 0
        inputs[5][5, 0] = 0
        inputs[5][6] = 0
    result = _runner(level, tmp_path, 2, iterations)(inputs)
    if not iterations:
        np.testing.assert_array_equal(result.cvel, inputs[0])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_accumulated_impulse(level, tmp_path):
    velocity, jac, response, *_ = _batch(np.float32, 1)
    velocity.fill(0)
    velocity[0, 1, 2] = 4
    position = np.array([[0.75]], np.float32)
    inputs = (velocity, jac[:, :1], response[:, :1], position, np.full_like(position, 8),
              np.full_like(position, 2), np.ones_like(position, bool), np.array([0.25], np.float32))
    result = _runner(level, tmp_path, 1, 4)(inputs)
    np.testing.assert_array_equal(result.impulse, [[-1.375]])
    np.testing.assert_array_equal(result.round_delta, [[[-1.375], [0], [0], [0]]])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_dense_rows(level, tmp_path):
    rng = np.random.default_rng(183)
    velocity = rng.uniform(-1, 1, (7, 4, 6)).astype(np.float32)
    jac = rng.uniform(-1, 1, (7, 3, 4, 6)).astype(np.float32)
    response = jac * rng.uniform(0.25, 2, (7, 1, 4, 6)).astype(np.float32)
    response[:, :, 0] = 0
    active = np.ones((7, 3), bool)
    active[::2, 1] = False
    inputs = (velocity, jac, response, rng.uniform(-0.5, 0.5, (7, 3)).astype(np.float32),
              rng.uniform(1, 50, (7, 3)).astype(np.float32), rng.uniform(1, 5, (7, 3)).astype(np.float32),
              active, np.full(7, 0.0625, np.float32))
    _runner(level, tmp_path, 3, 3, bodies=4)(inputs)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_reuse_last_env(level, tmp_path):
    inputs = _batch(np.float32, 129)
    run = _runner(level, tmp_path, 2, 3)
    before = run(inputs)
    inputs[7][-1] = 0.075
    inputs[4][-1, 0] *= 3
    inputs[5][-1, 0] += 2
    inputs[6][-1, 1] = True
    inputs[1][-1, 1] = inputs[1][0, 1]
    inputs[2][-1, 1] = inputs[2][0, 1]
    inputs[3][-1, 1] = 0.5
    after = run(inputs)
    for name in ('impulse', 'round_delta', 'cvel'):
        original, changed = getattr(before, name), getattr(after, name)
        np.testing.assert_array_equal(original[:-1], changed[:-1])
        assert not np.array_equal(original[-1], changed[-1])
