"""Replay external writes, dynamic reachability and first motion in event order.

Replay external records against the reference on the simulator and allocated trn2 graph.
"""

import math
import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_state_write import reference as sleep_state_write
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.sleep.sleep_state_write import reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _frame(dtype, nenv=1, nbody=1, links=()):
    rng = np.random.default_rng(835)
    shape = (nenv, nbody)

    def draw(width):
        return rng.normal(size=(*shape, width)).astype(dtype)

    quat = draw(4)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    state = SleepState(draw(3), quat, draw(6), 100 * draw(6), np.ones(shape, bool))
    edges = np.tile(np.array(links, np.int32).reshape(-1, 2), (nenv, 1, 1))
    return dict(state=state, quiet_time=rng.uniform(.5, 2, shape).astype(dtype), dynamic=np.ones(shape, bool),
                edges=edges, valid=np.ones(edges.shape[:2], bool), record_valid=np.ones(shape, bool),
                selected=np.zeros((*shape, 3), bool), xpos=draw(3), xquat=draw(4), qvel=draw(6),
                qacc=draw(6), dt=dtype(.125))


def _replay(state, quiet_time, dynamic, edges, valid, record_valid, selected, xpos, xquat, qvel, qacc, dt):
    written = SleepState(*(field.astype(float) for field in state[:4]), state.sleeping.copy())
    applied, rejected, wake = (np.zeros_like(dynamic) for _ in range(3))
    timers = quiet_time.copy()
    for env, row in enumerate(dynamic):
        neighbors = [set() for _ in row]
        for left, right in edges[env, valid[env]]:
            if row[left] and row[right]:
                neighbors[left].add(right)
                neighbors[right].add(left)
        for body in np.flatnonzero(row & record_valid[env]):
            key = env, body
            changes = {index: values[key].astype(float) for index, values in enumerate((xpos, xquat, qvel))
                       if selected[key][index]}
            if not changes:
                continue
            zero_quat = 1 in changes and not changes[1].any()
            if zero_quat or not all(np.isfinite(value).all() for value in changes.values()):
                rejected[key] = True
                continue
            if 1 in changes:
                changes[1] /= math.hypot(*changes[1])
            for index, value in changes.items():
                written[index][key] = value
            applied[key] = True
        pending = list(np.flatnonzero(applied[env]))
        while pending:
            body = pending.pop()
            if wake[env, body]:
                continue
            wake[env, body] = True
            timers[env, body] = 0
            written.sleeping[env, body] = False
            written.qacc_warmstart[env, body] = 0
            pending.extend(neighbors[body])

    advanced = SleepState(*(field.copy() for field in written))
    for key in zip(*np.nonzero(wake), strict=True):
        advanced.qacc_warmstart[key] = qacc[key]
        advanced.qvel[key] += float(dt) * qacc[key].astype(float)
        advanced.xpos[key] += float(dt) * advanced.qvel[key][:3]
        delta = np.array([1., 0., 0., 0.])
        mujoco.mju_quatIntegrate(delta, advanced.qvel[key][3:], float(dt))
        quat = written.xquat[key].copy()
        mujoco.mju_normalize4(quat)
        mujoco.mju_mulQuat(advanced.xquat[key], delta, quat)
    return applied, rejected, wake, timers, written, advanced


def _reference_check(frame):
    state = frame['state']
    inputs = [*state, *(value for name, value in frame.items() if name != 'state')]
    originals = [value.tobytes() for value in inputs]
    expected = _replay(**frame)
    actual = sleep_state_write.run(**frame)
    assert originals == [value.tobytes() for value in inputs]
    for got, want in zip(actual[:4], expected[:4], strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
    dtype = state.xpos.dtype
    for stage, wanted in zip(actual[4:], expected[4:], strict=True):
        for index, (got, want) in enumerate(zip(stage, wanted, strict=True)):
            assert got.dtype == state[index].dtype and got.shape == want.shape
            assert not np.shares_memory(got, state[index])
            unchanged = ~actual.wake
            if stage is actual.written and index < 3:
                unchanged = ~(actual.applied & frame['selected'][..., index])
            assert got[unchanged].tobytes() == state[index][unchanged].tobytes()
            if index >= 3 or (stage is actual.written and index != 1):
                np.testing.assert_array_equal(got, want)
            else:
                error = np.abs(got.astype(float) - want) / (1 + np.abs(want))
                ratio = error / (16 * np.finfo(dtype).eps)
                assert np.all(ratio <= 1), ratio.max()
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('fields', [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                                    (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)])
def test_reference_field_protection(dtype, fields):
    frame = _frame(dtype)
    frame['selected'][:] = fields
    for enabled, name in zip(fields, ('xpos', 'xquat', 'qvel'), strict=True):
        if not enabled:
            frame[name][:] = np.nan
    _reference_check(frame)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('name', 'bad'), [('xquat', 0), ('xquat', np.inf), ('xquat', np.nan),
                                           ('xpos', np.nan), ('qvel', -np.inf)])
def test_reference_atomic_rejection(dtype, name, bad):
    frame = _frame(dtype, nbody=4, links=[(0, 1), (2, 3)])
    frame['selected'][:] = True
    frame[name][0, :3] = bad
    frame['record_valid'][0, 1] = False
    result = _reference_check(frame)
    np.testing.assert_array_equal(result.rejected, [[True, False, True, False]])
    np.testing.assert_array_equal(result.wake, [[False, False, True, True]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_first_step_from_writes(dtype):
    frame = _frame(dtype)
    frame['selected'][:] = True
    frame['xpos'][:] = [1, 2, 3]
    frame['xquat'][:] = [0, -2, 0, 0]
    frame['qvel'][:] = [4, -2, 1, 0, 0, 0]
    frame['qacc'][:] = [8, 0, -8, 0, 0, 0]
    result = _reference_check(frame)
    np.testing.assert_array_equal(result.advanced.xpos[0, 0], [1.625, 1.75, 3])
    np.testing.assert_array_equal(result.advanced.qvel[0, 0], [5, -2, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.advanced.xquat[0, 0], [0, -1, 0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_current_connections(dtype):
    frame = _frame(dtype, nbody=8, links=[(1, 0), (2, 1), (3, 2), (4, 3), (4, 5), (6, 5), (7, 6)])
    frame['dynamic'][0, 3] = False
    frame['state'].sleeping[0, [1, 4]] = False
    frame['selected'][0, [0, 3, 7], 2] = True
    frame['qvel'][0, 0] = frame['state'].qvel[0, 0]
    frame['valid'][0, 5] = False
    first = _reference_check(frame)
    np.testing.assert_array_equal(first.wake, [[True, True, True, False, False, False, True, True]])
    frame.update(state=first.advanced, quiet_time=first.quiet_time)
    frame['valid'][0, 5] = True
    frame['edges'][0, 1] = [-1, 99]
    frame['valid'][0, 1] = False
    second = _reference_check(frame)
    np.testing.assert_array_equal(second.wake, [[True, True, False, False, True, True, True, True]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_multiple_sources_one_step(dtype):
    frame = _frame(dtype, nbody=4, links=[(0, 1), (1, 2), (2, 0), (2, 3)])
    frame['selected'][0, 0, 0] = True
    frame['selected'][0, 1, 1] = True
    frame['selected'][0, 2, 2] = True
    frame['qvel'][0, 2] = 0
    frame['qacc'][0, 2] = 0
    _reference_check(frame)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_batch(dtype, nenv):
    frame = _frame(dtype, nenv, 9, [(0, 1), (2, 1), (3, 2), (4, 5), (5, 6), (6, 7), (7, 4)])
    rng = np.random.default_rng(9035)
    for name, probability in [('dynamic', .85), ('record_valid', .7), ('selected', .4), ('valid', .8)]:
        frame[name][:] = rng.random(frame[name].shape) < probability
    frame['state'].sleeping[:] = rng.random((nenv, 9)) < .8
    frame['xquat'][::3, 2] = 0
    frame['qvel'][1::5, 4] = np.nan
    frame['selected'][0] = False
    frame['dynamic'][-1, 8] = frame['record_valid'][-1, 8] = True
    frame['selected'][-1, 8] = True
    result = _reference_check(frame)
    assert not result.wake[0].any() and result.applied[-1, 8]


LINKS = [(1, 0), (2, 1), (3, 2), (4, 5), (0, 2)]


def _compiled(folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_state_write import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    work = folder / 'sg00'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.BINDING.writes))]
    graph = None

    def launch(program, *args):
        nonlocal graph
        if graph is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < program.sbuf_peak <= _conv.CAPACITY
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            return outputs
        for name, value in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.solver.sleep.sleep_state_write import kernel
    from tests.support import kernel_contract_checks as _testing

    compiled = _compiled(tmp_path_factory.mktemp('state_write')) if request.param == 'trn2' else None

    def launch(program, *args):
        if compiled is None:
            outputs = program.simulate_batch(*args)
        else:
            outputs = compiled(program, *args)
        for index in (0, 1, 2, 8, 13):
            mask = outputs[index]
            assert mask.dtype == np.int32 and ((mask == 0) | (mask == 1)).all()
        return outputs

    def run(frame):
        if compiled is not None:
            return kernel.run(**frame, launch=launch)
        with _testing.simulator_only():
            return kernel.run(**frame, launch=launch)

    return run


def _kernel_check(execute, frame):
    expected = reference.run(**frame)
    actual = execute(frame)
    for value, target in zip(actual[:4], expected[:4], strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
    for stage in ('written', 'advanced'):
        for index, (value, target) in enumerate(zip(getattr(actual, stage), getattr(expected, stage), strict=True)):
            assert value.dtype == target.dtype and value.shape == target.shape
            unchanged = ~expected.wake
            if stage == 'written' and index < 3:
                unchanged = ~(expected.applied & frame['selected'][..., index])
            assert value[unchanged].tobytes() == frame['state'][index][unchanged].tobytes()
            if index >= 3 or (stage == 'written' and index != 1):
                np.testing.assert_array_equal(value, target)
            else:
                error = abs(value.astype(float) - target)
                ratio = error / ((1 + abs(target.astype(float))) * 16 * np.finfo(np.float32).eps)
                assert ratio.max() <= 1, (stage, index, ratio.max())
    return actual


@pytest.mark.parametrize('bits', list(product((False, True), repeat=3)))
def test_kernel_field_protection(execute, bits):
    frame = _frame(np.float32, 1, 6, LINKS)
    frame['selected'][0, 0] = bits
    for bit, name in zip(bits, ('xpos', 'xquat', 'qvel'), strict=True):
        if not bit:
            frame[name].fill(np.nan)
    frame['state'].sleeping[0, 5] = False
    result = _kernel_check(execute, frame)
    np.testing.assert_array_equal(result.wake[0], [any(bits)] * 4 + [False, False])


@pytest.mark.parametrize(('field', 'bad'), [('xpos', np.nan), ('qvel', -np.inf), ('xquat', np.inf), ('xquat', 0)])
def test_kernel_atomic_rejection(execute, field, bad):
    frame = _frame(np.float32, 7, 6, LINKS)
    frame['selected'][:] = True
    frame[field][:, [0, 4], -1] = bad
    if bad == 0:
        frame[field][:, [0, 4]] = 0
    frame['record_valid'][:, 5] = False
    frame['dynamic'][:, 2] = False
    result = _kernel_check(execute, frame)
    assert result.rejected[:, [0, 4]].all() and not result.rejected[:, [2, 5]].any()
    assert result.wake[:, 0].all() and not result.wake[:, 4:].any()


def test_island_membership(execute):
    frame = _frame(np.float32, 7, 6, LINKS)
    frame['selected'][np.arange(6), np.arange(6), 2] = True
    frame['qvel'][:] = frame['state'].qvel
    frame['valid'][:, -1] = False
    frame['edges'][:, -1] = [-1, 99]
    frame['dynamic'][1, 2] = False
    frame['edges'][3, 1] = [2, 4]
    frame['valid'][5, 3] = False
    result = _kernel_check(execute, frame)
    np.testing.assert_array_equal(result.wake, [
        [1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0]])


def test_kernel_first_step_from_writes(execute):
    frame = _frame(np.float32, 1, 6, LINKS)
    frame['selected'][0, :3] = True
    frame['xpos'][0, 0] = [1, 2, 3]
    frame['xquat'][0, 0] = [0, -2, 0, 0]
    frame['qvel'][0, 0] = [4, -2, 1, 0, 0, 0]
    frame['qacc'][0, 0] = [8, 0, -8, 0, 0, 0]
    frame['xquat'][0, 1] *= np.float32(2.**95)
    frame['xquat'][0, 2] *= np.float32(2.**-100)
    advanced = _kernel_check(execute, frame).advanced
    np.testing.assert_array_equal(advanced.xpos[0, 0], [1.625, 1.75, 3])
    np.testing.assert_array_equal(advanced.qvel[0, 0], [5, -2, 0, 0, 0, 0])


def test_tail(execute):
    frame = _frame(np.float32, 129, 6, LINKS)
    rng = np.random.default_rng(135)
    for name, probability in [('selected', .4), ('valid', .7), ('dynamic', .9), ('record_valid', .8)]:
        frame[name][:] = rng.random(frame[name].shape) < probability
    frame['edges'][:] = rng.integers(6, size=frame['edges'].shape)
    frame['state'].sleeping[:] = rng.random((129, 6)) < .6
    frame['xquat'][::3, 2] = 0
    frame['qvel'][1::5, 3] = np.nan
    frame['selected'][0] = False
    frame['dynamic'][-1, 5] = frame['record_valid'][-1, 5] = True
    frame['selected'][-1, 5] = True
    result = _kernel_check(execute, frame)
    assert not result.wake[0].any() and result.applied[-1, 5]


def test_repeated_launch(execute):
    frame = _frame(np.float32, 7, 6, LINKS)
    observed = _kernel_check(execute, frame)
    frame.update(state=observed.advanced, quiet_time=observed.quiet_time)
    frame['selected'][:, 0] = True
    first = _kernel_check(execute, frame)
    asleep = first.advanced._replace(sleeping=np.ones_like(first.wake), qvel=np.zeros_like(first.advanced.qvel),
                                     qacc_warmstart=np.zeros_like(first.advanced.qacc_warmstart))
    frame.update(state=asleep, quiet_time=np.full_like(first.quiet_time, 2))
    frame['selected'][:] = False
    frozen = _kernel_check(execute, frame)
    assert frozen.advanced.sleeping.all() and not frozen.wake.any()
    frame.update(state=frozen.advanced, quiet_time=frozen.quiet_time, dt=np.float32(.03125))
    frame['valid'][:, [1, 4]] = False
    frame['selected'][:, 2, 1:] = True
    frame['xquat'][:, 2] = [1, -2, 3, 4]
    frame['qacc'] *= -3
    second = _kernel_check(execute, frame)
    assert second.wake[:, 2:4].all() and not second.wake[:, [0, 1, 4, 5]].any()
