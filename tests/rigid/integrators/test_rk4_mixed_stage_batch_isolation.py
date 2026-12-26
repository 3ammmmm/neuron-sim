"""Batch isolation of resident RK4 components, not the RK4 entry point."""

from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.rigid.integrators import test_rk4_contact_stage_handoffs as stages
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.integrators.test_rk4_transient_contact import _c_stages

END = (*stages.STATE, 'qacc_warmstart')
CASES = (*stages.CASES, (.2666015625, -1., (0, 0, 1, 1)))
MIX = (3, 2, 0, 1)


@dataclass
class Run:
    owners: np.ndarray
    paths: np.ndarray
    trace: dict
    final: dict


def _kernel(model, group):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_finish_state as _rk4_finish_state, rk4_warmstart_commit
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from neuron_sim.rigid.integrators import rk4_stage_contact_accel as contact

    wrap = contact.wrap

    def finish(cx, binding, ports, values, outputs):
        slots = dict(zip(binding.writes, outputs, strict=True))
        rates, acc = (_conv.Tile(slots[key], 0, 4, 0, model.nv) for key in ('position_rate', 'qacc'))
        position, velocity, _ = _rk4_finish_state.emit(
            cx, model, ports['qpos'], ports['qvel'], cx.temp(1, 0), rates, acc, cx.temp(4, 0))
        clock = _rk4_stage_time.emit(cx, ports['time'], model.opt.timestep, 3)
        warmstart = rk4_warmstart_commit.emit(cx, model, acc)
        writes = binding.writes + tuple('end_' + key for key in END)
        extra = tuple(tile.slot for tile in (position, velocity, clock, warmstart))
        return wrap(cx, replace(binding, writes=writes), ports, values, outputs + extra)

    with patch.object(contact, 'wrap', finish):
        return stages._kernel(model, group)


def _launch(backend, model, initial, directory):
    from neuron_sim.runtime import conv as _conv
    from tests.support.mujoco_reference import kernel_compare

    count = initial.nenv
    kernel = _kernel(model, (count + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(stages._inputs(model, initial))
    if backend == 'nki':
        with kernel_compare.SimWatch(str(Path(__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*args)
        for result in watch.verdict():
            assert result.ok, result.line()
        assert watch.sim_calls == 1
        (_, captured, _), = watch.kernels
    else:
        outputs, _, _ = compile_program(kernel, args, directory)
    for key in stages.STATE:
        index = kernel.reads.index(key)
        packed = captured[index] if backend == 'nki' else np.load(directory / 'sg00' / f'arg{index}.npy')
        actual = packed.reshape(128 * kernel.G, -1)[:count]
        np.testing.assert_array_equal(actual, getattr(initial, key).reshape(count, -1))
    trace = {}
    final = {}
    for key, output in zip(kernel.writes, outputs, strict=True):
        data = output.reshape(128 * kernel.G, -1)[:count]
        if key.startswith('end_'):
            final[key[4:]] = data.reshape(count, *getattr(initial, key[4:]).shape[1:])
        else:
            trace[key] = data.reshape(count, 4, -1)
    for key in ('ncon', 'time', 'committed'):
        trace[key] = trace[key].squeeze(-1)
    trace['efc_J'] = trace['efc_J'].reshape(count, 4, -1, model.nv)
    trace['contact_pos'] = trace['contact_pos'][:, :, None, :]
    trace['contact_frame'] = trace['contact_frame'].reshape(count, 4, 1, 3, 3)
    np.testing.assert_array_equal(trace['time'][:, 0], initial.time)
    return trace, final


def _check_end(final, expected):
    stages._check_state(final, expected)
    testing.assert_fields(final, {'qacc_warmstart': expected['qacc_warmstart']}, 'integrate_euler',
                          dtype=final['qpos'].dtype)


def _check_reduction(trace, final, timestep):
    velocity = trace['qvel'][:, 0] + timestep * np.average(trace['qacc'], axis=1, weights=(1, 2, 2, 1))
    position = trace['qpos'][:, 0].copy()
    position[:, :3] += timestep * np.average(trace['qvel'][:, :, :3], axis=1, weights=(1, 2, 2, 1))
    stages._check_state(final, dict(qvel=velocity, qpos=position, time=trace['time'][:, 0] + timestep))
    np.testing.assert_array_equal(final['qacc_warmstart'], trace['qacc'][:, 3])


def _check_isolation(trace, timestep):
    expected = trace['qvel'][:, 0] + .5 * timestep * trace['qacc'][:, 1]
    testing.assert_fields({'qvel': trace['qvel'][:, 2]}, {'qvel': expected}, 'integrate_rk4', dtype=expected.dtype)
    np.testing.assert_array_equal(trace['qfrc_constraint'][trace['ncon'] == 0], 0, err_msg='stale constraint force')


def _run(backend, mjm, model, owners, paths, tolerances, directory):
    dtype = np.float64 if backend == 'float64' else np.float32
    sources = []
    for owner, path in zip(owners, paths, strict=True):
        source = mujoco.MjData(mjm)
        height, speed, _ = CASES[path]
        source.qpos[2], source.qvel[2], source.time = dtype(height), dtype(speed), (owner + 1) / 8
        sources.append(source)
    initial = loader.put_data(mjm, sources, model, dtype)
    reference = list(zip(*(_c_stages(mjm, source, dtype) for source in sources), strict=True))
    for source in sources:
        mujoco.mj_step(mjm, source)
    expected = {key: np.stack([getattr(source, key) for source in sources]) for key in END}
    numpy_refs, reference_final = stages._numpy_ref(model, initial)
    _check_end(vars(reference_final), expected)
    if backend == 'float64':
        trace = {key: np.stack([frame[key] for frame in numpy_refs], axis=1)
                 for key in (*stages.STATE, 'qacc', 'ncon', 'qfrc_constraint', 'efc_force')}
        final = {key: getattr(reference_final, key) for key in END}
    else:
        trace, final = _launch(backend, model, initial, directory)
        stages._check_links(trace, mjm.opt.timestep)
        _check_end(final, expected)
        _check_end(final, vars(reference_final))
    _check_isolation(trace, mjm.opt.timestep)
    _check_reduction(trace, final, mjm.opt.timestep)
    for stage, states in enumerate(reference):
        fields = {key: np.stack([getattr(state, key) for state in states]) for key in (*stages.STATE, 'qacc', 'ncon')}
        np.testing.assert_array_equal(fields['ncon'], [CASES[path][2][stage] for path in paths])
        numpy_ref = numpy_refs[stage]
        stages._check_state(numpy_ref, fields)
        stages._check_frame(mjm, numpy_ref, np.dtype(dtype).name, tolerances)
        testing.assert_fields(numpy_ref, {'qacc': fields['qacc']}, stages.SOLVE, dtype=dtype)
        if backend != 'float64':
            frame = stages._frame(model, trace, stage)
            stages._check_state(frame, fields)
            stages._check_state(frame, numpy_ref)
            stages._check_source(frame)
            stages._check_frame(mjm, frame, 'kernel', tolerances)
            testing.assert_fields(frame, {key: numpy_ref[key] for key in ('efc_active', 'efc_J')},
                                  'constraint_assemble', dtype=dtype)
            testing.assert_fields(frame, {key: numpy_ref[key] for key in ('qacc', 'qfrc_constraint')},
                                  stages.SOLVE, dtype=dtype)
        np.testing.assert_array_equal(trace['ncon'][:, stage], fields['ncon'])
    actual = (trace['time'][:, 0] * 8).astype(int) - 1
    np.testing.assert_array_equal(actual, owners)
    return Run(actual, paths, trace, final)


@pytest.fixture(scope='module', params=['float64', pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runs(request, tmp_path_factory):
    from tests.support.mujoco_reference import metrics

    backend = request.param
    dtype = np.float64 if backend == 'float64' else np.float32
    mjm, model, _, _ = stages._scene(dtype, 1)
    tolerances = metrics.Tolerances.load()
    results = {}

    def launch(name, owners, paths):
        directory = tmp_path_factory.mktemp(f'{backend}-{name}')
        results[name] = _run(backend, mjm, model, owners, paths, tolerances, directory)

    for path in MIX:
        launch(path, np.array([MIX.index(path)]), np.array([path]))
    owners = np.arange(129)
    paths = np.resize(MIX, len(owners))
    paths[-1] = 1
    launch('seven', owners[:7], paths[:7])
    launch('base', owners, paths)
    swap = owners.copy()
    swap[[0, -1]] = swap[[-1, 0]]
    launch('swap', swap, paths[swap])
    changed = paths.copy()
    changed[-1] = 2
    launch('changed', owners, changed)
    yield model, results


@pytest.mark.parametrize('name', ['seven', 'base', 'swap', 'changed'])
def test_against_single_environments(runs, name):
    _, results = runs
    batch = results[name]
    for path in MIX:
        single = results[path]
        lanes = np.flatnonzero(batch.paths == path)
        assert lanes.size
        for mixed, baseline in ((batch.trace, single.trace), (batch.final, single.final)):
            expected = {key: np.repeat(baseline[key], len(lanes), axis=0) for key in stages.STATE}
            offset = (batch.owners[lanes] - single.owners[0]) / 8
            expected['time'] += offset.reshape(len(lanes), *([1] * (mixed['time'].ndim - 1)))
            stages._check_state({key: mixed[key][lanes] for key in stages.STATE}, expected)
        for key in ('qacc', 'qfrc_constraint'):
            expected = np.repeat(single.trace[key], len(lanes), axis=0)
            testing.assert_fields({key: batch.trace[key][lanes]}, {key: expected}, stages.SOLVE, dtype=expected.dtype)
        np.testing.assert_array_equal(batch.trace['ncon'][lanes], np.repeat(single.trace['ncon'], len(lanes), axis=0))


@pytest.mark.parametrize('name', ['swap', 'changed'])
def test_unchanged_owners(runs, name):
    _, results = runs
    base, other = results['base'], results[name]
    order = np.argsort(other.owners)
    np.testing.assert_array_equal(other.owners[order], base.owners)
    if name == 'changed':
        assert not np.array_equal(base.trace['ncon'][-1], other.trace['ncon'][-1])
        assert not np.array_equal(base.final['qvel'][-1], other.final['qvel'][-1])
        order = order[:-1]
    for original, repeated in ((base.trace, other.trace), (base.final, other.final)):
        for key in original:
            np.testing.assert_array_equal(repeated[key][order], original[key][:len(order)], err_msg=key)


def test_reject_cross_lane_derivative(runs):
    model, results = runs
    trace = results['base'].trace
    wrong = trace['qacc'].copy()
    wrong[-1, 1] = wrong[0, 1]
    with pytest.raises(AssertionError, match='qvel: .* > '):
        _check_isolation(dict(trace, qacc=wrong), model.opt.timestep)


def test_reject_stale_force(runs):
    model, results = runs
    trace = results['base'].trace
    force = trace['qfrc_constraint'].copy()
    force[-1, 3] = force[-1, 2]
    with pytest.raises(AssertionError, match='stale constraint force'):
        _check_isolation(dict(trace, qfrc_constraint=force), model.opt.timestep)


def test_reject_cross_lane_reduction(runs):
    model, results = runs
    batch = results['base']
    wrong = batch.trace['qacc'].copy()
    wrong[-1, 2] = wrong[0, 2]
    velocity = batch.trace['qvel'][:, 0] + model.opt.timestep * np.average(wrong, axis=1, weights=(1, 2, 2, 1))
    with pytest.raises(AssertionError, match='qvel: .* > '):
        _check_reduction(batch.trace, dict(batch.final, qvel=velocity.astype(wrong.dtype)), model.opt.timestep)
