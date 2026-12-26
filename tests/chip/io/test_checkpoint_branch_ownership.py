"""Trainium checkpoint, continuation and independent branch checks.

Trainium strip forks. Only the archive codec and fan release run at host boundaries.
"""

import json
from copy import copy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco
import numpy as np
import pytest

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.runtime import launcher, plan
from neuron_sim.io.checkpoint.checkpoint_branch_ownership import check_branch_ownership, restore_branches
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.support.cases import archive_sequence as sequence
from tests.chip.rigid.test_dynamics_query import observed
from tests.io.checkpoint.test_archive_sequence import INTEGRATED, TABLE
from tests.support import extension_case_runner
from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.support.cases import cloth_restart as restart
from tests.chip.cloth.test_step_cloth import SEGMENTS
from tests.support.cases import cloth_cycle_reference as strip
from tests.cloth.core import test_cloth_archive as archive_checks
from tests.cloth.core import test_cloth_step_state_behaviour
from tests.support import extension_case_runner as gate
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

FIELDS = (*STATE_FIELDS, *sequence.DERIVED)


def cases_checkpoint(capability, seed):
    if capability != 'checkpoint':
        raise ValueError('expected checkpoint')
    for case in sequence.cases(capability, seed):
        if plan.fusion_enabled():
            case = dict(case, segments=('fused_step',), models={})
        yield case


def _exact(actual, expected):
    for name, want in expected.items():
        got = actual[name]
        assert got.shape == want.shape and got.dtype == want.dtype and got.tobytes() == want.tobytes(), name


def _ratios(actual, expected, segment, names, *, enforce=True):
    results = {}
    for name in names:
        field = 'qacc' if segment == 'forward' and name == 'qacc_warmstart' else name
        bounds = TABLE.lookup(segment, field, 'chip')
        result = metrics.check_array(name, actual[name], expected[name], *bounds, actual[name].dtype)
        assert result.n and np.isfinite(result.err) and (not enforce or result.ok), result.line()
        results[f'{segment}.{name}'] = result.err / result.tol
    return results


def _compare(model, entry, actual, independent, *, forward=False):
    replay = sequence._advance(model, list(sequence._rows(model, entry)), forward=forward)
    np.testing.assert_array_equal(actual['ctrl'], independent['ctrl'])
    independent_ratios = _ratios(actual, independent, 'step', INTEGRATED[:-1], enforce=False)
    independent_ratios.update(_ratios(actual, independent, 'forward', (*sequence.DERIVED, 'qacc_warmstart'),
                                      enforce=False))
    ratios = _ratios(actual, replay, 'forward', (*sequence.DERIVED, 'qacc_warmstart'))
    ratios.update(_ratios(actual, replay, 'actuation', ('act_dot', 'qfrc_actuator')))
    ratios.update(_ratios(actual, replay, 'acceleration', ('qfrc_smooth', 'qacc_smooth')))
    if not forward:
        euler = sequence._advance(model, list(sequence._rows(model, entry)), forward=True, integrate=actual)
        ratios.update(_ratios(actual, euler, 'integrate_euler', INTEGRATED))
        ratios.update(_ratios(actual, replay, 'step', INTEGRATED[:-1]))
        np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    return dict(independent=independent_ratios, replay=ratios)


def _trace(sim, nstep):
    last_run = launcher.last_run()
    report = sim.accounting()
    assert last_run['device'] == 'trn' and last_run['execution'] == 'chip' and last_run['nstep'] == nstep
    assert report['total_segments'] == report['device_segments'] > 0
    assert report['chip_fraction']['segments'] == 1
    totals = report['totals']
    assert 0 < totals['sbuf_peak'] <= 212984 and sum(totals['instructions'].values()) > 0
    assert totals['seconds'] > 0
    return dict(copies=report['copies'], **totals)


def _step(sim, model, rows, control, order, tick, branch, records, segments):
    inverse = np.argsort(order)
    sim.write(ctrl=control[order])
    entry = sim.read(*STATE_FIELDS, env_ids=inverse)
    _exact(entry, {'ctrl': control})
    for row, action in zip(rows, control, strict=True):
        row.ctrl[:] = action
    independent = sequence._advance(model, rows)
    start = perf_counter()
    _, traffic = observed(sim, sim.step, resets=True)
    elapsed = perf_counter() - start
    assert not traffic
    trace = _trace(sim, 1)
    launches = sim.accounting()['launches']
    batches = [min(128, len(order) - offset) for offset in range(0, len(order), 128)]
    for segment in segments:
        assert [event['nenv'] for event in launches if event['segment'] == segment] == batches, segment
    actual = sim.read(*FIELDS, env_ids=inverse)
    flags = sim.flags()
    assert not flags['flags'].any() and not flags['overflow_count'].any()
    _exact(actual, {name: entry[name] for name in STATE_FIELDS if name not in INTEGRATED})
    records.append(dict(tick=tick, branch=branch, wall_seconds_with_probe=elapsed, trace=trace,
                        **_compare(model, entry, actual, independent)))
    return actual


def _run(sim, case, path):
    sim.reset()
    sim.write(**case['inputs'])
    _exact(sim.read(*case['inputs']), case['inputs'])
    model = mujoco.MjModel.from_xml_string(case['source'])
    rows = list(sequence._rows(model, case['inputs']))
    order = np.arange(case['nenv'])
    shifted = np.roll(order, 1)
    inverse = np.argsort(shifted)
    cut = case['cut']
    records = []
    for tick, control in enumerate(case['controls'][:cut], 1):
        before = _step(sim, model, rows, control, order, tick, 'continuous', records, case['segments'])
    for name in ('act', 'time', 'qacc_warmstart'):
        assert before[name].all() and np.unique(before[name]).size == len(order)
    assert np.all(before['act'] != before['ctrl'])
    if cut > 1:
        active = before['qfrc_constraint'] != 0
        assert active.any() and not active.all()
    _, traffic = observed(sim, lambda: archive.save_state(sim, path, env_ids=case['env_ids']))
    assert traffic and all(event[0] == 'out' for event in traffic)
    original = path.read_bytes()
    ids = case['env_ids'][shifted]
    start = perf_counter()
    left, right = restore_branches(sim, path, env_ids=ids)
    restore_seconds = perf_counter() - start
    restored = []
    independent = sequence._advance(model, [copy(row) for row in rows], forward=True)
    saved = {name: before[name] for name in STATE_FIELDS}
    for branch in (left, right):
        check_branch_ownership(sim, branch)
        trace = _trace(branch, 0)
        assert trace['copies']['in'] > 0 and not trace['copies']['out']
        actual = branch.read(*FIELDS, env_ids=inverse)
        _exact(actual, saved)
        assert np.any(actual['qacc'] != before['qacc_warmstart'])
        flags = branch.flags()
        assert not flags['flags'].any() and not flags['overflow_count'].any()
        restored.append(dict(trace=trace, **_compare(model, saved, actual, independent, forward=True)))
    _exact(sim.read(*FIELDS), before)
    fork = [copy(row) for row in rows]
    resumed = [copy(row) for row in rows]
    for tick, control in enumerate(case['controls'][cut:], cut + 1):
        live = _step(sim, model, rows, control, order, tick, 'continuous', records, case['segments'])
        peer = right.read(*FIELDS)
        same = _step(left, model, resumed, control, shifted, tick, 'resumed', records, case['segments'])
        _exact(same, live)
        _exact(right.read(*FIELDS), peer)
        other = _step(right, model, fork, -control, shifted, tick, 'fork', records, case['segments'])
        assert np.all(other['act'] != same['act'])
        _exact(left.read(*FIELDS, env_ids=inverse), same)
        _exact(sim.read(*FIELDS), live)
        check_branch_ownership(left, right)
    assert path.read_bytes() == original
    return dict(save_reads=len(traffic), save_bytes=sum(event[-1] for event in traffic),
                restore_pair_seconds=restore_seconds, restored=restored, steps=records)


@pytest.fixture(scope='module', params=[128, 129])
def batch(request):
    case = next(item for item in cases_checkpoint('checkpoint', 0) if item['nenv'] == request.param)
    sim, allocations = extension_case_runner.warm_up(case)
    return request.param, sim, allocations


@pytest.mark.parametrize('level', ['3', '4'])
@pytest.mark.parametrize('cut', [1, 4])
def test_checkpoint(batch, cut, level, tmp_path, record_property):
    size, sim, allocations = batch
    case = next(item for item in cases_checkpoint('checkpoint', 0) if (item['nenv'], item['cut']) == (size, cut))
    result = _run(sim, case, tmp_path / 'checkpoint')
    record_property('checkpoint', json.dumps(dict(name=case['name'], level=level, warmup=allocations, **result),
                                             allow_nan=False))


def test_restore_boundary_and_faults(batch, tmp_path):
    size, sim, _ = batch
    case = next(item for item in cases_checkpoint('checkpoint', 1209) if item['nenv'] == size)
    sim.reset()
    sim.write(**case['inputs'])
    sim.step()
    saved = sim.read(*STATE_FIELDS)
    path = tmp_path / 'checkpoint'
    ids = case['env_ids']
    archive.save_state(sim, path, env_ids=ids)
    sim.reset()
    _, traffic = observed(sim, lambda: archive.restore_state(sim, path, env_ids=np.roll(ids, 1)), resets=True)
    assert traffic and all(event[0] == 'in' for event in traffic)
    shifted = sim.read(*FIELDS)
    with pytest.raises(AssertionError, match='time'):
        _exact(shifted, saved)
    _exact(shifted, {name: np.roll(value, 1, axis=0) for name, value in saved.items()})
    if size > 128:
        selected = np.arange(size) != 1
        observed(sim, lambda: archive.restore_state(sim, path, env_ids=ids, selected=selected), resets=True)
        _exact(sim.read(*STATE_FIELDS, env_ids=np.flatnonzero(selected)),
               {name: value[selected] for name, value in saved.items()})
        _exact(sim.read(*FIELDS, env_ids=[1]), {name: value[[1]] for name, value in shifted.items()})
    previous = sim.read(*FIELDS)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='corrupt'):
        archive.restore_state(sim, path, env_ids=ids)
    _exact(sim.read(*FIELDS), previous)


CAPABILITY = 'cloth_checkpoint'
RIGID = ('time', 'qpos', 'qvel', 'qacc_warmstart')
CLOTH = state.STATE + state.SCRATCH
FIELDS_CLOTH_CHECKPOINT = RIGID + CLOTH
SOLVE = ('qacc', 'qfrc_constraint')


def _select(values, names, rows=slice(None)):
    return {name: values[name][rows] for name in names}


def _extension(model):
    return step_cloth.extension(
        model, dt=strip.DT, lame_lambda=strip.LAM, lame_mu=strip.MU,
        crease=dict(yield_min=-strip.LIMIT, yield_max=strip.LIMIT, stiffness=strip.SPRING, damping=1 / 16),
        seam=dict(stiffness=strip.STITCH, damping=.125, strength=strip.STRENGTH, rate=strip.RATE))


def _reference(entry):
    ref = test_cloth_step_state_behaviour._reference(entry)
    loads = strip.strip_frame(ref, np.ones(4, bool), True)
    gate.require(not loads['thresholds'], 'ambiguous seam failure')
    expected = {name: entry[name].copy() for name in RIGID + state.STATE}
    expected['time'] += strip.DT
    expected['qpos'] += strip.DT * entry['qvel']
    expected['seam_active'] = ref.damage < 1
    rules = {name: dict(kind='exact') for name in expected}
    pair = loads['pair']
    position = entry['position'].astype(float)
    velocity = entry['velocity'].astype(float)
    triangles = np.stack([strip._triangle(strip.FLAT[material], position[:, nodes], strip.LAM[index], strip.MU[index])
                          for index, (material, nodes) in enumerate(zip(strip.FACES, loads['faces'], strict=True))], 1)
    bending = np.zeros_like(entry['bending_force'], dtype=float)
    for index in np.flatnonzero(loads['live']):
        nodes = loads['hinges'][index]
        angle, gradient = strip._fold(position[:, nodes])
        speed = (velocity[:, nodes] * gradient).sum(axis=(1, 2))
        moment = strip.SPRING[index] * (angle - ref.rest[:, index]) + speed / 16
        bending[:, index] = -moment[:, None, None] * gradient
    for name, target in dict(position=ref.position, velocity=ref.velocity, seam_damage=ref.damage,
                             rest_angle=ref.rest, point_force=np.stack((pair, -pair), axis=2),
                             triangle_force=triangles, bending_force=bending, total_force=loads['total'],
                             external_force=loads['seam'], reaction=loads['reaction']).items():
        if name not in expected:
            expected[name] = np.zeros_like(entry[name])
        expected[name][:, :target.shape[1]] = target
        rules[name] = dict(kind='float')
    return expected, rules


def _split(model, exit_fields):
    assert np.all(exit_fields['count'] == 6) and not exit_fields['seam_active'][:, 0].any()
    released = cloth.create(model.binding, exit_fields['env_id'], release=[False, True, False],
                            seam_release=~exit_fields['seam_active'])
    for name in ('position', 'velocity'):
        getattr(released, name)[:] = exit_fields[name][:, released.node_id[0, :, 0]]
    for name in state.HISTORY:
        getattr(released, name)[:] = exit_fields[name]
    released.rest_angle[~released.active] = 0
    packed = state.pack(model, released)
    return _select(exit_fields, RIGID) | {name: getattr(packed, name) for name in CLOTH}


def _same(model, actual, expected, rows, names=CLOTH):
    def data(values):
        return model.data_class(len(values['env_id']), np.float32, **_select(values, CLOTH))

    archive_checks._same(data(actual), data(expected), rows, names)
    for name in RIGID:
        np.testing.assert_array_equal(actual[name], expected[name][rows], strict=True, err_msg=name)


def _checkpoint(case, model, values, path, tick):
    """The checkpoint archive accepts host batches only. Never step the serialization instances."""
    writer = Sim(restart.SOURCE, len(case.ids), 'sim')
    step_extension.enable(writer, _extension(model), **_select(values, CLOTH))
    writer.write(**_select(values, RIGID[:3]))
    _same(model, writer.read(*RIGID) | step_extension.read_state(writer), values, slice(None))
    case.save(writer, path)
    original = path.read_bytes()
    # The branches hold the environments in reverse order; each row keeps its template's cloth env_id.
    template = case.template(case.ids[::-1])
    left, right = restore_branches(template, path, env_ids=case.ids[::-1])
    snapshot = restart.snapshot(writer)
    for branch in (left, right):
        restart.check_frame(restart.snapshot(branch), snapshot, tick, case.ids[::-1])
    detached = step_extension.read_state(left)
    for value in detached.values():
        value.fill(0)
    restart.check_frame(restart.snapshot(left), snapshot, tick, case.ids[::-1])
    left.write(qvel=np.zeros_like(values['qvel']))
    restart.check_frame(restart.snapshot(right), snapshot, tick, case.ids[::-1])
    assert path.read_bytes() == original
    restored = right.read(*RIGID) | step_extension.read_state(right)
    _same(model, restored, values, slice(None, None, -1))
    return restored


def _config(model, values):
    np.testing.assert_array_equal(values['qacc_warmstart'], 0.)
    return dict(source=restart.SOURCE, nenv=len(values['env_id']), extensions=(_extension(model),),
                initial=_select(values, CLOTH), inputs=_select(values, RIGID[:3]), read_inputs=RIGID)


def _resident(model, values, steps):
    config = _config(model, values)
    sim, allocations = gate.warm_up(config)
    sim.reset()
    sim.write(**config['inputs'])
    _same(model, sim.read(*FIELDS_CLOTH_CHECKPOINT), values, slice(None))
    samples = []
    frames = []
    for _ in range(steps):
        sample = gate.measure(sim, config['nenv'], SEGMENTS)
        actual = sim.read(*FIELDS_CLOTH_CHECKPOINT)
        sample['sha256'] = {name: gate.digest(value) for name, value in actual.items()}
        samples.append(sample)
        frames.append(actual)
    return frames, dict(warmup_allocations=allocations, frames=samples)


def _fork(case, model, entry, actual, folder):
    reverse = slice(None, None, -1)
    prior = _checkpoint(case, model, entry, folder / 'before', 2)
    (resumed,), before = _resident(model, prior, 1)
    _same(model, resumed, actual, reverse)
    main = _split(model, actual)
    first = _split(model, resumed)
    _same(model, first, main, reverse)
    worst = test_cloth_step_state_behaviour._check_against_reference(entry, main, 3, False)
    after = _checkpoint(case, model, main, folder / 'after', 3)
    branches = (main, first, after)
    combined = {name: np.concatenate([branch[name] for branch in branches]) for name in FIELDS_CLOTH_CHECKPOINT}
    frames, continuation = _resident(model, combined, restart.END - 3)
    count = len(case.ids)
    for tick, frame in enumerate(frames, 4):
        current = _select(frame, FIELDS_CLOTH_CHECKPOINT, slice(count))
        for start in (count, 2 * count):
            _same(model, _select(frame, FIELDS_CLOTH_CHECKPOINT, slice(start, start + count)), current, reverse)
        worst = max(worst, test_cloth_step_state_behaviour._check_against_reference(main, current, tick, False))
        reference, rules = _reference(main)
        checks = gate.compare(_select(current, reference), reference, rules, count)
        worst = max(worst, *(check.get('max_ratio', 0.) for check in checks.values()))
        assert current['point_force'][:, 1].any() and current['bending_force'].any()
        np.testing.assert_array_equal(current['point_force'][:, 0], 0.)
        np.testing.assert_array_equal(current['bending_force'][:, 1], 0.)
        main = current
    return dict(before=before, continuation=continuation, max_ratio=float(worst), thresholds=0,
                branches=['main', 'before_reversed', 'after_reversed'], ids=case.ids)


def score(*, case, model, level, frame, entry, actual):
    if frame == 2:
        with TemporaryDirectory() as folder:
            _fork(case, model, entry, actual, Path(folder))
    else:
        test_cloth_step_state_behaviour._check_against_reference(entry, actual, frame + 1, False)
    slider = mujoco.MjModel.from_xml_string(restart.SOURCE)
    with harness_path():
        table = metrics.Tolerances.load()
        for env, time in enumerate(entry['time']):
            data = mujoco.MjData(slider)
            data.time = time
            for name in RIGID[1:]:
                getattr(data, name)[:] = entry[name][env]
            mujoco.mj_fwdPosition(slider, data)
            mujoco.mj_fwdVelocity(slider, data)
            mujoco.mj_fwdActuation(slider, data)
            mujoco.mj_fwdAcceleration(slider, data)
            rows = metrics.check_solve(slider, data, 'solve_newton@validation', table, level='float32',
                                       **{name: actual[name][env] for name in SOLVE})
            yield SpecialtyResult(level, frame, SOLVER, rows, env)


def cases(capability, seed):
    gate.require(capability == CAPABILITY, 'expected cloth_checkpoint')
    case, _ = restart.restart_cases(seed)
    model = restart._model()
    source = case.start()
    initial = source.read(*RIGID) | step_extension.read_state(source)
    yield dict(**_config(model, initial), capability=capability, name='strip', segments=SEGMENTS,
               frames=({}, {}, {}), outputs=FIELDS_CLOTH_CHECKPOINT + SOLVE, reference=_reference,
               specialty={SOLVER: SOLVE}, score=partial(score, case=case, model=model))


def test_live_restart():
    result = gate.run(CAPABILITY, __name__, levels='3', seed=1299)
    strip_result = result['project_specific']['strip']
    assert strip_result['scores']['ok'] and len(strip_result['levels']['3']['frames']) == 3


@pytest.fixture(scope='module')
def torn():
    case, _ = restart.restart_cases(seed=1283)
    sim = case.start()
    frames = []
    for _ in range(4):
        sim = case.advance(sim)
        frames.append(sim.read(*RIGID) | step_extension.read_state(sim))
    return case, restart._model(), frames


@pytest.mark.parametrize('name', ['faces', 'seam_active', 'seam_damage', 'previous', 'rest_angle', 'velocity',
                                  'point_force', 'total_force'])
def test_reject_stale_branch(torn, name):
    _, model, frames = torn
    intact, split, loaded = frames[1:]
    target = loaded if name in state.SCRATCH else split
    bad = {key: value.copy() for key, value in target.items()}
    if name in ('faces', 'seam_active'):
        bad[name][-1] = intact[name][-1]
    else:
        bad[name][-1] = 0
    with pytest.raises(AssertionError, match=name):
        _same(model, bad, target, slice(None))


def test_reject_aliased_restore(torn, tmp_path, monkeypatch):
    case, model, frames = torn
    restore = restore_branches

    def alias(template, path, *, env_ids):
        branch, _ = restore(template, path, env_ids=env_ids)
        return branch, branch

    monkeypatch.setattr(f'{__name__}.restore_branches', alias)
    with pytest.raises(AssertionError, match='qvel'):
        _checkpoint(case, model, frames[2], tmp_path / 'aliased', 3)
