"""Public USD checkpoints with observable, unfused resident CG on Trainium.

Public USD steps on Trainium, with independent MJCF and same-entry CG checks.
"""

import json
from collections import Counter
from copy import copy
from functools import partial
from time import perf_counter
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.runtime import launcher, layout_constraint
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from tests.support.cases import usd_restart as usd
from tests.chip.api.test_sim import Boundary
from tests.io.usd import test_usd_archive as rig
from tests.runtime.test_layout_constraint_cases import CG, metrics, mjref
from tests.support import extension_case_runner
from tests.chip.solver.test_solve_cg import INPUTS, OUTPUTS, boundary
from tests.support.cases.usd_compare_frames import SCENES, compare_frames
from tests.io.usd.test_usd_step_extension_behaviour import STATE, _compare, _stack
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip

REQUIRED = ('solve_cg', 'cg_start', 'cg_iteration', 'cg_diagnostics')
SIZES = (('cm', 128), ('m', 1024))
DERIVED = ('qacc', 'qfrc_constraint', 'qacc_smooth', 'qfrc_smooth', 'qfrc_bias', 'qfrc_passive',
           'qfrc_spring', 'qfrc_damper', 'qfrc_actuator')
FIELDS = (*usd.FIELDS, *DERIVED)


def _inputs(model, seed, count):
    state = usd.initial(1, seed, count, np.float32)
    state['qpos'][1:4, 0] = [-.501, -.499, -.502]
    state['qvel'][1:4, 0] = [.25, -.25, 0]
    return usd.reorder(model, state, to_native=True)


def cases(capability, seed):
    if capability != 'usd_checkpoint':
        raise ValueError('expected usd_checkpoint')
    for unit, count in SIZES:
        model = compile_usd(usd.scene(unit))
        usd.check_scene(model)
        yield dict(name=f'pin_{unit}_{count}', capability=capability, source=model, nenv=count,
                   inputs=_inputs(model, seed, count),
                   segments=REQUIRED, models={'solve_cg': 'quadratic_frictionloss'},
                   outputs=(*usd.FIELDS, 'flags'), reference=partial(usd._reference, model))


RIG_XML = '''<mujoco>
  <option gravity="0 0 0" timestep=".0625" solver="CG" iterations="10" ls_iterations="4">
    <flag island="disable"/>
  </option>
  <default><geom size=".5" mass="10" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="/B"><geom/>
      <joint name="/Rig/Right/Pin:transX" type="slide" axis="1 0 0" range="-.5 inf"/>
      <joint name="/Rig/Right/Pin:rotZ" range="-45 180"/>
    </body>
    <body name="/C"><geom/><joint name="/Rig/Loose:transX" type="slide" axis="1 0 0"/></body>
    <body name="/A"><geom/>
      <joint name="/Rig/Left/Pin:transX" type="slide" axis="1 0 0" range="-.25 .75"/>
      <joint name="/Rig/Left/Pin:rotZ" range="-inf 90"/>
    </body>
  </worldbody>
</mujoco>'''


def _mujoco_reference(unit):
    document = ElementTree.fromstring(RIG_XML if unit == 'rig' else usd.MJCF)
    ElementTree.SubElement(document, 'size', memory='256K')
    bodies = document.find('worldbody')
    if unit == 'm':
        bodies[:] = [bodies[1], bodies[2], bodies[0]]
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(document, encoding='unicode'))


def _load(unit, count, target, model):
    text = rig._scene(not target) if unit == 'rig' else usd.scene(unit)
    sim = load_usd(text, count, 'trn')
    if unit == 'rig':
        rig._addresses(sim)
    else:
        usd.check_scene(compile_usd(text))
    native = sim._model
    for index, address in enumerate(native.name_jntadr):
        name = native.names.tobytes()[address:].split(b'\0', 1)[0].decode()
        assert name == model.joint(index).name
    for field in ('jnt_qposadr', 'jnt_dofadr', 'jnt_bodyid', 'jnt_axis', 'jnt_type'):
        np.testing.assert_array_equal(getattr(native, field), getattr(model, field))
    return sim


def _run(sim, operation, kind):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    before = sim.accounting()
    with pytest.MonkeyPatch.context() as patch:
        probe = Boundary(patch)
        start = perf_counter()
        operation()
        wall = perf_counter() - start
    events = Counter(event[0] for event in probe.pending)
    sizes = {key: sum(event[-1] for event in probe.pending if event[0] == key) for key in ('in', 'out', 'alloc')}
    result = dict(kind=kind, wall_seconds=wall, events=dict(events), bytes=sizes)
    if kind == 'save':
        assert sizes['out'] and not sizes['in'] and not events['execute']
        after = sim.accounting()
        assert after['copies']['out'] - before['copies']['out'] == events['out']
        assert after['totals']['bytes_out'] - before['totals']['bytes_out'] == sizes['out']
        return result
    restore = kind == 'restore'
    plan = launcher.last_run()
    report = sim.accounting()
    assert plan['device'] == 'trn' and plan['execution'] == 'chip' and plan['nstep'] == int(not restore)
    assert report['device_segments'] == events['execute'] == report['total_segments'] > 0
    for direction in ('in', 'out'):
        if not restore or direction == 'out':
            assert events[direction] == 0
        assert report['copies'][direction] == events[direction]
        assert report['totals']['bytes_' + direction] == sizes[direction]
    if restore:
        assert sizes['in'] > 0
    solver, = [step for step in plan['steps'] if step['segment'] == 'solve_cg']
    launches = solver['launches']
    leaves = solve_cg.build_resident(sim._model).steps
    batches = (solver['nenv'] + 127) // 128
    names = [item['kernel'] for item in launches]
    assert names == [leaf.target.segment for leaf in leaves for _ in range(batches)]
    assert set(REQUIRED[1:]) <= set(names)
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 and not item.get('simulate_compiled')
               and 0 < item['sbuf_peak'] <= 212984 and sum(item['instructions'].values()) > 0 for item in launches)
    return dict(result, cg_launches=dict(Counter(names)), cg_seconds=sum(item['seconds'] for item in launches),
                cg_sbuf_peak=solver['sbuf_peak'], cg_instructions=solver['instructions'],
                totals=report['totals'])


def _row(model, entry, lane):
    row = mujoco.MjData(model)
    for name in usd.FIELDS:
        setattr(row, name, entry[name][lane])
    return row


def _solve(model, native, layout, row, actual, lane):
    mujoco.mj_step1(model, row)
    mujoco.mj_fwdActuation(model, row)
    mujoco.mj_fwdAcceleration(model, row)
    assert not row.ncon
    slots = layout_constraint._destinations(model, row, native, layout)
    mask = np.zeros_like(actual['efc_active'][lane])
    mask[slots] = 1
    assert np.array_equal(actual['efc_active'][lane], mask), lane
    force = actual['efc_force'][lane]
    assert not force[mask == 0].any()
    mjref.scrub(row, CG.scrub)
    checks = metrics.check_solve(model, row, 'solve_cg@validation', usd.TABLE, qacc=actual['qacc'][lane],
                                 qfrc_constraint=actual['qfrc_constraint'][lane], efc_force=force[slots])
    assert len(checks) == 3 and all(item.ok for item in checks), (lane, [item.line() for item in checks])
    return max(item.err / item.tol for item in checks)


def _ratios(actual, rows, *, independent=False, euler=False):
    ratios = {}
    for name in ('qpos', 'qvel', 'time', 'qacc_warmstart') if euler else FIELDS:
        expected = np.stack([getattr(row, name) for row in rows])
        if name == 'qfrc_applied':
            np.testing.assert_array_equal(actual[name], expected)
            continue
        segment = 'step' if name in ('qpos', 'qvel', 'time') else 'forward'
        field = {'qacc_warmstart': 'qacc', 'qfrc_spring': 'qfrc_passive', 'qfrc_damper': 'qfrc_passive'}.get(name, name)
        if euler:
            segment, field = 'integrate_euler', name
        bounds = usd.TABLE.lookup(segment, field, 'chip')
        check = metrics.check_array(name, actual[name], expected, *bounds, np.float32)
        assert check.n and np.isfinite(check.err) and (independent or check.ok), check.line()
        ratios[f'{segment}.{name}'] = check.err / check.tol
    return ratios


def _check(sim, model, entry, independent, order, record):
    actual = sim.read(*FIELDS, 'efc_active', 'efc_force', 'flags', 'overflow_count', env_ids=order)
    assert not actual['flags'].any() and not actual['overflow_count'].any()
    assert actual['qpos'].dtype == np.float32
    restore = record['kind'] == 'restore'
    layout = layout_constraint.make_constraint_layout(sim._model)
    replay, euler = [], []
    peak = 0.
    for lane in range(len(order)):
        row = _row(model, entry, lane)
        peak = max(peak, _solve(model, sim._model, layout, copy(row), actual, lane))
        if restore:
            mujoco.mj_forward(model, row)
        else:
            integrated = copy(row)
            mujoco.mj_forward(model, integrated)
            integrated.qacc[:] = actual['qacc'][lane]
            mujoco.mj_Euler(model, integrated)
            euler.append(integrated)
            mujoco.mj_step(model, row)
        assert not row.warning.number.any()
        replay.append(row)
    record.update(solve=peak, replay=_ratios(actual, replay),
                  independent=_ratios(actual, independent, independent=True),
                  active=int(actual['efc_active'].sum()), loaded=int(np.count_nonzero(actual['efc_force'])),
                  time_sha256=extension_case_runner.digest(actual['time']),
                  entry_warmstart_sha256=extension_case_runner.digest(entry['qacc_warmstart']),
                  warmstart_sha256=extension_case_runner.digest(actual['qacc_warmstart']))
    if not restore:
        record['replay'].update(_ratios(actual, euler, euler=True))
        np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    return actual


@pytest.fixture(scope='module', params=[*SIZES, ('rig', 129)])
def pair(request):
    unit, count = request.param
    model = _mujoco_reference(unit)
    live, resumed = (_load(unit, count, target, model) for target in (False, True))
    return unit, count, model, live, resumed


@pytest.mark.parametrize('level,cut', [('3', 1), ('4', 4)])
def test_restart(pair, level, cut, tmp_path, record_property):
    unit, count, model, live, resumed = pair
    live.reset()
    if unit == 'rig':
        rig._seed(live, count)
    else:
        inputs = _inputs(model, 0, count)
        live.write(**inputs)
        for name, value in live.read(*inputs).items():
            np.testing.assert_array_equal(value, inputs[name], strict=True)
    entry = live.read(*usd.FIELDS)
    assert not entry['qacc_warmstart'].any()
    rows = [_row(model, entry, lane) for lane in range(count)]
    identity = np.arange(count)
    reverse = identity[::-1]
    path = tmp_path / 'state'
    records = []
    previous = None
    for tick in range(1, cut + 3):
        for row in rows:
            mujoco.mj_step(model, row)
            assert not row.warning.number.any() and not row.ncon
        entry = live.read(*usd.FIELDS)
        records.append(_run(live, live.step, 'live'))
        actual = _check(live, model, entry, rows, identity, records[-1])
        mask = actual['efc_active'].astype(bool)
        if previous is not None:
            records[-1].update(activated=int((~previous & mask).sum()), released=int((previous & ~mask).sum()))
            if tick == 2 and unit != 'rig':
                assert records[-1]['activated'] and records[-1]['released']
        previous = mask
        if tick == cut:
            saved = {name: actual[name] for name in usd.FIELDS}
            assert np.all(saved['time'] > 0) and np.unique(saved['time']).size == count
            assert saved['qacc_warmstart'].all()
            records.append(_run(live, partial(archive.save_state, live, path, env_ids=identity), 'save'))
            records.append(_run(resumed, partial(archive.restore_state, resumed, path, env_ids=reverse), 'restore'))
            restored = resumed.read(*usd.FIELDS, env_ids=reverse)
            usd.check_snapshot(restored, saved)
            forward = [copy(row) for row in rows]
            for row in forward:
                mujoco.mj_forward(model, row)
            _check(resumed, model, restored, forward, reverse, records[-1])
        elif tick > cut:
            restored = resumed.read(*usd.FIELDS, env_ids=reverse)
            usd.check_snapshot(restored, entry)
            records.append(_run(resumed, resumed.step, 'resumed'))
            peer = _check(resumed, model, restored, rows, reverse, records[-1])
            for name, value in actual.items():
                assert peer[name].tobytes() == value.tobytes(), name
    if unit != 'rig':
        assert records[0]['loaded'] and all(record['loaded'] for record in records if record['kind'] == 'resumed')
    record_property('usd_checkpoint', json.dumps(dict(unit=unit, nenv=count, level=level, cut=cut, records=records),
                                                 allow_nan=False))


def test_snapshot_rejects_lost_warmstart():
    model = _mujoco_reference('cm')
    saved = usd.c_step(model, _inputs(model, 0, 7))
    broken = dict(saved, qacc_warmstart=np.zeros_like(saved['qacc_warmstart']))
    with pytest.raises(AssertionError, match='qacc_warmstart'):
        usd.check_snapshot(broken, saved)


SIZES_USD_STEP = (128, 1024)
LEAVES = (*REQUIRED[1:], 'check_state', 'integrate_euler')


def _rows(model, data):
    joint = data.efc_id
    return 2 * joint + (data.qpos[joint] > model.jnt_range[joint, 1])


def _reference(xml, inputs):
    model = mujoco.MjModel.from_xml_string(xml)
    count = len(inputs['qpos'])
    data = mujoco.MjData(model)
    data.qpos[:] = inputs['qpos'][0]
    np.testing.assert_array_equal(inputs['qpos'], 0)
    mujoco.mj_step1(model, data)
    slots = _rows(model, data)
    mujoco.mj_step2(model, data)
    expected = {key: value.astype(np.float32) for key, value in
                _stack([data] * count, (*INPUTS, 'qacc', 'qfrc_constraint')).items()}
    active = np.zeros((count, 2 * model.njnt), bool)
    force = np.zeros(active.shape, np.float32)
    active[:, slots] = True
    force[:, slots] = data.efc_force
    expected.update(efc_active=active, efc_force=force, flags=np.zeros(count, np.int32),
                    overflow_count=np.zeros((count, 3), np.int32))
    return expected, {key: dict(kind='float' if value.dtype == np.float32 else 'exact')
                      for key, value in expected.items()}


def cases_usd_step(capability, seed):
    if capability != 'usd_step':
        raise ValueError(capability)
    for scene, (source, xml) in SCENES.items():
        for count in SIZES_USD_STEP:
            model = compile_usd(source)
            yield dict(name=f'{scene}_{count}', capability=capability, nenv=count, source=model,
                       inputs=dict(qpos=np.zeros((count, model.nq), np.float32)), outputs=OUTPUTS,
                       reference=partial(_reference, xml), segments=LEAVES,
                       models={'integrate_euler': 'quadratic_frictionloss'})


def _ratios_usd_step(got, expected, check=True):
    ratios = {}
    for key, value in expected.items():
        name = 'qacc' if key == 'qacc_warmstart' else key
        ratios[key] = _compare({name: got[key]}, {name: value}, 'step' if key in STATE else 'forward',
                               'float32', check)
    return ratios


def _replay(model, entrance, got, tols):
    count = len(got['time'])
    states = [mujoco.MjData(model) for _ in range(count)]
    force = np.zeros(got['efc_force'].shape)
    active = np.zeros_like(got['efc_active'])
    peaks = Counter()
    for lane, data in enumerate(states):
        for key, values in entrance.items():
            setattr(data, key, values[lane])
        mujoco.mj_step1(model, data)
        mujoco.mj_fwdActuation(model, data)
        mujoco.mj_fwdAcceleration(model, data)
        slots = _rows(model, data)
        active[lane, slots] = True
        mjref.scrub(data, CG.scrub)
        checks = metrics.check_solve(model, data, 'solve_cg@validation', tols, qacc=got['qacc'][lane],
                                     qfrc_constraint=got['qfrc_constraint'][lane],
                                     efc_force=got['efc_force'][lane, slots])
        assert len(checks) == 3 and all(item.ok for item in checks), (lane, [item.line() for item in checks])
        peaks |= Counter({item.field: item.err / item.tol for item in checks})
        mujoco.mj_step2(model, data)
        force[lane, slots] = data.efc_force
    np.testing.assert_array_equal(got['efc_active'], active)
    np.testing.assert_array_equal(got['efc_force'][~active], 0)
    expected = _stack(states, (*INPUTS, 'qacc', 'qfrc_constraint'))
    np.testing.assert_array_equal(np.sign(got['qfrc_constraint']), np.sign(expected['qfrc_constraint']),
                                  err_msg='qfrc_constraint direction')
    return {**_ratios_usd_step(got, dict(expected, efc_force=force)), **peaks}


def _transfer(sim, totals, operation, *args, **kwargs):
    before = boundary(sim)
    start = perf_counter()
    result = operation(*args, **kwargs)
    totals['seconds'] += perf_counter() - start
    totals.update({key: value - before[key] for key, value in boundary(sim).items()})
    return result


def _representatives(values, groups):
    representatives = {}
    for key, array in values.items():
        representatives[key] = array[:groups.max() + 1]
        np.testing.assert_array_equal(array, representatives[key][groups], strict=True, err_msg=key)
    return representatives


def trajectory(scene, count, level, seed=1208):
    source, xml = SCENES[scene]
    model = mujoco.MjModel.from_xml_string(xml)
    tols = metrics.Tolerances.load()
    frames = compare_frames(scene, 8, seed)
    assert frames.qfrc_applied.shape == (8, 74, model.nv)
    groups = np.arange(count) % len(frames.time)
    np.random.default_rng(seed).shuffle(groups[len(frames.time):])
    start = perf_counter()
    sim = load_usd(source, nenv=count, device='trn', dtype=np.float32)
    report = dict(scene=scene, level=level, nenv=count, seed=seed, load_usd_seconds=perf_counter() - start)
    assert sim._model.opt.solver == model.opt.solver == mujoco.mjtSolver.mjSOL_CG
    assert sim._model.opt.iterations == model.opt.iterations == 10
    for key in ('jnt_type', 'jnt_limited', 'jnt_range', 'jnt_axis', 'qpos0'):
        np.testing.assert_array_equal(getattr(sim._model, key), getattr(model, key))
    start = perf_counter()
    sim.step()
    report['cold_step_seconds'] = perf_counter() - start
    transfers = {key: Counter() for key in ('reset', 'entrance', 'write', 'exit')}
    _transfer(sim, transfers['reset'], sim.reset)
    initial = _transfer(sim, transfers['entrance'], sim.read, *INPUTS)
    for value in initial.values():
        assert value.dtype == np.float32
        np.testing.assert_array_equal(value, 0)
    replay, independent, instructions, kernels = {}, {}, Counter(), Counter()
    walls, execution, forces = [], [], []
    previous = initial
    peak = 0
    for index, command in enumerate(frames.qfrc_applied.transpose(1, 0, 2)):
        _transfer(sim, transfers['write'], sim.write, qfrc_applied=command[groups])
        entrance = _transfer(sim, transfers['entrance'], sim.read, *INPUTS, 'qfrc_applied')
        for key in INPUTS:
            np.testing.assert_array_equal(entrance[key], previous[key], strict=True, err_msg=f'{key} step {index}')
        np.testing.assert_array_equal(entrance['qfrc_applied'], command[groups])
        sample = measure(sim, count, ('constraint_assemble', 'solve_cg', *LEAVES))
        account = sample['accounting']
        assert not account['host_copies'] and not account['host_segments']
        walls.append(sample['wall_seconds'])
        execution.extend(sample['execute_seconds'])
        instructions.update(account['totals']['instructions'])
        peak = max(peak, account['totals']['sbuf_peak'])
        launches = Counter(event['kernel'] for event in account['launches'])
        assert launches['cg_iteration'] == model.opt.iterations * (count // 128)
        kernels.update(launches)
        output = _transfer(sim, transfers['exit'], sim.read, *OUTPUTS)
        previous = output
        got = _representatives(output, groups)
        np.testing.assert_array_equal(got['flags'], 0)
        np.testing.assert_array_equal(got['overflow_count'], 0)
        np.testing.assert_array_equal(got['qacc_warmstart'], got['qacc'])
        entry = _representatives(entrance, groups)
        ratios = _replay(model, entry, got, tols)
        if index == 0:
            reversed_force = dict(got, qfrc_constraint=-got['qfrc_constraint'])
            with pytest.raises(AssertionError, match='qfrc_constraint'):
                _replay(model, entry, reversed_force, tols)
        expected = {key: getattr(frames, key)[:, index + 1] for key in STATE}
        expected.update(qacc=frames.qacc[:, index], qacc_warmstart=frames.qacc[:, index],
                        qfrc_constraint=frames.qfrc_constraint[:, index])
        for target, values in ((replay, ratios), (independent, _ratios_usd_step(got, expected, False))):
            for key, value in values.items():
                target[key] = max(target.get(key, 0.), value)
        forces.append(got['qfrc_constraint'])
    forces = np.stack(forces)
    sign = np.array([1, -1])[:model.nv]
    assert (forces[0] * sign > 0).all()
    for phase, direction in zip(np.split(forces[2:], 3), (-sign, sign, -sign), strict=True):
        assert (phase[:12] == 0).any(axis=0).all() and (phase[12:] * direction > 0).any(axis=0).all()
    for name, counts in transfers.items():
        incoming, outgoing = ('in', 'out') if name in ('reset', 'write') else ('out', 'in')
        assert counts[incoming] > 0 and counts[f'bytes_{incoming}'] > 0
        assert counts[outgoing] == counts[f'bytes_{outgoing}'] == 0
    assert len(execution) == sum(kernels.values())
    report.update(steps=len(walls), profiles=len(frames.time), transfers=transfers, launches=kernels,
                  instructions=instructions, sbuf_peak=peak, execute_seconds=sum(execution), wall_seconds=sum(walls),
                  median_step_seconds=float(np.median(walls)), env_steps_per_second=count * len(walls) / sum(walls),
                  replay_max_ratio=replay, independent_max_ratio=independent)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('scene', SCENES)
@pytest.mark.parametrize('count', SIZES_USD_STEP)
def test_compare_level3(scene, count):
    trajectory(scene, count, 3)


@pytest.mark.parametrize('scene', SCENES)
@pytest.mark.parametrize('count', SIZES_USD_STEP)
def test_compare_level4(scene, count):
    trajectory(scene, count, 4)
