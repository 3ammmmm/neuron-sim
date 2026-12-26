"""Keep pre-Euler observations distinct from the next resident pose.

One position sensor family, with same-frame MuJoCo inputs.
"""

import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.sensors.core.sensor_pos_frame import reference as numpy_ref
from tests.chip.runtime.test_launcher import XML, _slots
from tests.support.chip_probe import ENGINES
from tests.support.segment_chip_measure import metrics, mjref, segments
from tests.chip.runtime import test_launcher as moving
from tests.chip.runtime import test_launcher as origins
from tests.support.chip_probe import resources
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

POSE, OBS, EULER = 'kinematics', 'sensor_pos_frame', 'integrate_euler'
STATE = ('qpos', 'qvel', 'time')
TOL = metrics.Tolerances.load().for_model('*')

motion_scene = moving.scene
SEGMENT = numpy_ref.BINDING.segment
TOLERANCES = chip_measure.metrics.Tolerances.load().for_model('*')
FLOOR, LIMIT = TOLERANCES.lookup(SEGMENT, 'sensordata', 'chip')
PAIRS = {'world': ('site', 'tip', ''), 'fixed': ('site', 'tip', 'anchor'),
         'left': ('site', 'tip', 'left'), 'right': ('site', 'tip', 'right'),
         'shared': ('geom', 'offset', 'left')}


@pytest.fixture(scope='module')
def scene():
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    source = mjref.round_model_f32(mj.MjModel.from_xml_string(XML))
    model = loader.put_model(source).cast(np.float32)
    modules = (kinematics, sensor_pos_frame, integrate_euler)
    kernels = {module.BINDING.segment: module.build(model) for module in modules}
    order = [(step.name, step.stage) for step in plan.build_plan(model).steps if step.name in kernels]
    assert order == [(POSE, 'position'), (OBS, 'position'), (EULER, 'integrate')]
    assert kernels[EULER].input_names == ('qpos', 'qvel', 'qacc', 'time')
    report = dict(model='site motion derivative XML', target='trn2', device='trn', executed='chip', mujoco=mj.__version__,
                  order=[POSE, OBS, EULER, POSE, OBS], builds=[], runs=[], replay_chip={}, replay_C_float32={},
                  trajectory_float32={}, ratios='max error / tolerance; rejected: minimum over lanes',
                  launch_seconds='session.execute by order, then by batch', sbuf_units='bytes/partition')
    compile_neff = _device._compile_neff

    def measure(kernel, folder):
        result = compile_neff(kernel, folder)
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        assert counts and counts.keys() <= ENGINES.keys()
        report['builds'].append(dict(segment=kernel.segment, nenv=report['runs'][-1]['nenv'], G=kernel.G,
                                     inputs=kernel.input_names or kernel.reads, shapes=kernel.shapes,
                                     outputs=kernel.output_names or kernel.writes,
                                     neff_bytes=Path(result[0].neff_path).stat().st_size,
                                     instructions={name: counts[key] for key, name in ENGINES.items()},
                                     sbuf_estimate=kernel.sbuf_estimate, sbuf_peak=kernel.sbuf_peak,
                                     sbuf_allocated=kernel.sbuf_allocated))
        return result

    with patch.object(_device, '_compile_neff', measure):
        yield source, model, kernels, report
    if path := os.getenv('OBSERVATION_EPOCH_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _inputs(source, model, nenv, angle, direction):
    entry = loader.make_data(model, nenv, np.float32)
    lane = np.arange(nenv, dtype=np.float32) / 256
    entry.qpos[:] = np.column_stack((lane - angle / 2, angle + lane / 2))
    entry.qvel[:] = direction * np.column_stack((24 + lane, 48 - lane))
    entry.time[:] = .125 + lane
    entry.sensordata[:] = -100 - np.arange(source.nsensordata)
    entry.site_xpos[:] = -20
    rows = []
    for index in range(nenv):
        data = mj.MjData(source)
        data.qpos[:], data.qvel[:], data.time = entry.qpos[index], entry.qvel[index], entry.time[index]
        mj.mj_forward(source, data)
        entry.qacc[index] = data.qacc
        rows.append(data)

    def snapshot(field):
        return np.stack([getattr(row, field) for row in rows])

    observations = [snapshot('sensordata')]
    for row in rows:
        mj.mj_step(source, row)
    state = {field: snapshot(field) for field in STATE}
    for row in rows:
        mj.mj_forward(source, row)
    observations.append(snapshot('sensordata'))
    for row in rows:
        mj.mj_step(source, row)
        mj.mj_forward(source, row)
        assert not row.warning.number.any()
    observations.append(snapshot('sensordata'))
    return entry, state, observations


def _compare(stage, field, actual, expected, level='float32'):
    return metrics.check_array(field, actual, expected.astype(np.float64), *TOL.lookup(stage, field, level), 'float32')


def _check(table, stage, field, actual, expected, level='float32'):
    result = _compare(stage, field, actual, expected, level)
    assert result.ok and result.n, f'{stage}: {result.line()}'
    key = f'{stage}.{field}'
    table[key] = max(table.get(key, 0.), float(result.err / result.tol))


def _replay_c(source, stage, inputs, outputs):
    execute = {POSE: mj.mj_kinematics, OBS: mj.mj_sensorPos, EULER: mj.mj_Euler}[stage]
    expected = {name: np.empty_like(value, dtype=np.float64) for name, value in outputs.items()}
    for index in range(len(next(iter(inputs.values())))):
        row = mj.MjData(source)
        for name, values in inputs.items():
            if name == 'time':
                row.time = values[index]
            else:
                getattr(row, name).flat[:] = values[index].ravel()
        execute(source, row)
        for name, values in expected.items():
            values[index] = np.asarray(getattr(row, name)).reshape(values.shape[1:])
    return expected


def _launch(scene, view, entry, stage, run):
    from neuron_sim.runtime import conv as _conv, device as _device

    source, model, kernels, report = scene
    kernel = kernels[stage]
    inputs = view.read(*(kernel.input_names or kernel.reads))
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, getattr(entry, name), strict=True, err_msg=name)
    replay = launcher.run_segment(model, entry.replace(**inputs), stage, device='reference')
    assert launcher.run_segment(model, view._data, stage, device='trn') is view._data
    record = launcher.last_run()
    assert record['execution'] == 'chip' and record['device'] == 'trn' and not record['uploads']
    events = record['launches']
    assert [event['nenv'] for event in events] == run['batches']
    for event, allocation in zip(events, _device.last_allocations(), strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == stage and event['seconds'] > 0
        assert 0 < event['sbuf_peak'] == kernel.sbuf_peak <= _conv.CAPACITY
        assert event['instructions'] == kernel.instructions and sum(event['instructions'].values()) > 0
        assert allocation['kernel'] == stage and allocation['nenv'] == event['nenv']
        assert 0 < allocation['sbuf_allocated'] <= _conv.CAPACITY
        assert allocation['sbuf_allocated'] == kernel.sbuf_allocated
    run['launch_seconds'].append([event['seconds'] for event in events])
    outputs = view.read(*(kernel.output_names or kernel.writes))
    reference = _replay_c(source, stage, inputs, outputs)
    for name, value in outputs.items():
        _check(report['replay_chip'], stage, name, value, getattr(replay, name), 'chip')
        _check(report['replay_C_float32'], stage, name, value, reference[name])
    if stage == OBS:
        owned = segments.get(OBS).index(source)['sensordata']
        other = np.setdiff1d(np.arange(source.nsensordata), owned)
        np.testing.assert_array_equal(outputs['sensordata'][:, other], inputs['sensordata'][:, other])
    else:
        np.testing.assert_array_equal(view.read('sensordata')['sensordata'], entry.sensordata)
    return entry.replace(**outputs)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('angle', [-.875, .5])
@pytest.mark.parametrize('direction', [-1, 1])
def test_observation_epoch(scene, nenv, angle, direction):
    from tests.support import kernel_contract_checks as _testing

    source, model, _, report = scene
    run = dict(nenv=nenv, angle=angle, direction=direction, launch_seconds=[], rejected={},
               batches=[min(128, nenv - start) for start in range(0, nenv, 128)])
    report['runs'].append(run)
    entry, expected, observations = _inputs(source, model, nenv, angle, direction)
    view = _testing.resident_view(model, entry)
    pose = _launch(scene, view, entry, POSE, run)
    current = _launch(scene, view, pose, OBS, run)
    saved = current.sensordata.copy()
    advanced = _launch(scene, view, current, EULER, run)
    next_pose = _launch(scene, view, advanced, POSE, run)
    following = _launch(scene, view, next_pose, OBS, run)
    assert not np.shares_memory(current.sensordata, following.sensordata)
    np.testing.assert_array_equal(current.sensordata, saved)
    for name, actual in view.read(*STATE).items():
        np.testing.assert_array_equal(actual, getattr(advanced, name), strict=True)
        _check(report['trajectory_float32'], 'step', name, actual, expected[name])
    stale = launcher.run_segment(model, next_pose.replace(site_xpos=pose.site_xpos, site_xmat=pose.site_xmat),
                                 OBS, device='reference')
    slots = _slots(source)
    for sensor in ('world_p', 'relative_p'):
        part = slots[sensor]
        for result, reference in zip((current, following), observations[:2], strict=True):
            _check(report['trajectory_float32'], 'forward', 'sensordata',
                   result.sensordata[:, part], reference[:, part])
        for fault, wrong, target in [('post_as_current', following.sensordata, 0),
                                     ('one_frame_early', following.sensordata, 2),
                                     ('stale_pose', stale.sensordata, 1)]:
            check = _compare('forward', 'sensordata', wrong[:, part], observations[target][:, part])
            assert not check.ok and min(check.per_env) > check.tol, (sensor, fault, check.line())
            run['rejected'][f'{sensor}.{fault}'] = float(min(check.per_env) / check.tol)


def source_model():
    sensors = ['<clock/>']
    for index, kind in enumerate(origins.KINDS):
        for label in reversed(PAIRS) if index % 2 else PAIRS:
            objtype, objname, ref = PAIRS[label]
            reference = f'reftype="site" refname="{ref}"' if ref else ''
            sensors.append(f'<{kind} name="{label}_{kind}" objtype="{objtype}" objname="{objname}" {reference}/>')
            sensors.append('<clock/>')
    return mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <site name="anchor" pos=".24 -.38 .13" quat="1 .3 -.1 -.4"/>
      <body><freejoint/><geom size=".08"/><site name="left" pos=".2 -.1 .13" quat="1 .2 .1 -.3"/></body>
      <body><freejoint/><geom size=".08"/><site name="tip" pos="-.14 .17 .25" quat="1 -.2 .3 .1"/></body>
      <body><freejoint/><geom name="offset" size=".08" pos=".15 -.1 .22" quat="1 .1 -.2 .3"/>
        <site name="right" pos=".1 .25 -.2" quat="1 .3 -.1 .2"/></body>
    </worldbody><sensor>{''.join(sensors)}</sensor></mujoco>''')


def dispatched(source):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    model = loader.put_model(source)
    steps = plan.build_plan(model).steps
    step, = (item for item in steps if item.stage == 'position' and item.group == 'sensors'
             and mj.mjtSensor.mjSENS_FRAMEPOS in plan.SENSOR_FAMILIES[item.name][1])
    assert step.kind == 'segment' and step.name == SEGMENT and numpy_ref.BINDING == sensor_pos_frame.BINDING
    assert next(index for index, item in enumerate(steps) if item.name == 'kinematics') < steps.index(step)
    return model


@pytest.fixture(scope='module')
def sensor_position_reference_entry_scene(motion_scene):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    assert TOLERANCES.has_chip()
    source = source_model()
    model = dispatched(source)
    normal = sensor_pos_frame.build(model)
    slots = {source.sensor(index).name: [int(start), int(start + source.sensor_dim[index])]
             for index, start in enumerate(source.sensor_adr) if source.sensor_type[index] != mj.mjtSensor.mjSENS_CLOCK}
    assert len(slots) == len(PAIRS) * len(origins.KINDS)
    report = dict(scope='single family only', segment=SEGMENT, target='trn2', core=_device._CORE,
                  dtype='float32', G=1,
                  reference='same-frame mj_forward; mj_sensorPos and the NumPy reference on float32 entry',
                  inputs=dict(zip(normal.input_names, normal.shapes, strict=True)), emitted=normal.instructions,
                  timing='resident run_segment and sum of blocking execute; level4 excludes warmup, upload '
                         'and readback',
                  rule='chip / * / sensordata', slots_half_open=slots, builds=[], level3=[], level4=[], rejected=[])
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        started = perf_counter()
        result = compile_neff(kernel, folder)
        assert kernel.segment == SEGMENT
        stats = dict(compile_seconds=perf_counter() - started, normal_model=kernel is normal, **resources(Path(folder)))
        assert 0 < stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated <= 212984
        assert stats['instructions']['DMA'] > 0 and sum(stats['instructions'].values()) > stats['instructions']['DMA']
        report['builds'].append(stats)
        return result

    with patch.object(_device, '_compile_neff', observe):
        yield source, model, slots, report, motion_scene[0]
    if path := os.getenv('SENSOR_POSITION_REFERENCE_ENTRY_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def inputs(scene, nenv, frame):
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    source, model, _, _, pair = scene
    rows = []
    for row in range(nenv):
        phase = row * 128 / max(128, nenv - 1)
        data = origins._row(source, 'both', frame, phase)
        if frame == 'combined':
            data.qpos[7:14] = moving._state(pair, 'relative', 1, phase).qpos[7:14]
            mj.mj_forward(source, data)
        rows.append(data)
    expected = np.stack([row.sensordata for row in rows])
    sentinel = -1000 - np.arange(expected.size, dtype=np.float32).reshape(expected.shape)
    for row, guard in zip(rows, sentinel, strict=True):
        row.sensordata[:] = guard
    state = loader.put_data(source, rows, model, dtype=np.float32)
    for name in sensor_pos_frame.build(model).input_names:
        if name != 'sensordata':
            for row, values in zip(rows, getattr(state, name), strict=True):
                getattr(row, name)[:] = values.reshape(getattr(row, name).shape)
    for row in rows:
        mj.mj_sensorPos(source, row)
    return state, expected, np.stack([row.sensordata for row in rows])


def launch(model, state):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame

    resident = _device.upload(model, state)
    started = perf_counter()
    result = launcher.run_segment(model, resident, SEGMENT, device='trn')
    elapsed = perf_counter() - started
    record = launcher.last_run()
    assert result is resident and record['device'] == 'trn' and record['execution'] == 'chip'
    assert record['uploads'] == 0 and record['kernel_module'] == ops.label('sensor_pos_frame', 'kernel')
    batches = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in record['launches']] == batches
    allocations = _device.last_allocations()
    for event, allocation in zip(record['launches'], allocations, strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == allocation['kernel'] == SEGMENT
        assert event['seconds'] > 0 and event['nenv'] == allocation['nenv']
        assert 0 < allocation['sbuf_allocated'] == sensor_pos_frame.build(model).sbuf_allocated <= 212984
    timing = dict(batches=batches, resident_seconds=elapsed,
                  execute_seconds=sum(item['seconds'] for item in record['launches']))
    return _device.read_field(result, 'sensordata'), timing


def check(actual, expected, sentinel, slots):
    assert actual.dtype == np.float32 and actual.shape == expected.shape == sentinel.shape
    untouched = np.ones(actual.shape[1], bool)
    errors = {}
    for name, (start, stop) in slots.items():
        untouched[start:stop] = False
        stats = chip_measure.compare(actual[:, start:stop], expected[:, start:stop], FLOOR)
        assert stats['max_rel'] <= LIMIT, f'{name} exceeds chip tolerance: {stats}'
        kind = name.split('_')[1]
        errors[kind] = max(errors.get(kind, 0.), stats['max_rel'])
    assert untouched.sum() == len(slots) + 1
    assert actual[:, untouched].tobytes() == sentinel[:, untouched].tobytes()
    return errors


@pytest.mark.parametrize('nenv', [4, 128, 129])
@pytest.mark.parametrize('frame', ['base', 'common', 'combined'])
def test_level3(sensor_position_reference_entry_scene, nenv, frame):
    _, model, slots, report, _ = sensor_position_reference_entry_scene
    state, forward, entry = inputs(sensor_position_reference_entry_scene, nenv, frame)
    with chip_measure.kernel_compare.SimWatch(chip_measure.ROOT) as watch:
        actual, run = launch(model, state)
    assert all(result.ok for result in watch.chip_verdict())
    reference = numpy_ref.run(model.cast(state.dtype), state).sensordata
    report['level3'].append(dict(nenv=nenv, frame=frame, **run,
                                 vs_reference=check(actual, reference, state.sensordata, slots),
                                 vs_entry=check(actual, entry, state.sensordata, slots),
                                 vs_forward=check(actual, forward, state.sensordata, slots)))


@pytest.mark.parametrize('fault,channel', [('swap', 'left'), ('stale', 'world'), ('address', 'left'),
                                           ('cross_env', 'left')])
def test_reject(sensor_position_reference_entry_scene, fault, channel):
    source, model, slots, report, _ = sensor_position_reference_entry_scene
    state, _, entry = inputs(sensor_position_reference_entry_scene, 129, 'combined')
    if fault in ('swap', 'address'):
        bad = source_model()
        left, right = (bad.sensor(f'{name}_framepos').id for name in ('left', 'right'))
        if fault == 'swap':
            bad.sensor_refid[[left, right]] = bad.sensor_refid[[right, left]]
        else:
            bad.sensor_adr[left] += 1
        model = dispatched(bad)
    elif fault == 'stale':
        state, _, _ = inputs(sensor_position_reference_entry_scene, 129, 'base')
    else:
        positions = state.site_xpos.copy()
        left = source.site('left').id
        positions[[0, 128], left] = positions[[128, 0], left]
        state = state.replace(site_xpos=positions)
    actual, run = launch(model, state)
    with pytest.raises(AssertionError, match=f'{channel}_framepos exceeds chip tolerance'):
        check(actual, entry, state.sensordata, slots)
    report['rejected'].append(dict(fault=fault, channel=f'{channel}_framepos', **run))


@pytest.mark.parametrize('nenv', [4, 128, 129, 1024])
def test_level4(sensor_position_reference_entry_scene, nenv):
    _, model, slots, report, _ = sensor_position_reference_entry_scene
    state, _, entry = inputs(sensor_position_reference_entry_scene, nenv, 'combined')
    with chip_measure.kernel_compare.SimWatch(chip_measure.ROOT) as watch:
        warm, _ = launch(model, state)
    assert all(result.ok for result in watch.chip_verdict())
    check(warm, entry, state.sensordata, slots)
    samples = []
    for _ in range(5):
        actual, run = launch(model, state)
        assert actual.tobytes() == warm.tobytes()
        samples.append(run)
    report['level4'].append(dict(nenv=nenv, samples=samples,
                                 median_resident_seconds=median(run['resident_seconds'] for run in samples)))
