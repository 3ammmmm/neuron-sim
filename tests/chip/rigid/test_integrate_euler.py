import hashlib
import json
from copy import copy
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import accounting, launcher, layout, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_euler import reference as numpy_ref
from tests.support.cases.cases import CASES, rebuild
from tests.support import segment_chip_measure as chip_measure
from tests.support.chip_probe import resources
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

ACTUATOR = 'actuator/general_dyntype.xml'
RECIPES = {recipe.label(): recipe for recipe in CASES}
SCENES = (*RECIPES, ACTUATOR)
SOLVER_EXIT_ENTRY_SIZES = (4, 128, 129)
TOLERANCES = chip_measure.metrics.Tolerances.load()


def initial(scene_name, size):
    if scene_name == ACTUATOR:
        mjm = testing.model(scene_name)
        assert mjm.na and mujoco.mjtJoint.mjJNT_SLIDE in mjm.jnt_type
        sources = testing.states(mjm, size, seed=1647)
    else:
        mjm, source = rebuild(RECIPES[scene_name])
        assert mujoco.mjtJoint.mjJNT_FREE in mjm.jnt_type
        if scene_name.startswith('humanoid'):
            assert mujoco.mjtJoint.mjJNT_HINGE in mjm.jnt_type
        sources = [copy(source) for _ in range(size)]
        for index, state in enumerate(sources):
            state.qfrc_applied[2] += index / 16
            state.time += index / 1024
    assert mjm.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
    return mjm, sources


def stack(states, fields):
    return {field: np.stack([getattr(state, field) for state in states]) for field in fields}


def solve(mjm, sources):
    solved = testing.staged(mjm, sources, 'mj_forward')
    for source, state in zip(sources, solved, strict=True):
        assert state.time == source.time and not state.warning.number.any()
        if not mjm.na:
            assert state.nefc and (state.contact.efc_address >= 0).any()
    return solved


def pack(model, solved):
    arrays = stack(solved, (*numpy_ref.BINDING.reads, 'qacc_warmstart'))
    return loader.make_data(model, len(solved), np.float32).replace(
        **{name: value.astype(np.float32) for name, value in arrays.items()})


def launch(model, view):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.runtime import conv as _conv, device as _device

    SEGMENT = integrate_euler.BINDING.segment
    kernel = integrate_euler.build(model)
    state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
    record = launcher.last_run()
    assert state is view._data and record['executed'] == 'chip' and record['uploads'] == 0
    events = record['launches']
    batches = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == batches
    allocated = kernel.sbuf_allocated
    assert 0 < allocated <= _conv.CAPACITY and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert _device.last_allocations() == [dict(kernel=SEGMENT, nenv=count, sbuf_allocated=allocated)
                                          for count in batches]
    for event in events:
        assert event['executed'] == 'chip' and event['kernel'] == SEGMENT and event['seconds'] > 0
        assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
    return [event['seconds'] for event in events]


def compare(table, actual, expected, trajectory=False):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    SEGMENT = integrate_euler.BINDING.segment
    errors = {}
    for name, target in expected.items():
        segment, field = SEGMENT, name
        if trajectory:
            segment, field = ('forward', 'qacc') if name == 'qacc_warmstart' else ('step', name)
        floor, limit = table.lookup(segment, field, 'chip')
        assert actual[name].dtype == np.float32
        stats = chip_measure.compare(actual[name], target, floor)
        if not trajectory:
            assert stats['max_rel'] <= limit, f"{name}: {stats['max_rel']} > {limit} ({segment}.{field})"
        errors[name] = stats['max_rel'] / limit
    return errors


def counterexample(model, table, data, field, **changes):
    from tests.support import kernel_contract_checks as _testing

    wrong = data.replace(**changes)
    view = _testing.resident_view(model, wrong)
    launch(model, view)
    result = view.read(field)
    compare(table, result, {field: getattr(numpy_ref.run(model, wrong), field)})
    expected = getattr(numpy_ref.run(model, data), field)
    with pytest.raises(AssertionError, match=f'^{field}: .* > '):
        compare(table, result, {field: expected})
    return float(np.max(np.abs(result[field] - expected)))


def correctness(scene_name, mjm, model, sources):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    table = TOLERANCES.for_model(scene_name.split('/')[0])
    kernel = integrate_euler.build(model)
    fields = tuple(name for name in numpy_ref.BINDING.writes if name != 'act' or mjm.na)
    assert kernel.output_names == fields
    external = set(kernel.input_names) - set(fields)
    assert external == ({'qacc', 'act_dot'} if mjm.na else {'qacc'})
    trajectory = [copy(state) for state in sources]
    steps = []
    rejected = {}
    for step in range(2):
        solved = solve(mjm, sources)
        data = pack(model, solved)
        if step == 0:
            first = data
            view = _testing.resident_view(model, data)
        else:
            assert not np.array_equal(first.qacc, data.qacc)
            for name in external:
                _device.write(view._data, name, np.arange(data.nenv), getattr(data, name), view._recorder)
            for name, value in view.read(*fields, *external).items():
                np.testing.assert_array_equal(value, getattr(data, name))
        launch(model, view)
        rows = [event['nenv'] for event in _device.last_allocations()]
        actual = view.read(*fields)
        np.testing.assert_array_equal(actual['qacc_warmstart'], data.qacc)
        np.testing.assert_array_equal(actual['time'], data.time + np.float32(mjm.opt.timestep))
        reference_state = numpy_ref.run(model, data)
        replay = compare(table, actual, {name: getattr(reference_state, name) for name in fields})
        for state in solved:
            for name in kernel.input_names:
                if name == 'time':
                    state.time = np.float32(state.time)
                else:
                    value = getattr(state, name)
                    value[:] = value.astype(np.float32)
            mujoco.mj_Euler(mjm, state)
            assert not state.warning.number.any()
        local = compare(table, actual, stack(solved, fields))
        for state in trajectory:
            mujoco.mj_step(mjm, state)
            assert not state.warning.number.any()
        independent = compare(table, actual, stack(trajectory, fields), trajectory=True)
        steps.append(dict(launch_rows=rows, numpy_ref=replay, mj_Euler=local, trajectory=independent))
        if step == 0:
            for index, state in enumerate(sources):
                for name in fields:
                    if name == 'time':
                        state.time = actual[name][index]
                    else:
                        getattr(state, name)[:] = actual[name][index]
    rejected['double_clock'] = counterexample(model, table, data, 'time', time=actual['time'])
    if mjm.na:
        assert not np.array_equal(first.act_dot, data.act_dot)
        rejected['stale_act'] = counterexample(model, table, data, 'act', act=first.act)
        rejected['stale_act_dot'] = counterexample(model, table, data, 'act', act_dot=first.act_dot)
    if scene_name.startswith('humanoid'):
        entry = solve(mjm, sources[:1])[0]
        increment = np.empty((1, mjm.nv))
        mujoco.mj_solveM(mjm, entry, increment, entry.qfrc_constraint[None])
        substitute = data.qacc.copy()
        substitute[0] = entry.qacc_smooth + increment[0]
        rejected['force_backsolve'] = counterexample(model, table, data, 'qvel', qacc=substitute)
    return dict(steps=steps, rejected_max_abs=rejected)


def timing(mjm, model, sources):
    from tests.support import kernel_contract_checks as _testing

    data = pack(model, solve(mjm, sources))
    launch(model, _testing.resident_view(model, data))
    launch_samples = [launch(model, _testing.resident_view(model, data)) for _ in range(5)]
    return dict(launch_seconds=launch_samples, median_step_seconds=median(map(sum, launch_samples)))


def measure(scene_name, size):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    mjm, sources = initial(scene_name, size)
    model = loader.put_model(mjm).cast(np.float32)
    level3 = correctness(scene_name, mjm, model, sources)
    mjm, fresh = initial(scene_name, size)
    level4 = timing(mjm, model, fresh)
    kernel = integrate_euler.build(model)
    return dict(scene=scene_name, nenv=size, G=kernel.G, sbuf_allocated=kernel.sbuf_allocated,
                sbuf_peak=kernel.sbuf_peak, sbuf_estimate=kernel.sbuf_estimate, emitted=kernel.instructions,
                level3=level3, level4=level4)


@pytest.mark.parametrize('scene_name', SCENES)
@pytest.mark.parametrize('size', SOLVER_EXIT_ENTRY_SIZES)
def test_solver_exit_entry(scene_name, size, record_property):
    record_property('trn2', json.dumps(measure(scene_name, size), allow_nan=False))


SEGMENT = 'integrate_euler'
JOINTS = ('free', 'ball')
SPEEDS = {'zero': 0., 'small': .002, 'oblique': 3.}
STEP = .0625
SEED = 1241
FIELDS = ('qpos', 'qvel', 'qacc_warmstart', 'time')
TOL = chip_measure.metrics.Tolerances.load().for_model('*')


def scene(joint):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option integrator="Euler" timestep="{STEP}" gravity="0 0 0"/>
      <worldbody><body><joint type="{joint}"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
      </body></worldbody></mujoco>''')


def inputs(mjm, model, size, motion):
    rng = np.random.default_rng(SEED)
    pairs = size // 2
    quat = rng.normal(size=(pairs, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    quat[::3] *= 1.125
    spin = rng.uniform(.5, 1.5, (pairs, 3)) * [1, -1, 1] * SPEEDS[motion]
    torque = np.roll(spin, 1, axis=1) * .5
    state = mujoco.MjData(mjm)
    data = loader.make_data(model, size, np.float32)
    arrays = {name: np.empty_like(getattr(data, name)) for name in ('qpos', 'qvel', 'qacc', 'time')}
    expected = {name: np.empty_like(getattr(data, name), dtype=float) for name in FIELDS}
    for env in range(size):
        pair = env // 2
        state.time = pair / 1024
        if mjm.nv == 6:
            state.qpos[:3] = [pair / 128, -.5, .25]
            state.qvel[:3] = [.25, -.125, .5]
        state.qpos[-4:] = (quat[pair] * (-1 if env % 2 else 1)).astype('f')
        state.qvel[-3:] = spin[pair].astype('f')
        state.qfrc_applied[-3:] = torque[pair].astype('f')
        mujoco.mj_forward(mjm, state)
        state.qacc[:] = state.qacc.astype('f')
        for name, value in arrays.items():
            value[env] = getattr(state, name)
        mujoco.mj_Euler(mjm, state)
        for name, value in expected.items():
            value[env] = getattr(state, name)
    assert np.linalg.norm(arrays['qpos'][0, -4:]) > 1.1
    return data.replace(**arrays), expected


def error(actual, expected, field=None):
    floor, limit = TOL.lookup(SEGMENT, field, 'chip') if field else (1., 16 * np.finfo(np.float32).eps)
    errors = chip_measure.compare(actual, expected, floor)
    delta = np.abs(actual.astype(float) - expected.astype(float))
    scaled = delta / (np.abs(expected) + floor)
    for key, values in [('abs', delta), ('rel', scaled)]:
        errors[key + '_env'] = int(values.reshape(len(values), -1).max(axis=1).argmax())
    errors['bound_fraction'] = errors['max_rel'] / float(limit)
    assert errors['bound_fraction'] <= 1, (field, errors, limit)
    return errors


def rotation(quat):
    matrix = np.empty((len(quat), 9))
    for row, unit in zip(matrix, quat, strict=True):
        mujoco.mju_quat2Mat(row, unit)
    return matrix.reshape(-1, 3, 3)


def geometry(data, result):
    start = data.qpos[:, -4:].astype(float)
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    quat = result['qpos'][:, -4:].astype(float)
    norm = np.linalg.norm(quat, axis=1)
    unit = quat / norm[:, None]
    increment = STEP * (data.qvel[:, -3:].astype(float) + STEP * data.qacc[:, -3:])
    recovered = np.empty_like(increment)
    for row, end, begin in zip(recovered, unit, start, strict=True):
        mujoco.mju_subQuat(row, end, begin)
    angle = np.linalg.norm(increment, axis=1)[:, None, None]
    axis = increment / np.where(angle[:, 0] == 0, 1., angle[:, 0])
    skew = np.cross(axis[:, None, :], np.eye(3)).transpose(0, 2, 1)
    delta = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    direction = rotation(unit)
    paired = np.arange(len(quat)) ^ 1
    return dict(norm=error(norm, np.ones_like(norm)),
                increment_rad=error(recovered, increment),
                direction=error(direction, rotation(start) @ delta),
                double_cover=error(quat, -quat[paired]),
                paired_direction=error(direction, direction[paired]))


def euler_quaternion_launch(model, view, batches):
    state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
    record = launcher.last_run()
    assert state is view._data and record['executed'] == 'chip' and record['uploads'] == 0
    events = record['launches']
    assert len(events) == batches
    assert all(event['executed'] == 'chip' and event['kernel'] == SEGMENT and event['nenv'] == 128 for event in events)
    return [event['seconds'] * 1e6 for event in events]


def exercise(mjm, model, size, motion, fixed=None):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from tests.support import kernel_contract_checks as _testing

    data, expected = inputs(mjm, model, size, motion)
    reference_data = launcher.run_segment(model, data, SEGMENT, device='reference')
    batches = size // 128
    reads = integrate_euler.build(model).input_names
    digest = hashlib.sha256(b''.join(getattr(data, name).tobytes() for name in reads)).hexdigest()
    outputs = []
    for _ in range(2):
        view = _testing.resident_view(model, data)
        euler_quaternion_launch(model, view, batches)
        outputs.append(view.read(*FIELDS))
    first, second = outputs
    for name, value in first.items():
        assert value.dtype == np.float32 and value.tobytes() == second[name].tobytes(), name
    stats = dict(input_sha256=digest, identical_runs=len(outputs),
                 vs_reference={name: error(first[name], getattr(reference_data, name), name) for name in FIELDS},
                 vs_mujoco={name: error(first[name], expected[name], name) for name in FIELDS},
                 geometry=geometry(data, first))
    if fixed is not None:
        steps = [euler_quaternion_launch(model, view, batches) for _ in range(1000 // batches)]
        times = [sample for step in steps for sample in step]
        assert len(times) == 1000 and min(times) > 0
        duration = median(times)
        stats['timing'] = dict(launches=len(times), launches_per_step=batches, median_launch_us=duration,
                               fixed_us=fixed, fixed_fraction=fixed / duration,
                               us_per_env_step=median(map(sum, steps)) / size)
    return stats


def prepare(joint, size):
    from nki.compiler import driver

    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    mjm = scene(joint)
    model = loader.put_model(mjm).cast(np.float32)
    kernel = integrate_euler.build(model)
    stats = dict(build_sbuf_bytes_per_partition=kernel.sbuf_peak, inputs=list(kernel.input_names))
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, tensors):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), tensors)
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    def measure_motion(motion, fixed=None):
        with patch.object(driver, '_compile_bir_to_neff', observe):
            case = exercise(mjm, model, size, motion, fixed)
        assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
        return case

    return stats, measure_motion


def run(joint, size, fixed):
    stats, measure_motion = prepare(joint, size)
    cases = {motion: measure_motion(motion, fixed) for motion in SPEEDS}
    return dict(resources=stats, cases=cases)


STEPS = {'A': 1 / 64, 'B': 1 / 8}
TIMESTEP_CACHE_FIELDS = ('qvel', 'qpos', 'time', 'qacc_warmstart')
TIMESTEP_CACHE_CASES = [(order, size, sign) for order in ('ABA', 'BAB') for size in (1, 129) for sign in (1, -1)]
SCENE = '''<mujoco>
  <option integrator="Euler" gravity="0 0 0" timestep="{step}"/>
  <worldbody><body><joint type="slide" damping="4"/>
    <inertial mass="2" pos="0 0 0" diaginertia="1 1 1"/>
  </body></worldbody>
</mujoco>'''


def model_for(label):
    return mujoco.MjModel.from_xml_string(SCENE.format(step=STEPS[label]))


@cache
def device_models(sequence):
    return {label: loader.put_model(model_for(label)).cast(np.float32) for label in sequence[:2]}


def reference(mjm, model, size, sign):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    data = loader.make_data(model, size, np.float32)
    expected = {name: np.empty_like(getattr(data, name), dtype=float) for name in TIMESTEP_CACHE_FIELDS}
    state = mujoco.MjData(mjm)
    for env in range(size):
        state.time = .25 + env / 256
        state.qpos[0] = sign * (env / 512 - .125)
        state.qvel[0] = sign * (.5 + env / 256)
        state.qfrc_applied[0] = sign * (10 + env / 32)
        mujoco.mj_forward(mjm, state)
        for name in integrate_euler.BINDING.reads:
            getattr(data, name)[env] = getattr(state, name)
            np.testing.assert_array_equal(getattr(data, name)[env], getattr(state, name))
        mujoco.mj_Euler(mjm, state)
        for name in TIMESTEP_CACHE_FIELDS:
            expected[name][env] = getattr(state, name)
    assert np.all(data.qvel) and np.all(data.qacc) and np.all(model.dof_damping > 0)
    return data, expected


def timestep_cache_launch(model, data):
    from tests.support import kernel_contract_checks as _testing

    view = _testing.resident_view(model, data)
    state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
    record = launcher.last_run()
    assert state is view._data and record['executed'] == 'chip' and record['uploads'] == 0
    events = record['launches']
    assert [event['nenv'] for event in events] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    assert all(event['kernel'] == SEGMENT and event['executed'] == 'chip' and event['seconds'] > 0 for event in events)
    output = view.read(*TIMESTEP_CACHE_FIELDS)
    assert all(value.dtype == np.float32 for value in output.values())
    return output, events


def timestep_cache_compare(actual, expected, stale=False):
    ratios = {}
    for name in TIMESTEP_CACHE_FIELDS[:3] if stale else TIMESTEP_CACHE_FIELDS:
        floor, limit = TOL.lookup(SEGMENT, name, 'chip')
        compared = chip_measure.compare(actual[name], expected[name], floor)
        if stale:
            delta = np.abs(actual[name].astype(float) - expected[name])
            ratio = float(np.min(delta / (np.abs(expected[name]) + floor))) / limit
            assert ratio > 1, (name, ratio)
        else:
            ratio = compared['max_rel'] / limit
            assert ratio <= 1, (name, ratio)
        ratios[name] = ratio
    return ratios


def samples(values, rows):
    return {name: value[rows].reshape(-1).tolist() for name, value in values.items()}


def timestep_cache_measure(order, size, sign):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    models = device_models(order)
    refs = {}
    rows = [0] if size == 1 else [0, 127, 128]
    for label in order[:2]:
        mjm = model_for(label)
        label_inputs, refs[label] = reference(mjm, models[label], size, sign)
        if label == order[0]:
            data = label_inputs
        else:
            for name in integrate_euler.BINDING.reads:
                np.testing.assert_array_equal(getattr(data, name), getattr(label_inputs, name), strict=True)
    independent = {}
    runs = []
    for label in order[:2]:
        isolated = device_models(label)[label]
        assert isolated is not models[label]
        actual, events = timestep_cache_launch(isolated, data)
        independent[label] = actual
        runs.append(dict(mode='independent', model=label, launches=events, output=samples(actual, rows),
                         vs_c=timestep_cache_compare(actual, refs[label])))
    previous = None
    for label in order:
        actual, events = timestep_cache_launch(models[label], data)
        run_entry = dict(mode='interleaved', model=label, launches=events, output=samples(actual, rows),
                   vs_c=timestep_cache_compare(actual, refs[label]),
                   vs_independent=timestep_cache_compare(actual, independent[label]))
        for name in TIMESTEP_CACHE_FIELDS[:3]:
            assert np.all(actual[name] != getattr(data, name)), name
        if previous is not None:
            run_entry['stale_step'] = STEPS[previous]
            run_entry['vs_stale_c_min'] = timestep_cache_compare(actual, refs[previous], stale=True)
        previous = label
        runs.append(run_entry)
    kernels = [integrate_euler.build(models[label]) for label in STEPS]
    assert kernels[0] is not kernels[1] and kernels[0].input_names == kernels[1].input_names
    assert kernels[0].shapes == kernels[1].shapes
    fields = {name: getattr(data, name) for name in kernels[0].input_names}
    digest = hashlib.sha256(b''.join(value.tobytes() for value in fields.values())).hexdigest()
    return dict(order=order, nenv=size, sign=sign, rows=rows, inputs=samples(fields, rows), input_sha256=digest,
                c={label: samples(values, rows) for label, values in refs.items()}, runs=runs)


META = dict(segment=SEGMENT, target='trn2', dtype='float32', G=1, full_steps=0, timestep=STEPS, scene=SCENE,
            ratios='Reference chip max error / limit over all rows; vs_stale_c_min uses the minimum instead.',
            reproduce='python -m tests.chip.rigid.test_integrate_euler')

DISABLED = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
DAMPING = {'A': (3, 17), 'B': (3, 17), 'C': (17, 3), 'Z': (0, 0), 'W': (0, 0)}
DAMPING_OPTION_CASES = {'ABA': 257, 'BAB': 129, 'ACA': 129, 'CAC': 7, 'ZWZ': 129, 'WZW': 1}
SEPARATE = ('BAB', 'CAC', 'WZW')
STATE = ('qpos', 'qvel', 'time')
DYNAMICS = ('qacc', 'M', 'qfrc_smooth', 'qfrc_constraint')
OUTPUTS = (*STATE, 'qacc_warmstart')
DAMPING_OPTION_TOL = metrics.Tolerances.load().for_model('*')


def _source(role):
    first, second = DAMPING[role]
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".03125" gravity="0 0 0" integrator="Euler"/>
      <worldbody><body>
        <joint type="slide" axis="1 0 0" damping="{first}"/>
        <joint type="slide" axis="3 4 0" damping="{second}"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body></worldbody></mujoco>''')
    source.opt.disableflags = DISABLED if role in 'BW' else 0
    return source


def _model(source):
    return loader.put_model(source).cast(np.float32)


def _initial(size):
    offset = np.arange(size, dtype=np.float32) / 512
    return dict(qpos=np.column_stack((.25 + offset, -.75 + offset)),
                qvel=np.column_stack((1 + offset, -.625 - offset)), time=.125 + offset)


def _frame(source, model, start, step):
    size = len(start['time'])
    data = loader.make_data(model, size, np.float32)
    dynamics = {name: np.empty_like(getattr(data, name)) for name in DYNAMICS}
    row = mujoco.MjData(source)
    for env in range(size):
        row.qpos[:], row.qvel[:], row.time = (start[name][env] for name in STATE)
        row.qfrc_applied[:] = (-5 - step - env / 128, 4 + step + env / 256)
        mujoco.mj_forward(source, row)
        for name, values in dynamics.items():
            values[env] = getattr(row, name)
    assert np.all(dynamics['M'][:, 1] != 0) and np.all(dynamics['qacc'] != 0)
    assert np.all(start['qvel'] != 0)
    return data.replace(**start, **dynamics)


def _reference(source, frame):
    row = mujoco.MjData(source)
    result = {name: np.empty_like(getattr(frame, name), dtype=float) for name in OUTPUTS}
    for env in range(frame.nenv):
        row.time = frame.time[env]
        for name in ('qpos', 'qvel', *DYNAMICS):
            getattr(row, name)[:] = getattr(frame, name)[env]
        mujoco.mj_Euler(source, row)
        for name, values in result.items():
            values[env] = getattr(row, name)
    return result


def _check(name, actual, expected):
    floor, limit = DAMPING_OPTION_TOL.lookup(SEGMENT, name, 'chip')
    return metrics.check_array(name, actual, expected, floor, limit, 'float32')


def _launch(role, model, resident, frame, expected):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.runtime import device as _device

    flags = DISABLED if role in 'BW' else 0
    assert model.opt.disableflags == flags
    np.testing.assert_array_equal(model.dof_damping, DAMPING[role])
    kernel = integrate_euler.build(model)
    implicit = not flags and any(DAMPING[role])
    assert kernel.input_names == ('qpos', 'qvel', 'qacc', 'time', *(DYNAMICS[1:] if implicit else ()))
    assert kernel.output_names == OUTPUTS
    for name in (*STATE, *DYNAMICS):
        np.testing.assert_array_equal(_device.read_field(resident, name), getattr(frame, name))
    result = launcher.run_segment(model, resident, SEGMENT, device='trn')
    record = launcher.last_run()
    assert result is resident and record['execution'] == 'chip' and record['uploads'] == 0
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, frame.nenv - pos) for pos in range(0, frame.nenv, 128)]
    for item in launches:
        assert item['kernel'] == SEGMENT and item['executed'] == 'chip' and item['seconds'] > 0
        assert item['instructions'] == kernel.instructions and item['sbuf_peak'] == kernel.sbuf_peak
    assert set(OUTPUTS) <= resident.written
    for name in DYNAMICS:
        np.testing.assert_array_equal(_device.read_field(resident, name), getattr(frame, name))
    actual = {name: _device.read_field(result, name) for name in OUTPUTS}
    errors = {}
    for name, values in actual.items():
        assert values.dtype == np.float32 and np.isfinite(values).all()
        check = _check(name, values, expected[name])
        assert check.ok, check.line()
        errors[name] = float(check.err)
    np.testing.assert_array_equal(actual['qacc_warmstart'], frame.qacc)
    return actual, errors, [item['seconds'] * 1e6 for item in launches]


def _digest(arrays):
    return hashlib.sha256(b''.join(array.tobytes() for array in arrays)).hexdigest()


def _run(chain):
    from neuron_sim.runtime import device as _device

    size = DAMPING_OPTION_CASES[chain]
    sources = {role: _source(role) for role in chain[:2]}
    models = {role: _model(source) for role, source in sources.items()}
    shapes = [tuple((name, spec.kind, layout.field_shapes(spec, model)) for name, spec in layout.table(model).items())
              for model in models.values()]
    assert shapes[0] == shapes[1]
    states, committed = {}, {}
    frames, measurements = [], []
    recorder = accounting.Recorder()
    for step, role in enumerate(chain):
        source, model = sources[role], models[role]
        slot = role if chain in SEPARATE else 'shared'
        previous = committed.get(slot)
        start = _initial(size) if previous is None else {name: previous[name] for name in STATE}
        frame = _frame(source, model, start, step if previous is not None else 0)
        expected = _reference(source, frame)
        alternate = chain[1] if role == chain[0] else chain[0]
        other = _reference(sources[alternate], frame)
        if slot not in states:
            states[slot] = _device.upload(model, frame)
        else:
            for name in DYNAMICS:
                _device.write(states[slot], name, np.arange(size), getattr(frame, name), recorder)
        actual, errors, times = _launch(role, model, states[slot], frame, expected)
        committed[slot] = actual
        for idle in states.keys() - {slot}:
            for name in OUTPUTS:
                np.testing.assert_array_equal(_device.read_field(states[idle], name), committed[idle][name])
        for name in ('qpos', 'qvel'):
            if any(DAMPING[role]):
                assert not _check(name, actual[name], other[name]).ok
            else:
                np.testing.assert_array_equal(expected[name], other[name])
        frames.append((frame, expected, actual))
        measurements.append(dict(role=role, flags=int(model.opt.disableflags), damping=model.dof_damping.tolist(),
                                 input_sha256=_digest(getattr(frame, name) for name in (*STATE, *DYNAMICS)),
                                 output_sha256=_digest(actual.values()), errors=errors, resident_us=times,
                                 last_env={name: values[-1].tolist() for name, values in actual.items()},
                                 alternate_qvel_gap=float(np.max(np.abs(expected['qvel'] - other['qvel'])))))

    if chain in ('BAB', 'WZW'):
        first, second = measurements[:2]
        assert first['input_sha256'] == second['input_sha256']
        assert (first['output_sha256'] == second['output_sha256']) == (chain == 'WZW')

    for entry, (frame, expected, actual) in zip(measurements, frames, strict=True):
        role = entry['role']
        cold = _model(_source(role))
        replay, errors, times = _launch(role, cold, _device.upload(cold, frame), frame, expected)
        for name in OUTPUTS:
            assert replay[name].tobytes() == actual[name].tobytes(), name
        entry.update(cold_us=times, cold_errors=errors)
    return measurements
