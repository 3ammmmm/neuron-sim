"""Interleaved reads of two resident trial states, without an RK4 commit.

Shared trial position, branch-local velocity and post-consumer HBM reuse.
"""

from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

XML = """
<mujoco>
  <option integrator="RK4" timestep="0.125"/>
  <worldbody>
    <body><joint type="hinge" axis="0 0 1"/>
      <geom type="sphere" size=".05" pos=".1 0 0"/>
      <body pos=".4 .1 0"><joint type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".04"/><site pos=".2 .1 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
SOURCE = mujoco.MjModel.from_xml_string(XML)
HALF = SOURCE.opt.timestep / 2
TOL = chip_measure.metrics.Tolerances.load().for_model('*')
STATE = ('qpos', 'qvel', 'time')
SIZES = (1, 7, 129)
MODES = ('velocity_only', 'position_only', 'both')
FAULTS = {'qpos': 'position_only', 'qvel': 'velocity_only', 'cdof': 'position_only'}


def _plan(model, fault):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.runtime.resident_plan import Plan, Stage

    trial = _rk4_smooth_stage._state_kernel(model, 1, HALF)
    frames, center, velocity = kinematics.build(model), com_pos.build(model), com_vel.build(model)
    values, steps = {}, []

    def add(path, kernel, inputs, suffix, auxiliary=None):
        outputs = {name: f'{name}_{suffix}' for name in kernel.writes}
        values.update({value: name for name, value in outputs.items()})
        steps.append(Stage(path, kernel, inputs, outputs, auxiliary=auxiliary or {}))
        return outputs

    initial = {name: name for name in STATE}
    rates = dict(position_rate='qvel', previous_qacc='qacc')
    for version, rate, accel in [('A', 'qvel', 'qacc'), ('B', 'qacc_warmstart', 'qacc_smooth')]:
        add('trial_' + version, trial, dict(initial, position_rate=rate, previous_qacc=accel), version, rates)
    for index, version in enumerate('ABA'):
        suffix = f'{version}{index}'
        position = 'B' if index == 2 and fault == 'qpos' else version
        speed = 'B' if index == 2 and fault == 'qvel' else version
        pose = add('pose_' + suffix, frames, {'qpos': 'qpos_' + position}, suffix)
        mass = add('mass_' + suffix, center, {name: pose[name] for name in center.reads}, suffix)
        basis = 'cdof_B1' if index == 2 and fault == 'cdof' else mass['cdof']
        add('velocity_' + suffix, velocity, dict(qvel='qvel_' + speed, cdof=basis), suffix)
    inputs = dict(initial, qacc='qacc', qacc_warmstart='qacc_warmstart', qacc_smooth='qacc_smooth')
    return Plan(inputs, values, tuple(steps), {})


def _inputs(nenv, mode):
    lane = np.arange(nenv, dtype=np.float32) / 256
    offset = lane[:, None]
    velocity = np.array([1.25, -.75], np.float32) + offset
    acceleration = np.array([2., 3.], np.float32) - offset
    return dict(qpos=np.array([.125, .0625], np.float32) + offset, qvel=velocity, time=1 + lane,
                qacc=acceleration, qacc_warmstart=velocity if mode == 'velocity_only' else -velocity,
                qacc_smooth=acceleration if mode == 'position_only' else -acceleration)


@cache
def _resident(nenv, fault):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.resident_plan import bind

    model = loader.put_model(SOURCE).cast(np.float32)
    host = loader.make_data(model, nenv, np.float32)
    for name, array in _inputs(nenv, 'both').items():
        getattr(host, name)[:] = array
    return bind(model, _device.upload(model, host), _plan(model, fault))


def _replay(initial, version, fields):
    rate = initial['qvel' if version == 'A' else 'qacc_warmstart']
    accel = initial['qacc' if version == 'A' else 'qacc_smooth']
    data = mujoco.MjData(SOURCE)
    rows = {name: [] for name in fields}
    for index, position in enumerate(initial['qpos']):
        data.qpos[:] = position
        mujoco.mj_integratePos(SOURCE, data.qpos, rate[index].astype(np.float64), HALF)
        data.qvel[:] = initial['qvel'][index] + HALF * accel[index].astype(np.float64)
        data.time = float(initial['time'][index]) + HALF
        mujoco.mj_fwdPosition(SOURCE, data)
        mujoco.mj_comVel(SOURCE, data)
        for name in fields:
            rows[name].append(np.array(getattr(data, name)))
    return {name: np.stack(samples) for name, samples in rows.items()}


def _compare(segment, actual, expected):
    testing.assert_fields(actual, expected, segment, dtype=np.float32)
    ratios = {}
    for name, reference in expected.items():
        floor, limit = TOL.lookup(segment, name, 'chip')
        target = reference.astype(np.float32).astype(np.float64)
        error = np.max(np.abs(actual[name] - target) / (np.abs(target) + floor))
        assert error <= limit, f'{name}: {error} > {limit}'
        ratios[name] = float(error / limit)
    return ratios


def _execute(bound):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    execute = type(session).execute
    steps = bound.program.steps
    handles = {id(tensor.tensor_ref): (value, batch) for value in bound.program.specs
               for batch, tensor in enumerate(bound.tensors(value))}
    assert len(handles) == len(bound.program.specs) * bound.batches
    events = []

    def trace(engine, executable, inputs, outputs):
        index, batch = divmod(len(events), bound.batches)
        step = steps[index]
        _, sources, targets = bound.calls[index]
        for refs, ports, bindings in ((inputs, sources, step.inputs), (outputs, targets, step.outputs)):
            actual = {ports[key]: handles[id(ref)] for key, ref in refs.items()}
            assert actual == {port: (value, batch) for port, value in bindings.items()}
        result = execute(engine, executable, inputs, outputs)
        events.append((step.path, batch))
        return result

    def forbidden(*args, **kwargs):
        pytest.fail('host transfer inside resident plan')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(session), 'execute', trace)
        for method in ('numpy', 'from_numpy', 'write_from_numpy'):
            patch.setattr(runtime.NrtpyTensor, method, forbidden)
        for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer'):
            patch.setattr(type(session), method, forbidden)
        launches = bound.run()
    assert events == [(event['path'], event['batch']) for event in launches] == [
        (step.path, batch) for step in steps for batch in range(bound.batches)]
    assert not bound.data.written
    return launches


def _run(nenv, mode, fault=None):
    from neuron_sim.runtime import device as _device

    bound = _resident(nenv, fault)
    initial = _inputs(nenv, mode)
    for name in ('qacc_warmstart', 'qacc_smooth'):
        padded = initial[name][np.arange(128 * bound.batches) % nenv]
        batches = np.split(padded, bound.batches)
        bound.data.tensors[name] = [_device._upload_batch(batch, name, None) for batch in batches]
    steps = bound.program.steps
    poses = [step.inputs['qpos'] for step in steps if step.kernel.segment == 'kinematics']
    velocities = [step.inputs for step in steps if step.kernel.segment == 'com_vel']
    assert poses == ['qpos_A', 'qpos_B', 'qpos_B' if fault == 'qpos' else 'qpos_A']
    assert [ports['qvel'] for ports in velocities] == ['qvel_A', 'qvel_B', 'qvel_B' if fault == 'qvel' else 'qvel_A']
    last_basis = 'cdof_B1' if fault == 'cdof' else 'cdof_A2'
    assert [ports['cdof'] for ports in velocities] == ['cdof_A0', 'cdof_B1', last_basis]
    launches = _execute(bound)

    def read(value):
        return np.concatenate([tensor.numpy() for tensor in bound.tensors(value)])[:nenv]

    for name, array in initial.items():
        assert read(name).tobytes() == array.tobytes(), name
    fields = {name for step in steps for name in step.outputs}
    replay = {version: _replay(initial, version, fields) for version in 'AB'}
    observed, ratios, rejected = {}, {}, {}
    for step in steps:
        segment = 'integrate_rk4' if step.kernel.segment == 'rk4_stage_state' else step.kernel.segment
        suffix = step.path.split('_')[-1]
        expected = replay[suffix[0]]
        actual = {name: read(value).reshape(expected[name].shape) for name, value in step.outputs.items()}
        observed[suffix] = observed.get(suffix, {}) | actual
        if suffix == 'A2' and (fault == 'qpos' or (fault and segment == 'com_vel')):
            field = {'kinematics': 'xpos', 'com_pos': 'cdof', 'com_vel': 'cvel'}[segment]
            with pytest.raises(AssertionError, match=f'^{field}: .* > ') as caught:
                _compare(segment, actual, {field: expected[field]})
            rejected[field] = str(caught.value).splitlines()[0]
            expected = replay['B']
        errors = _compare(segment, actual, {name: expected[name] for name in actual})
        for name, ratio in errors.items():
            ratios[name] = max(ratios.get(name, 0.), ratio)
    assert set(rejected) == ({'xpos', 'cdof', 'cvel'} if fault == 'qpos' else {'cvel'} if fault else set())
    for left, right, name, same in [('A', 'B', 'qpos', mode == 'velocity_only'),
                                    ('A', 'B', 'qvel', mode == 'position_only'),
                                    ('A0', 'B1', 'xpos', mode == 'velocity_only'),
                                    ('A0', 'B1', 'cdof', mode == 'velocity_only'), ('A0', 'B1', 'cvel', False)]:
        equal = (observed[left][name] == observed[right][name]).reshape(nenv, -1).all(axis=1)
        assert np.all(equal == same), name
    if not fault:
        for name, first in observed['A0'].items():
            np.testing.assert_array_equal(observed['A2'][name], first, err_msg=name)
    return dict(nenv=nenv, mode=mode, fault=fault, rejected=rejected, max_chip_ratio=ratios, launches=launches)


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('mode', MODES)
def test_version_fanout(nenv, mode):
    _run(nenv, mode)


@pytest.mark.parametrize('fault', FAULTS)
def test_wrong_version(fault):
    _run(129, FAULTS[fault], fault)


SNAPSHOT_FANOUT_XML = '''<mujoco><option timestep=".125" integrator="RK4"/>
  <worldbody><body><joint/><geom size=".1"/>
    <body pos=".3 0 0"><joint axis="0 1 0"/><geom size=".1" pos=".2 0 0"/>
      <site pos=".4 0 0"/></body>
  </body></worldbody></mujoco>'''
SNAPSHOT_FANOUT_SIZES = (1, 7, 128, 131)


@cache
def _setup():
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage

    source = mujoco.MjModel.from_xml_string(SNAPSHOT_FANOUT_XML)
    model = loader.put_model(source).cast(np.float32)
    advance = _rk4_smooth_stage._state_kernel(model, 1, source.opt.timestep / 2)
    return source, model, advance, (kinematics.build(model), com_pos.build(model), com_vel.build(model))


def _snapshot_fanout_plan(order, fault=None):
    from neuron_sim.runtime.resident_plan import Plan, Stage

    _, _, advance, physics = _setup()
    values, steps = {}, []

    def outputs(prefix, fields):
        ports = {field: prefix + field for field in fields}
        values.update({version: field for field, version in ports.items()})
        return ports

    def trial(name, position, velocity, clock):
        inputs = dict(qpos=position, qvel=velocity, time=clock, position_rate=velocity, previous_qacc='qacc')
        return Stage(name, advance, inputs, outputs(name + '_', STATE),
                     auxiliary=dict(position_rate='qvel', previous_qacc='qacc'))

    steps.append(trial('snapshot', *STATE))
    for branch in order:
        if branch == 'A':
            steps.append(trial('update', 'snapshot_qpos', 'snapshot_qvel', 'snapshot_time'))
        velocity = 'update_qvel' if branch == 'A' else 'snapshot_qvel'
        if fault == branch:
            velocity = 'snapshot_qvel' if branch == 'A' else 'update_qvel'
        sources = dict(qpos='snapshot_qpos', qvel=velocity)
        for kernel in physics:
            inputs = {port: sources[port] for port in kernel.input_names}
            targets = outputs(branch + '_', kernel.output_names)
            steps.append(Stage(branch + '_' + kernel.segment, kernel, inputs, targets))
            sources.update(targets)
    reuse = trial('reuse', 'qpos', 'update_qvel', 'time')
    if fault == 'early':
        steps.insert(next(index for index, stage in enumerate(steps) if stage.name == 'B_kinematics'), reuse)
    else:
        steps.append(reuse)
    return Plan({name: name for name in (*STATE, 'qacc')}, values, tuple(steps), {'qvel': 'update_qvel'},
                {'snapshot_qpos': 'position', 'reuse_qpos': 'position'})


def _rows(tensors):
    return np.concatenate([tensor.numpy() for tensor in tensors])


def _snapshot_fanout_execute(bound, position, fault):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    execute = type(session).execute
    observed = []

    def trace(runtime, model_ref, inputs, outputs):
        index, batch = divmod(len(observed), bound.batches)
        leaf = bound.program.steps[index]
        executable, sources, targets = bound.calls[index]
        assert model_ref is executable.model_ref
        for actual, ports, versions in [(inputs, sources, leaf.inputs), (outputs, targets, leaf.outputs)]:
            assert actual.keys() == ports.keys()
            for key, port in ports.items():
                assert actual[key] is bound.tensors(versions[port])[batch].tensor_ref, (leaf.path, port, batch)
        if leaf.path == 'reuse':
            snapshot = bound.tensors('snapshot_qpos')[batch].numpy()
            np.testing.assert_array_equal(snapshot, position[batch * 128:(batch + 1) * 128])
        if fault == 'tail' and leaf.path == 'B_kinematics':
            key = next(key for key, port in targets.items() if port == 'xpos')
            outputs[key] = bound.tensors('B_xpos')[1 - batch].tensor_ref
        result = execute(runtime, model_ref, inputs, outputs)
        observed.append((leaf.path, batch))
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(session), 'execute', trace)
        launches = bound.run()
    assert observed == [(item['path'], item['batch']) for item in launches]
    return launches


def _snapshot_fanout_replay(position, velocity):
    from neuron_sim.runtime import device as _device

    source, model, _, physics = _setup()
    host = loader.make_data(model, len(position), np.float32)
    host.qpos[:] = position
    host.qvel[:] = velocity
    replay = _device.upload(model, host)
    reference = mujoco.MjData(source)
    fields = {name: [] for kernel in physics for name in kernel.output_names}
    for pose, speed in zip(position, velocity, strict=True):
        reference.qpos[:] = pose
        reference.qvel[:] = speed
        mujoco.mj_forward(source, reference)
        for name in fields:
            fields[name].append(getattr(reference, name).copy())
    result, launches, ratios = {}, [], {}
    for kernel in physics:
        launcher.run_segment(model, replay, kernel.segment, device='trn')
        info = launcher.last_run()
        assert info['execution'] == 'chip' and info['uploads'] == 0
        assert all(item['kernel'] == kernel.segment and item['executed'] == 'chip' for item in info['launches'])
        launches.extend(item['seconds'] for item in info['launches'])
        assert [item['nenv'] for item in info['launches']] == [
            min(128, len(position) - start) for start in range(0, len(position), 128)]
        expected = {}
        for name in kernel.output_names:
            result[name] = _rows(replay.tensors[name])
            expected[name] = np.stack(fields[name]).reshape(getattr(host, name).shape)
            floor, limit = TOL.lookup(kernel.segment, name, 'chip')
            error = chip_measure.compare(result[name][:len(position)], expected[name].astype(np.float32), floor)
            ratios[name] = error['max_rel'] / limit
            assert ratios[name] <= 1, (name, ratios[name])
        testing.assert_fields({name: result[name][:len(position)] for name in expected}, expected,
                              kernel.segment, dtype=np.float32)
    return result, launches, max(ratios.values())


def _snapshot_fanout_run(nenv, order, fault=None):
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    source, model, _, _ = _setup()
    host = loader.make_data(model, nenv, np.float32)
    lane = np.arange(nenv, dtype=np.float32)[:, None] / 512
    host.qpos[:] = lane + np.array([.125, -.625], np.float32)
    host.qvel[:] = lane + np.array([.75, -.5], np.float32)
    host.qacc[:] = lane + np.array([2., 1.5], np.float32)
    host.time[:] = 1 + lane[:, 0]
    data = _device.upload(model, host)
    compile_leaf = _device._compile

    def compiled(kernel):
        return model.cache((__name__, kernel.function), lambda: compile_leaf(kernel))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_device, '_compile', compiled)
        bound = _resident_plan.bind(model, data, _snapshot_fanout_plan(order, fault))
    snapshot = bound.tensors('snapshot_qpos')
    assert snapshot is bound.tensors('reuse_qpos')
    original = data.tensors['qvel']
    velocity = host.qvel.copy()
    step = np.float32(source.opt.timestep / 2)
    records = []
    indices = np.arange(128 * bound.batches)
    indices[nenv:] = 0
    for iteration in (1, 2):
        position = host.qpos + step * velocity
        old = velocity + step * host.qacc
        new = old + step * host.qacc
        previous, target = data.tensors['qvel'], bound.tensors('update_qvel')
        events = _snapshot_fanout_execute(bound, position[indices], fault)
        expected_paths = ['snapshot']
        for branch in order:
            if branch == 'A':
                expected_paths.append('update')
            expected_paths.extend(branch + '_' + name for name in ('kinematics', 'com_pos', 'com_vel'))
        expected_paths.append('reuse')
        assert [(event['path'], event['batch']) for event in events] == [
            (path, batch) for path in expected_paths for batch in range((nenv + 127) // 128)]
        assert data.tensors['qvel'] is target and bound.tensors('update_qvel') is previous
        assert data.written == {'qvel'}

        def check(tensors, expected):
            np.testing.assert_array_equal(_rows(tensors), expected[indices])

        for name in ('qpos', 'qacc', 'time'):
            check(data.tensors[name], getattr(host, name))
        check(previous, velocity)
        check(target, new)
        check(bound.tensors('snapshot_qvel'), old)
        check(bound.tensors('snapshot_time'), host.time + step)
        check(bound.tensors('update_qpos'), position + step * old)
        check(bound.tensors('update_time'), host.time + 2 * step)
        check(snapshot, host.qpos + step * new)
        check(bound.tensors('reuse_qvel'), new + step * host.qacc)
        check(bound.tensors('reuse_time'), host.time + step)
        replays = {}
        for branch, speed in [('A', new), ('B', old)]:
            replay, times, ratio = _snapshot_fanout_replay(position, speed)
            replays[branch] = dict(seconds=times, max_chip_ratio=ratio)
            for name, expected in replay.items():
                actual = _rows(bound.tensors(branch + '_' + name))
                np.testing.assert_array_equal(actual, expected, err_msg=f'{branch}.{name}')
        for name in ('cvel', 'cdof_dot'):
            difference = _rows(bound.tensors('A_' + name)) != _rows(bound.tensors('B_' + name))
            assert difference[:nenv].reshape(nenv, -1).any(axis=1).all()
        records.append(dict(round=iteration, seconds=[event['seconds'] for event in events], replays=replays))
        velocity = new
    assert data.tensors['qvel'] is original
    return dict(nenv=nenv, order=order, rows=[min(128, nenv - start) for start in range(0, nenv, 128)],
                paths=expected_paths, rounds=records)


@pytest.mark.parametrize('order', ['AB', 'BA'])
@pytest.mark.parametrize('nenv', SNAPSHOT_FANOUT_SIZES)
def test_fanout(nenv, order):
    _snapshot_fanout_run(nenv, order)


def test_early_reuse():
    from neuron_sim.runtime import resident_plan as _resident_plan

    with pytest.raises(ValueError, match='snapshot_qpos still live at reuse'):
        _resident_plan.build(_setup()[1], _snapshot_fanout_plan('AB', 'early'))


@pytest.mark.parametrize('branch', ['A', 'B'])
def test_wrong_velocity(branch):
    with pytest.raises(AssertionError, match=rf'{branch}\.cvel'):
        _snapshot_fanout_run(131, 'AB', branch)


def test_cross_batch_write():
    with pytest.raises(AssertionError, match=r'B\.xpos'):
        _snapshot_fanout_run(131, 'BA', 'tail')
