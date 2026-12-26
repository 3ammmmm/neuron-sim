"""Pair each resident entrance image with its already published endpoint."""

import json
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.render.lighting import step_lighting
from neuron_sim.render.export import step_pose_export as export
from neuron_sim.sim import Sim
from neuron_sim.render.export.render_pose_export.reference import RenderPoseFrame
from tests.support.cases.pose_camera import _pose, _sources, check_publication, initial_state, scene
from tests.support.extension_case_runner import compare, measure, warm_up
from tests.support.cases.pose_export_step_reference import DT, KINDS, RESET_STEP
from tests.support.cases.pose_export_step_reference import scene as pose_export_resident_integration_scene
from tests.render.export.test_step_pose_export_behaviour import _check, _selection, _values
from tests.support.cases.pose_export_compare_frames import make_case
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

POSE = ('xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')
IMAGE = ('raster_geomid', 'raster_depth')
REQUIRED = ('raster_surfaces', 'render_light_step', 'pose_refresh_kinematics', 'pose_refresh_com_pos',
            'pose_refresh_camlight', 'step_pose_publish')


def _ids(model, sources):
    width, height = model.cam_resolution[0]
    hits = np.full((len(sources), model.ncam, height, width), -1, np.int32)
    row, col = np.indices((height, width))
    for cam, fovy in enumerate(model.cam_fovy):
        focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        rays = np.stack((col + .5 - width / 2, height / 2 - row - .5, np.full(row.shape, -focal)), axis=-1)
        for env, source in enumerate(sources):
            world = rays.reshape(-1, 3) @ source.cam_xmat[cam].reshape(3, 3).T
            pixels = hits[env, cam].reshape(-1)
            for index, ray in enumerate(world):
                mujoco.mj_ray(model, source, source.cam_xpos[cam], ray, None, True, -1, pixels[index:index + 1])
    return hits


def _reference(model, keys, entry):
    sources = _sources(model, entry)
    for source in sources:
        mujoco.mj_forward(model, source)
    expected = {'raster_geomid': _ids(model, sources)}
    for name in POSE:
        values = np.stack([getattr(source, name) for source in sources]).astype(np.float32)
        expected[name] = values.reshape(*values.shape[:2], 3, 3) if name.endswith('mat') else values
    for source in sources:
        mujoco.mj_step(model, source)
        mujoco.mj_fwdPosition(model, source)
    for name in ('qpos', 'qvel', 'time'):
        expected[name] = np.array([getattr(source, name) for source in sources], np.float32)
    for field in ('xpos', 'xmat'):
        slots = [np.stack([getattr(source, ('' if kind == 'body' else kind + '_') + field)[index]
                           for source in sources]) for kind, index in keys]
        tail = (3,) if field == 'xpos' else (3, 3)
        expected['pose_render_' + field] = np.stack(slots, axis=1).reshape(len(sources), -1, *tail).astype(np.float32)
    tags = np.zeros((len(sources), 4), np.int32)
    tags[:, 0] = expected['time'] / model.opt.timestep
    expected.update(pose_render_time=expected['time'], pose_frame=tags, pose_generation=np.zeros_like(tags),
                    pose_updated=np.ones(len(sources), np.int32))
    rules = {name: dict(kind='exact' if value.dtype.kind == 'i' or name.endswith('time') else 'float')
             for name, value in expected.items()}
    return expected, rules


def _case(nenv, seed, reverse):
    from neuron_sim.render.lighting import render_light_resident

    model = scene(reverse)
    model.cam_resolution[:] = (16, 16)
    model.geom_size[:] = .28
    model.geom_rbound[:] = np.linalg.norm(model.geom_size, axis=1)
    model.geom_aabb[:, 3:] = model.geom_size
    if reverse:
        for values in (model.cam_pos, model.cam_quat, model.cam_fovy):
            values[:] = values[::-1].copy()
    inputs = initial_state(model, nenv, seed)
    keys = [(kind, index) for kind, count in [('body', model.nbody), ('geom', model.ngeom), ('cam', model.ncam)]
            for index in range(count)]
    if reverse:
        keys = keys[1::2][::-1] + keys[::2]
    publisher = Sim(model, nenv, device='trn')
    publisher.write(**inputs)
    export.enable(publisher, keys)
    initial = step_extension.read_state(publisher)
    bindings = step_lighting.LIGHTING.bindings
    group = (tuple(item.segment for item in bindings), render_light_resident.build)
    chain = step_extension.ResidentChain(bindings, groups=(group,))
    extensions = (*step_extension.declarations(publisher._model), chain)
    outputs = (*POSE, 'raster_geomid', *inputs, 'pose_render_xpos', 'pose_render_xmat', 'pose_render_time',
               'pose_frame', 'pose_generation', 'pose_updated')
    return dict(name=f'moving_rig_{nenv}', capability='pose_camera', source=model, nenv=nenv, inputs=inputs,
                extensions=extensions, initial=initial, frames=[{} for _ in range(4)], segments=REQUIRED,
                models={}, outputs=outputs, reference=lambda entry: _reference(model, keys, entry))


def cases(capability, seed):
    if capability != 'pose_camera':
        raise ValueError('expected pose_camera')
    case = _case(3, seed, True)
    model = case['source']
    objects = case['extensions'][-2].objects
    reference = case['reference']
    previous = None

    def paired(entry):
        """The next entrance exposes the last committed image, before any new step."""
        nonlocal previous
        tick = int(entry['time'][0] / model.opt.timestep)
        if tick:
            inputs, frame = previous
            image = SimpleNamespace(time=inputs['time'], **{name: entry[name] for name in IMAGE})
            check_publication(model, inputs, tick - 1, frame, image)
        digits = np.left_shift(np.int64(1), np.arange(4) * 16)
        frame = RenderPoseFrame(objects, entry['pose_generation'] @ digits, entry['pose_frame'] @ digits,
                                entry['pose_updated'].astype(bool), entry['pose_render_time'],
                                entry['pose_render_xpos'], entry['pose_render_xmat'])
        np.testing.assert_array_equal(frame.generation, 0)
        previous = {name: entry[name] for name in case['inputs']}, frame
        return reference(entry)

    case['frames'].append({})
    case.update(read_inputs=IMAGE, reference=paired)
    yield case


def _resident_step(sim, nenv):
    """The splice launches cover only the final partial batch, not the full batches."""
    from neuron_sim.runtime import device as _device

    if nenv <= 128:
        return measure(sim, nenv, REQUIRED)['plan']
    _, session = _device._runtime()

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected allocation or host transfer')

    with ExitStack() as stack:
        for name in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer',
                     'allocate_tensor'):
            stack.enter_context(patch.object(type(session), name, forbidden))
        sim.step()
    plan = launcher.last_run()
    report = sim.accounting()
    assert plan['execution'] == 'chip' and report['host_copies'] == report['host_segments'] == 0
    launches = [event for step in plan['steps'] for event in step['launches']]
    assert len(launches) == report['total_segments']
    assert all(event['executed'] == 'chip' and not event.get('simulate_compiled') for event in launches)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    for kernel in REQUIRED:
        assert [event['nenv'] for event in launches if event['kernel'] == kernel] == batches
    splices = [event for event in launches if event['kernel'] == 'resident_splice']
    assert [event['nenv'] for event in splices] == [nenv % 128] * len(step_lighting.LIGHTING.outputs)
    return plan


def _sequence(nenv, reverse):
    case = _case(nenv, 0, reverse)
    model = case['source']
    sim, _ = warm_up(case)
    if nenv > 128:
        sim.step(2)
    sim.reset()
    sim.write(**case['inputs'])
    ids = np.arange(nenv)[::-1]
    history = []
    for generation in range(2):
        if generation:
            fresh = initial_state(model, nenv, 1296)
            advances = case['extensions'][:-1]
            with patch.object(step_extension, 'declarations', return_value=advances):
                export.reset(sim, qpos=fresh['qpos'], qvel=fresh['qvel'])
        for tick in range(4 if not generation else 2):
            entry = sim.read(*case['inputs'], env_ids=ids)
            frame = export.read(sim, ids)
            np.testing.assert_array_equal(frame.generation, generation)
            plan = _resident_step(sim, nenv)
            assert plan['steps'][-1]['segment'] == 'step_pose_publish'
            fields = sim.read(*POSE, *IMAGE, env_ids=ids)
            pose = _pose(model, frame)
            for name in POSE:
                np.testing.assert_array_equal(fields[name], getattr(pose, name))
            image = SimpleNamespace(time=entry['time'], **fields)
            check_publication(model, entry, tick, frame, image)
            expected, rules = case['reference'](entry)
            expected['pose_generation'][:, 0] = generation
            compare(sim.read(*case['outputs'], env_ids=ids), expected, rules, nenv)
            history.append((model, entry, tick, frame, image))
    return history


@pytest.fixture(scope='module')
def motion():
    return _sequence(3, True)


@pytest.mark.parametrize('nenv', [1, 129])
def test_batch(nenv):
    _sequence(nenv, False)


def test_retained_frames(motion):
    for sample in motion:
        check_publication(*sample)


@pytest.mark.parametrize('fault', ['stale_pose', 'inverse', 'camera', 'environment', 'stale_image'])
def test_reject_mismatch(motion, fault):
    model, entry, tick, frame, image = motion[1]
    previous, old_image = motion[0][-2:]
    if fault == 'stale_pose':
        frame = frame._replace(xpos=previous.xpos, xmat=previous.xmat)
    elif fault == 'inverse':
        frame = frame._replace(xmat=frame.xmat.swapaxes(-1, -2))
    else:
        values = {name: getattr(old_image, name) if fault == 'stale_image' else
                  np.flip(getattr(image, name), axis=int(fault == 'camera')) for name in IMAGE}
        image = SimpleNamespace(time=image.time, **values)
    with pytest.raises(AssertionError):
        check_publication(model, entry, tick, frame, image)


def _launches(report, name, nenv):
    leaves = [entry for entry in report['launches'] if entry['segment'] == name]
    assert [entry['nenv'] for entry in leaves] == [min(128, nenv - start) for start in range(0, nenv, 128)]
    assert all(entry['executed'] == 'chip' and entry['kernel'] == name for entry in leaves)
    assert report['host_segments'] == 0
    assert 0 < report['segments'][name]['sbuf_peak'] <= 212984


def _snapshot(sim, ids):
    frame = export.read(sim, ids)
    raw = sim.read('qpos', 'time', 'pose_render_time', 'pose_render_xpos', 'pose_render_xmat', env_ids=ids)
    np.testing.assert_array_equal(frame.time, raw['time'])
    for name in ('time', 'xpos', 'xmat'):
        np.testing.assert_array_equal(getattr(frame, name), raw['pose_render_' + name])
    assert frame.generation.dtype == frame.frame.dtype == np.int64
    assert frame.updated.dtype == np.bool_
    return frame, raw['qpos']


def test_body_only_initial_device_clock():
    model = mujoco.MjModel.from_xml_string(pose_export_resident_integration_scene(False))
    sim = Sim(model, nenv=7, device='trn')
    ids = np.arange(7)
    times = (ids + 1).astype(np.float32) * DT
    sim.write(ids, time=times, **_values(model, ids, 0))
    keys = [('body', model.body(name).id) for name in ('arm', 'cart')]
    export.enable(sim, keys)
    report = sim.accounting()
    assert report['copies']['out'] == 0
    assert [entry['segment'] for entry in report['launches']] == ['pose_refresh_kinematics', 'step_pose_publish']
    _launches(report, 'step_pose_publish', len(ids))
    rows = np.array([6, 0, 4, 6])
    frame, _ = _snapshot(sim, rows)
    assert [(obj.kind, obj.model_id) for obj in frame.objects] == keys
    np.testing.assert_array_equal(frame.time, times[rows])
    np.testing.assert_array_equal(frame.frame, 0)
    np.testing.assert_array_equal(frame.generation, 0)
    np.testing.assert_array_equal(frame.updated, True)
    np.testing.assert_array_equal(frame.xpos[:, 1, 0], -.5 + _values(model, rows, 0)['qpos'][:, 0])


@pytest.fixture(scope='module', params=[(1, False), (7, True), (129, True)])
def trajectory(request):
    nenv, reorder = request.param
    model = mujoco.MjModel.from_xml_string(pose_export_resident_integration_scene(False))
    objects = _selection(model, reorder)
    keys = [(obj[1], obj[2]) for obj in objects] if reorder else None
    sim = Sim(model, nenv=nenv, device='trn')
    ids = np.arange(nenv)[::-1]
    resets = ids[::3]
    sim.reset(ids, **_values(model, ids, 0))
    export.enable(sim, keys)
    report = sim.accounting()
    _launches(report, 'step_pose_publish', nenv)
    assert report['copies']['out'] == 0
    history = [_snapshot(sim, ids)]
    for step in range(1, 6):
        sim.step()
        report = sim.accounting()
        _launches(report, 'step_pose_publish', nenv)
        assert report['copies']['out'] == 0
        if step > 1:
            assert report['host_copies'] == 0
        schedule = launcher.last_run()
        assert schedule['execution'] == 'chip'
        assert [entry['segment'] for entry in schedule['steps']][-4:] == [
            'pose_refresh_kinematics', 'pose_refresh_com_pos', 'pose_refresh_camlight', 'step_pose_publish']
        history.append(_snapshot(sim, ids))
        if step == RESET_STEP:
            before = sim.accounting()['copies']['out']
            export.reset(sim, resets, **_values(model, resets, 1))
            report = sim.accounting()
            _launches(report, 'step_pose_reset', nenv)
            assert report['copies']['out'] == before
            history.append(_snapshot(sim, ids))
    return sim, model, objects, ids, resets, history


def test_frames(trajectory, record_property):
    _, _, objects, ids, resets, history = trajectory
    maximum = 0.
    for index, (frame, _) in enumerate(history):
        step = index - int(index > RESET_STEP)
        updated = np.isin(ids, resets) if index == RESET_STEP + 1 else True
        maximum = max(maximum, _check(frame, objects, step, ids, resets if index > RESET_STEP else (), updated))
    record_property('trajectory_ratio', maximum)


def test_same_endpoint(trajectory, record_property):
    _, model, objects, ids, _, history = trajectory
    data = mujoco.MjData(model)
    maximum = 0.
    for frame, qpos in history:
        for row, position in enumerate(qpos):
            data.qpos[:] = position
            mujoco.mj_fwdPosition(model, data)
            for slot, (_, kind, index, *_) in enumerate(objects):
                prefix = '' if kind == 'body' else kind + '_'
                for name in ('xpos', 'xmat'):
                    expected = getattr(data, prefix + name)[index]
                    actual = getattr(frame, name)[row, slot].reshape(expected.shape)
                    ratio = np.abs(actual - expected) / ((np.abs(expected) + 1) * 16 * np.finfo(np.float32).eps)
                    assert ratio.max() <= 1, (ids[row], kind, index, name, ratio)
                    maximum = max(maximum, float(ratio.max()))
    record_property('same_endpoint_ratio', maximum)


def test_no_duplicate_and_reset_again(trajectory):
    sim, model, _, ids, resets, history = trajectory
    last = history[-1][0]
    sim.write(ids, time=last.time - np.float32(DT))
    sim.step()
    repeated = export.read(sim, ids)
    np.testing.assert_array_equal(repeated.updated, False)
    for name in ('generation', 'frame', 'time', 'xpos', 'xmat'):
        np.testing.assert_array_equal(getattr(repeated, name), getattr(last, name))
    repeated.xpos.fill(np.nan)
    np.testing.assert_array_equal(export.read(sim, ids).xpos, last.xpos)
    export.reset(sim, resets, **_values(model, resets, 2))
    current = export.read(sim, ids)
    selected = np.isin(ids, resets)
    np.testing.assert_array_equal(current.generation, last.generation + selected)
    np.testing.assert_array_equal(current.frame, np.where(selected, 0, last.frame))
    np.testing.assert_array_equal(current.updated, selected)
    for name in ('time', 'xpos', 'xmat'):
        np.testing.assert_array_equal(getattr(current, name)[~selected], getattr(last, name)[~selected])


TARGETS = ('pose_refresh_kinematics', 'pose_refresh_com_pos', 'pose_refresh_camlight', 'step_pose_publish')
CONFIGS = [(1, False, False), (7, True, True), (129, False, True)]


def _replay(model, event, entry):
    data = mujoco.MjData(model)
    expected = event.expected
    xpos, xmat = np.empty_like(expected.xpos), np.empty_like(expected.xmat)
    for slot, row in enumerate(event.env_ids):
        mujoco.mj_resetData(model, data)
        data.time = entry['time'][row]
        data.qpos[:] = entry['qpos'][row]
        data.qvel[:] = entry['qvel'][row]
        mujoco.mj_step(model, data)
        assert data.time == expected.time[slot]
        mujoco.mj_forward(model, data)
        for column, obj in enumerate(expected.objects):
            prefix = KINDS[obj.kind]
            xpos[slot, column] = getattr(data, prefix + 'xpos')[obj.model_id]
            xmat[slot, column] = getattr(data, prefix + 'xmat')[obj.model_id].reshape(3, 3)
    return replace(expected, xpos=xpos, xmat=xmat)


def _pose_export_step_check(frame, expected):
    assert frame.objects == expected.objects
    for name in ('frame', 'generation', 'updated', 'time'):
        target = getattr(expected, name)
        if name == 'time':
            target = target.astype(np.float32)
        np.testing.assert_array_equal(getattr(frame, name), target, strict=True, err_msg=name)
    ratios = {}
    for name in ('xpos', 'xmat'):
        actual, target = getattr(frame, name), getattr(expected, name)
        assert actual.dtype == np.float32 and actual.shape == target.shape
        ratios[name] = extension_case_runner.ratio(actual - target, extension_case_runner.EPS * (1 + abs(target)), name)
    return ratios


def _boundary(report):
    return {**report['copies'], **{key: report['totals'][key] for key in ('bytes_in', 'bytes_out')}}


def _delta(before, after):
    return {key: value - _boundary(before)[key] for key, value in _boundary(after).items()}


def _event(sim, case, index):
    event = case.events[index]
    count = len(event.env_ids)
    stepping = event.action == 'step'
    expected = event.expected
    entry_reads = {}
    if stepping:
        previous = sim.accounting()
        entry = sim.read('qpos', 'qvel', 'time')
        entry_reads = _delta(previous, sim.accounting())
        expected = _replay(case.model, event, entry)
    before = sim.accounting()
    start = perf_counter()
    if event.action == 'enable':
        sim.reset(qpos=event.qpos, qvel=event.qvel)
        export.enable(sim, case.keys)
    elif event.action == 'reset':
        export.reset(sim, event.reset_ids, qpos=event.qpos, qvel=event.qvel)
    elif index == 1:
        sim.step()
    else:
        sample = extension_case_runner.measure(sim, count, TARGETS)
    wall = perf_counter() - start
    after = sim.accounting()
    offset = 0 if stepping else before['total_segments']
    launches = after['launches'][offset:]
    transfers = _boundary(after) if stepping else _delta(before, after)
    assert after['host_segments'] == transfers['out'] == transfers['bytes_out'] == 0
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in launches)
    targets = (*TARGETS[:-1], 'step_pose_reset') if event.action == 'reset' else TARGETS
    batches = [min(128, count - row) for row in range(0, count, 128)]
    tail = [(name, size) for name in targets for size in batches]
    assert [(item['segment'], item['nenv']) for item in launches[-len(tail):]] == tail
    if stepping:
        assert transfers['in'] == transfers['bytes_in'] == 0
        plan = launcher.last_run()
        assert plan['execution'] == 'chip' and plan['nstep'] == 1
        assert [item['segment'] for item in plan['steps']][-len(TARGETS):] == list(TARGETS)
    else:
        assert transfers['in'] > 0 and transfers['bytes_in'] > 0
    resources = {}
    for name in {item['segment'] for item in launches}:
        segment = after['segments'][name]
        prior = {} if stepping else before['segments'].get(name, {}).get('instructions', {})
        counts = {key: value - prior.get(key, 0) for key, value in segment['instructions'].items()}
        assert sum(counts.values()) > 0 and 0 < segment['sbuf_peak'] <= 212984
        resources[name] = dict(instructions=counts, sbuf_peak=segment['sbuf_peak'])
    start = perf_counter()
    frame = export.read(sim, event.env_ids)
    clock = sim.read('time', env_ids=event.env_ids)['time']
    read_seconds = perf_counter() - start
    reads = _delta(after, sim.accounting())
    assert reads['out'] > 0 and reads['bytes_out'] > 0 and reads['in'] == 0
    np.testing.assert_array_equal(frame.time, clock, strict=True)
    record = dict(action=event.action, wall_seconds=wall, transfers=transfers, read=reads, read_seconds=read_seconds,
                  launches=launches, resources=resources, max_ratio=_pose_export_step_check(frame, expected),
                  entry_read=entry_reads, env_ids=event.env_ids.tolist(), reset_ids=event.reset_ids.tolist(),
                  time=clock.tolist(), frame=frame.frame.tolist(), generation=frame.generation.tolist(),
                  updated=frame.updated.tolist(),
                  sha256={key: extension_case_runner.digest(value) for key, value in frame._asdict().items()
                          if key != 'objects'})
    record['independent_ratio'] = {}
    for name in ('xpos', 'xmat'):
        target = getattr(event.expected, name)
        ratio = abs(getattr(frame, name) - target) / (extension_case_runner.EPS * (1 + abs(target)))
        record['independent_ratio'][name] = float(ratio.max())
    if stepping and index != 1:
        record.update({key: sample[key] for key in ('wall_seconds', 'execute_seconds', 'env_per_second')})
    return frame, record


@pytest.fixture(scope='class', params=CONFIGS)
def pose_export_step_trajectory(request):
    count, reverse, reorder = request.param
    case = make_case(count, reverse=reverse, reorder=reorder)
    sim = Sim(case.model, nenv=count, device='trn')
    frames, records = zip(*(_event(sim, case, index) for index in range(len(case.events))), strict=True)
    return case, frames, records


def _report(trajectory, level):
    case, frames, records = trajectory
    assert [item['action'] for item in records] == ['enable', 'step', 'step', 'step', 'reset', 'step', 'step']
    times = [item['wall_seconds'] for item in records if 'execute_seconds' in item]
    assert len(times) == 4 and min(times) > 0
    json.dumps(dict(level=level, device='trn', nenv=len(case.events[0].env_ids),
                    objects=frames[0].objects, events=records,
                    median_warm_seconds=float(np.median(times))), allow_nan=False)


def _reject_corruption(trajectory):
    case, frames, _ = trajectory
    first, second = frames[:2]
    expected = case.events[1].expected
    with pytest.raises(ValueError, match='xpos'):
        _pose_export_step_check(second._replace(xpos=first.xpos[case.events[1].env_ids]), expected)
    with pytest.raises(ValueError, match='xmat'):
        _pose_export_step_check(second._replace(xmat=second.xmat[:, ::-1]), expected)
    reset = frames[RESET_STEP + 1]
    with pytest.raises(AssertionError, match='generation'):
        _pose_export_step_check(reset._replace(generation=np.zeros_like(reset.generation)),
                                case.events[RESET_STEP + 1].expected)


class Test_compare_l3:
    def test_publication(self, pose_export_step_trajectory):
        _report(pose_export_step_trajectory, 3)

    def test_corruption(self, pose_export_step_trajectory):
        _reject_corruption(pose_export_step_trajectory)


class Test_compare_l4:
    def test_timing(self, pose_export_step_trajectory):
        _report(pose_export_step_trajectory, 4)

    def test_corruption(self, pose_export_step_trajectory):
        _reject_corruption(pose_export_step_trajectory)


def _pose_export_step_reference(case, events, entry):
    index = round(float(entry['time'].max()) / DT)
    event = events[index]
    expected = _replay(case.model, event, entry)
    rows = np.argsort(event.env_ids)
    clock = expected.time[rows].astype(np.float32)
    outputs = dict(time=clock, pose_render_time=clock, pose_updated=expected.updated[rows].astype(np.int32),
                   pose_render_xpos=expected.xpos[rows].astype(np.float32),
                   pose_render_xmat=expected.xmat[rows].astype(np.float32))
    for name in ('frame', 'generation'):
        tags = getattr(expected, name)[rows, None]
        outputs['pose_' + name] = ((tags >> np.arange(0, 64, 16)) & 65535).astype(np.int32)
    return outputs, {name: dict(kind='float' if name.endswith(('xpos', 'xmat')) else 'exact') for name in outputs}


def pose_export_step_cases(capability, seed):
    """Snapshot real public boundaries; frames permit drives, not partial resets."""
    if capability != 'pose_export_step':
        raise ValueError(capability)
    case = make_case(7, reverse=True, reorder=True)
    sim = Sim(case.model, nenv=7, device='trn')
    for index, event in enumerate(case.events):
        if event.action == 'step':
            if index > RESET_STEP:
                break
            sim.step()
            continue
        if event.action == 'enable':
            sim.reset(qpos=event.qpos, qvel=event.qvel)
            export.enable(sim, case.keys)
        else:
            export.reset(sim, event.reset_ids, qpos=event.qpos, qvel=event.qvel)
        _pose_export_step_check(export.read(sim, event.env_ids), event.expected)
        events = case.events[1:RESET_STEP + 1] if index == 0 else case.events[index + 1:]
        inputs = sim.read('qpos', 'qvel', 'time')
        start = round(float(event.expected.time.max()) / DT)
        reference = partial(_pose_export_step_reference, case, dict(enumerate(events, start)))
        yield dict(capability=capability, name='after_' + event.action, nenv=7, source=case.model,
                   extensions=step_extension.declarations(sim._model), initial=step_extension.read_state(sim),
                   inputs=inputs, frames=[{} for _ in events], segments=TARGETS, models={},
                   outputs=tuple(reference(inputs)[0]), reference=reference)
