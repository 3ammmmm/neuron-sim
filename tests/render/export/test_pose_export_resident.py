"""Exercise resident plan handle swaps with NKI or compiled trn2 leaves in place of NRT.
"""

from dataclasses import replace
from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.export.render_pose_export import static as exchange
from tests.support.cases.pose_export_step_reference import DT, RESET_STEP, initial_state, reference, scene
from tests.sensors.observation.test_orientation_history_view import _compile


class Session:
    def __init__(self, level, folders):
        self.level, self.folders = level, folders
        self.replays = {}

    def launch(self, kernel, args):
        from tests.support.kernel_contract_checks import simulator_only

        if self.level == 'nki':
            with simulator_only():
                return kernel.simulate_batch(*args)
        if kernel.function not in self.replays:
            names = tuple(signature(kernel.function).parameters)[:len(args)]
            physical = replace(kernel, reads=names, writes=kernel.output_names or kernel.writes)
            result, self.replays[kernel.function] = _compile(physical, args, self.folders.mktemp(kernel.segment))
            return result
        return self.replays[kernel.function](args)

    def execute(self, kernel, inputs, outputs):
        args = tuple(inputs[name].reshape(shape) for name, shape in
                     zip(kernel.input_names or kernel.reads, kernel.shapes, strict=True))
        result = self.launch(kernel, args)
        for name, value in zip(kernel.output_names or kernel.writes, result, strict=True):
            target = outputs[name]
            assert value.dtype == target.dtype
            target[:] = value.reshape(target.shape)


def _handle(value, name, transfers=None):
    return SimpleNamespace(shape=value.shape, dtype=value.dtype, tensor_ref=value.copy())


def _executable(step, specs):
    return (SimpleNamespace(model_ref=step.kernel), {name: name for name in step.inputs},
            {name: name for name in step.outputs})


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def runtime(request, tmp_path_factory):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as _resident_plan

    session = Session(request.param, tmp_path_factory)

    def allocate(name, spec):
        return _handle(np.empty((128, *spec.shape), spec.dtype), name)

    with (patch.object(_device, '_runtime', return_value=(None, session)),
          patch.object(_device, '_upload_batch', _handle), patch.object(_resident_plan, '_allocate', allocate),
          patch.object(_resident_plan, '_compile', _executable)):
        yield session


@pytest.fixture(scope='module', params=[False, True])
def world(request):
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage

    source = mujoco.MjModel.from_xml_string(scene(request.param))
    model = loader.put_model(source)
    order = np.argsort([source.joint(name).id for name in ('travel', 'turn', 'roll')])
    objects = []
    for kind, count in (('body', model.nbody), ('geom', model.ngeom), ('cam', model.ncam)):
        for index in range(count):
            item = getattr(source, kind)(index)
            body = index if kind == 'body' else int(item.bodyid[0])
            objects.append(exchange.SceneObject(len(objects), kind, index, item.name, body, True))
    if request.param:
        objects = objects[1::2] + objects[::2]
    return model, order, tuple(objects), _rk4_smooth_stage._state_kernel(model, 1, DT)


def _data(plan, ids, order):
    from neuron_sim.runtime import device as _device
    data = _device.DeviceData(len(ids), np.float32, {}, {}, {})
    qpos, qvel = initial_state(ids, 0)
    for name, array in (('qpos', qpos[:, order]), ('qvel', qvel[:, order]), ('time', np.zeros(len(ids)))):
        data.fields[name] = array.shape[1:], np.dtype('float32')
        data.tensors[name] = [_handle(array[np.arange(start, start + 128) % len(ids)].astype(np.float32), name)
                              for start in range(0, len(ids), 128)]
    plan.initialize(data)
    return data


def _advance(runtime, kernel, data):
    for position, velocity, clock in zip(*(data.tensors[name] for name in kernel.writes), strict=True):
        arrays = (position.tensor_ref, velocity.tensor_ref, clock.tensor_ref, velocity.tensor_ref,
                  np.zeros_like(velocity.tensor_ref))
        args = tuple(value.reshape(shape) for value, shape in zip(arrays, kernel.shapes, strict=True))
        result = runtime.launch(kernel, args)
        for target, value in zip((position, velocity, clock), result, strict=True):
            target.tensor_ref[:] = value.reshape(target.shape)


def _read(data):
    from neuron_sim.render.export import pose_export_resident as pose

    return {name: np.concatenate([handle.tensor_ref for handle in data.tensors[name]])[:data.nenv]
            for name in pose.BINDING.writes}


def _check(state, objects, expected, updated):
    frame = (expected.time / DT).astype(np.int32)
    for name, values in (('generation', expected.generation), ('frame', frame)):
        digits = np.zeros((len(values), 4), np.int32)
        digits[:, 0] = values
        np.testing.assert_array_equal(state['pose_' + name], digits)
    np.testing.assert_array_equal(state['pose_front'], (frame + 1) % 2)
    np.testing.assert_array_equal(state['pose_updated'], updated)
    np.testing.assert_array_equal(state['pose_render_time'], expected.time)
    tags = np.full_like(state['pose_pending_frame'], (65535, 65535, 65535, -1))
    tags[:, 0] = state['pose_frame']
    for column, _, _ in exchange.source_groups(objects):
        tags[:, column:column + 2] = state['pose_frame'][:, None]
    np.testing.assert_array_equal(state['pose_pending_frame'], tags)
    maximum = 0.
    for index, name in enumerate(('xpos', 'xmat')):
        target = np.stack([expected.poses[obj.kind, obj.name][index] for obj in objects], axis=1)
        actual = state['pose_render_' + name]
        assert actual.shape == target.shape and actual.dtype == np.float32
        ratio = np.abs(actual - target) / ((1 + np.abs(target)) * 16 * np.finfo(np.float32).eps)
        peak = float(ratio.max())
        assert peak <= 1, (name, peak)
        maximum = max(maximum, peak)
    for name in ('time', 'xpos', 'xmat'):
        current = state['pose_buffer_' + name][np.arange(len(frame)), state['pose_front']]
        np.testing.assert_array_equal(current, state['pose_render_' + name])
        np.testing.assert_array_equal(current, state['pose_pending_' + name])
    return maximum


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_endpoints(runtime, world, nenv, record_property):
    from neuron_sim.render.export import pose_export_resident as pose

    model, order, objects, integrator = world
    keys = [(obj.kind, obj.model_id) for obj in objects] if objects[0].index else None
    plan = pose.build(model, keys=keys)
    assert plan.objects == objects
    assert [step.path for step in plan.program.steps] == ['kinematics', 'com_pos', 'camlight', 'publish']
    ids = np.arange(nenv)[::-1]
    data = _data(plan, ids, order)
    normal = plan.bind(data)
    reset = pose.build(model, keys=keys, reset_only=True).bind(data)
    selected = np.arange(0, nenv, 4)
    mask = np.isin(np.arange(nenv), selected)
    maximum = 0.
    for step in range(6):
        if step:
            _advance(runtime, integrator, data)
        normal.run()
        before = _read(data)
        expected = reference(step, ids, ids[selected] if step > RESET_STEP else [])
        maximum = max(maximum, _check(before, objects, expected, True))
        if step == RESET_STEP:
            qpos, qvel = initial_state(ids[selected], 1)
            for row, pos, vel in zip(selected, qpos, qvel, strict=True):
                batch, lane = divmod(row, 128)
                for name, value in (('pose_reset', 1), ('qpos', pos[order]), ('qvel', vel[order]), ('time', 0)):
                    data.tensors[name][batch].tensor_ref[lane] = value
            reset.run()
            after = _read(data)
            maximum = max(maximum, _check(after, objects, reference(step, ids, ids[selected]), mask))
            for name in exchange.STATE:
                key = 'pose_' + name
                np.testing.assert_array_equal(after[key][~mask], before[key][~mask])
            for tensor in data.tensors['pose_reset']:
                tensor.tensor_ref.fill(0)
    normal.run()
    duplicate = _read(data)
    _check(duplicate, objects, expected, False)
    for name in before.keys() - {'pose_updated'}:
        np.testing.assert_array_equal(duplicate[name], before[name])
    record_property('max_bound_ratio', maximum)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['clock', 'objects', 'double'])
def test_detect_fault(runtime, world, fault):
    from neuron_sim.render.export import pose_export_resident as pose

    model, order, objects, integrator = world
    plan = pose.build(model, keys=[(obj.kind, obj.model_id) for obj in objects])
    ids = np.arange(7)
    data = _data(plan, ids, order)
    bound = plan.bind(data)
    bound.run()
    _advance(runtime, integrator, data)
    if fault == 'clock':
        data.tensors['time'][0].tensor_ref.fill(0)
    if fault == 'objects':
        swapped = list(objects)
        swapped[:2] = swapped[1::-1]
        bound = pose.build(model, keys=[(obj.kind, obj.model_id) for obj in swapped]).bind(data)
    bound.run()
    if fault == 'double':
        data.tensors['pose_pending_time'][0].tensor_ref.fill(0)
        bound.run()
    with pytest.raises(AssertionError):
        _check(_read(data), objects, reference(1, ids, []), True)


@pytest.mark.simulator
def test_selected_ports_and_carry(runtime, world):
    from neuron_sim.render.export import pose_export_resident as pose

    model, order, objects, integrator = world
    selected = tuple(obj for obj in objects if obj.name in ('arm', 'cart'))
    plan = pose.build(model, keys=[(obj.kind, obj.model_id) for obj in selected])
    assert [step.path for step in plan.program.steps] == ['kinematics', 'publish']
    ids = np.arange(7)
    data = _data(plan, ids, order)
    bound = plan.bind(data)
    bound.run()
    _check(_read(data), selected, reference(0, ids, []), True)
    data.tensors['pose_frame'][0].tensor_ref[:] = (65535, 65535, 7, 0)
    data.tensors['pose_pending_frame'][0].tensor_ref[:, :3] = (65535, 65535, 7, 0)
    _advance(runtime, integrator, data)
    bound.run()
    state = _read(data)
    np.testing.assert_array_equal(state['pose_frame'], np.tile([0, 0, 8, 0], (len(ids), 1)))
    np.testing.assert_array_equal(state['pose_updated'], 1)
    np.testing.assert_array_equal(state['pose_render_time'], DT)


@pytest.mark.simulator
def test_reset_holds_newer_unselected_endpoints(runtime, world):
    from neuron_sim.render.export import pose_export_resident as pose

    model, order, objects, integrator = world
    keys = [(obj.kind, obj.model_id) for obj in objects]
    plan = pose.build(model, keys=keys)
    ids = np.arange(7)
    data = _data(plan, ids, order)
    plan.bind(data).run()
    before = _read(data)
    _advance(runtime, integrator, data)
    data.tensors['pose_reset'][0].tensor_ref[0] = 1
    data.tensors['time'][0].tensor_ref[0] = 0
    pose.build(model, keys=keys, reset_only=True).bind(data).run()
    after = _read(data)
    np.testing.assert_array_equal(after['pose_updated'], ids == 0)
    for name in before.keys() - {'pose_updated'}:
        np.testing.assert_array_equal(after[name][1:], before[name][1:])
