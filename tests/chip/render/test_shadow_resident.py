"""Public trn steps, including private physical leaves and device-only publication."""

from dataclasses import replace
from itertools import islice
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, layout, step_extension
from neuron_sim.render.lighting import step_shadow
from neuron_sim.ops import registry
from neuron_sim.sim import Sim
from neuron_sim.types import Binding
from tests.render.lighting.test_extension_resident_plan import FRAME, NAMES, PASSES, history, solver
from tests.runtime.test_step_extension_behaviour import ADVANCE, SOLVE, XML, _build
from tests.runtime.test_step_extension_behaviour import implementations as implementations
from tests.support.cases.shadow_step_reference import check_shadow_boundaries
from tests.render.lighting.test_step_shadow_behaviour import LEAVES, _check, _scene, _trajectory

pytestmark = pytest.mark.chip


def _cameras(model, G, rows):
    from neuron_sim.render.lighting import shadow_resident
    from neuron_sim.runtime.resident_plan import Leaf

    kernel = _build(ADVANCE, model, G)
    constants, leaves, spans = {}, [], []
    for camera, offset in enumerate((7, -13)):
        name, value = f'offset_{camera}', f'camera_{camera}'
        constants[name] = np.full((128, 1), offset, np.float32)
        leaves.append(Leaf(value, model, kernel, {'qvel': name, 'memory': 'memory'}, {'memory': value}))
        spans.append(shadow_resident.Span(camera, 0, rows, value))
    return SimpleNamespace(rows=rows, inputs=('memory',), constants=constants, steps=tuple(leaves),
                           commits={'views': tuple(reversed(spans))})


VIEWS = step_extension.ResidentExtension(Binding('views_step', ('memory',), ('views',)), 'advance',
                                         (layout.FieldSpec('views', (2, 1, 1), 'real', 'advance', 'views'),),
                                         resident=_cameras)


def _standalone(model, kernel, arrays):
    from neuron_sim.runtime import device as _device

    tensors = {name: [_device._upload_batch(value, name, None)] for name, value in arrays.items()}
    for name in kernel.writes:
        tensors.setdefault(name, [None])
    fields = dict.fromkeys(tensors, ((1,), np.dtype('float32')))
    data = _device.DeviceData(128, np.dtype('float32'), fields, tensors, {})
    _device._launch(model, data, kernel, [])
    return tuple(data.tensors[name][0].numpy().reshape(128, 1) for name in kernel.writes)


def _blocked(*args, **kwargs):
    pytest.fail('host transfer during resident step')


@pytest.mark.parametrize('nenv', [128, 129])
def test_two_steps(monkeypatch, nenv):
    from neuron_sim.runtime import device as _device

    registry._PROVIDED[('kernel', 'slider_advance')].build_resident = history
    registry._PROVIDED[('kernel', 'slider_solve')].build_resident = solver
    sim = Sim(XML, nenv, 'trn')
    seed = np.arange(nenv, dtype=np.float32)[:, None] - 4
    step_extension.enable(sim, SOLVE, ADVANCE, VIEWS, memory=seed)
    sim.forward()
    np.testing.assert_array_equal(sim.read('qacc')['qacc'], seed)
    np.testing.assert_array_equal(step_extension.read_state(sim)['memory'], seed)
    sim.step()
    sim.reset()
    old = seed.copy()
    advance, solve = _build(ADVANCE, sim._model), _build(SOLVE, sim._model)
    runtime, session = _device._runtime()

    class NoTransfers:
        def __getattr__(self, name):
            if name.startswith(('tensor_read', 'tensor_write')):
                return _blocked
            return getattr(session, name)

    for _ in range(2):
        with monkeypatch.context() as prevent:
            for name in ('numpy', 'from_numpy', 'write_from_numpy'):
                prevent.setattr(runtime.NrtpyTensor, name, _blocked)
            prevent.setattr(_device, '_upload_batch', _blocked)
            prevent.setattr(_device, '_runtime', lambda: (runtime, NoTransfers()))
            sim.step()
        assert sim.accounting()['host_copies'] == 0
        records = {item['segment']: item for item in launcher.last_run()['steps']}
        for name, paths in [('slider_solve', ('sum', 'solve')), ('slider_advance', ('nested/first', 'nested/second',
                                                                                   'last')),
                            ('views_step', ('camera_0', 'camera_1'))]:
            record = records[name]
            assert record['uploads'] == record['bytes_in'] == 0
            for path in paths:
                calls = [item for item in record['launches'] if item['path'] == path]
                assert [item['nenv'] for item in calls] == ([128, 1] if nenv == 129 else [128])
                assert all(item['executed'] == 'chip' for item in calls)
        state = sim.read('qacc', 'qvel', 'qfrc_constraint', 'memory', 'views')
        for start in range(0, nenv, 128):
            indices = np.arange(start, start + 128)
            indices[indices >= nenv] = 0
            live = min(nenv - start, 128)
            history_in = old[indices]
            zero = np.zeros_like(history_in)
            mid, = _standalone(sim._model, advance, dict(qvel=zero, memory=history_in))
            accel, force = _standalone(sim._model, solve, dict(qacc_smooth=zero, memory=mid))
            for _ in range(3):
                history_in, = _standalone(sim._model, advance, dict(qvel=state['qvel'][indices], memory=history_in))
            for name, expected in [('qacc', accel), ('qfrc_constraint', force), ('memory', history_in)]:
                actual = state[name][start:start + live]
                np.testing.assert_array_equal(actual.view(np.uint32), expected[:live].view(np.uint32))
        old = state['memory']
        np.testing.assert_array_equal(state['views'][:, :, 0, 0], old + np.array([7, -13], np.float32))
        if nenv == 129:
            np.testing.assert_array_equal(sim._data.tensors['memory'][-1].numpy()[1:], seed[0, 0])
            np.testing.assert_array_equal(sim._data.tensors['views'][-1].numpy()[1:], 0)
    before = [tensor.numpy() for tensor in sim._data.tensors['memory']]
    launch = _device._resident_launch

    class Failure:
        count = 0

        def __getattr__(self, name):
            return getattr(session, name)

        def execute(self, executable, inputs, outputs):
            self.count += 1
            if self.count == 3 * len(before):
                raise RuntimeError('last batch failed')
            return session.execute(executable, inputs, outputs)

    def fail_last(program, *args):
        with monkeypatch.context() as inject:
            if 'memory' in program.commits:
                failure = Failure()
                inject.setattr(_device, '_runtime', lambda: (runtime, failure))
            return launch(program, *args)

    monkeypatch.setattr(_device, '_resident_launch', fail_last)
    with pytest.raises(RuntimeError, match='last batch failed'):
        sim.step()
    assert launcher.last_run() is None
    for previous, tensor in zip(before, sim._data.tensors['memory'], strict=True):
        np.testing.assert_array_equal(previous, tensor.numpy())


def test_public_shadow():
    from neuron_sim.render.lighting import shadow_resident

    sim = Sim(FRAME, 1, 'trn')
    item = step_shadow.SHADOW
    step_extension.enable(sim, step_extension.ResidentExtension(item.binding, item.phase, item.state,
                                                               resident=shadow_resident.build))
    sim.step()
    record = launcher.last_run()['steps'][-1]
    assert record['segment'] == item.binding.segment and record['uploads'] == 0
    assert {'shadow_lighting', 'resident_splice'} <= {launch['kernel'] for launch in record['launches']}
    state = step_extension.read_state(sim)
    for spec in item.state:
        assert state[spec.name].shape == (1, *layout.field_shapes(spec, sim._model)[0])
        assert spec.name in sim._data.written


def test_combined_render():
    from neuron_sim.render.lighting import render_light_resident

    sim = Sim(FRAME, 1, 'trn')
    chain = step_extension.ResidentChain(PASSES, groups=((NAMES, render_light_resident.build),))
    step_extension.enable(sim, chain)
    sim.step()
    frame, = [step for step in launcher.last_run()['steps'] if step['segment'] in NAMES]
    assert [leaf['path'] for leaf in frame['launches'][:2]] == list(NAMES)
    assert set(chain.outputs) <= sim._data.written
    assert sim.read('raster_geomid')['raster_geomid'].item() == 0


def _expected(model, count):
    from neuron_sim.render.lighting import shadow_resident

    paths = []
    for batch, start in enumerate(range(0, count, 128)):
        rows = min(128, count - start)
        plan = shadow_resident.build(model, rows=rows)
        paths.extend((batch, rows, leaf.path, leaf.kernel.segment) for leaf in plan.steps)
        for name in step_shadow.BINDING.writes:
            paths.extend((batch, rows, f'commit/{name}/{index}', 'resident_splice')
                         for index in range(len(plan.commits[name])))
    return paths


def _launches(record, paths):
    from neuron_sim.runtime import conv as _conv

    assert record['execution'] == 'chip' and record['uploads'] == record['bytes_in'] == 0
    leaves = record['launches']
    assert [(item['batch'], item['nenv'], item['path'], item['kernel']) for item in leaves] == paths
    kernels = [item['kernel'] for item in leaves]
    assert set(LEAVES).issubset(kernels)
    assert kernels.count('render_shadow_step') == kernels.count('shadow_slots') == 2 * kernels.count('shadow_lighting')
    for item in leaves:
        assert item['executed'] == 'chip' and item['seconds'] > 0
        assert 0 < item['sbuf_peak'] <= _conv.CAPACITY and sum(item['instructions'].values()) > 0


def _center(ref):
    return replace(ref, site_id=ref.site_id[16:17], pnt=ref.pnt[:, 16:17],
                   ray_geomid=ref.ray_geomid[..., 16:17], alternate=ref.alternate[..., 16:17])


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv, device as _device

    count = request.param
    source = _scene(tmp_path_factory.mktemp('shadow'), reverse=count != 1)
    if count > 128:
        source.cam_resolution[:, 0] = 1
    samples = list(islice(_trajectory(source, count), 5 if count > 128 else 49))
    sim = Sim(source, nenv=count, device='trn')
    step_shadow.enable(sim)
    paths = _expected(sim._model, count)
    sim.reset(qpos=samples[0][1], qvel=samples[0][2])
    history, times = [], []
    for ref, start, velocity in samples:
        before = perf_counter()
        sim.step()
        times.append(perf_counter() - before)
        run = launcher.last_run()
        assert run['execution'] == 'chip'
        names = [step['segment'] for step in run['steps']]
        assert names[-2:] == ['integrate_euler', 'step_shadow'] and names.count('step_shadow') == 1
        record = run['steps'][-1]
        _launches(record, paths)
        report = sim.accounting()
        assert report['host_segments'] == report['host_copies'] == 0
        assert report['segments']['step_shadow']['devices']['trn']['calls'] == len(paths)
        state = step_extension.read_state(sim)
        assert sim.accounting()['copies']['out'] > 0
        assert_array_equal(sim.read('qpos')['qpos'], start + np.float32(source.opt.timestep) * velocity)
        history.append((_center(ref) if count > 128 else ref, state))
    allocations = _device.last_allocations()
    assert [item['kernel'] for item in allocations] == [path[-1] for path in paths]
    peak = max(item['sbuf_allocated'] for item in allocations)
    assert 0 < peak <= _conv.CAPACITY
    return sim, history, record, paths


def test_post_integration_frames(trajectory):
    _, history, _, _ = trajectory
    check_shadow_boundaries([ref for ref, _ in history])
    for ref, state in history:
        _check(state, ref, slice(None))


def test_forward_preserves_publication(trajectory):
    sim, history, _, _ = trajectory
    sim.forward()
    assert all(step['segment'] != 'step_shadow' for step in launcher.last_run()['steps'])
    sim.step(0)
    for name, value in step_extension.read_state(sim).items():
        assert_array_equal(value, history[-1][1][name])


def test_missing_light_launch(trajectory):
    _, _, record, paths = trajectory
    leaves = list(record['launches'])
    del leaves[next(index for index, item in enumerate(leaves) if item['kernel'] == 'render_shadow_step')]
    with pytest.raises(AssertionError):
        _launches(dict(record, launches=leaves), paths)


@pytest.mark.parametrize('fault', ['previous_rgb', 'visibility', 'swapped_lights'])
def test_reject_bad_frame(trajectory, fault):
    _, history, _, _ = trajectory
    ref, state = history[4]
    broken = state.copy()
    if fault == 'previous_rgb':
        broken['shadow_rgb'] = history[3][1]['shadow_rgb']
    elif fault == 'visibility':
        broken['shadow_visibility'] = ~state['shadow_visibility']
    else:
        ref, state = history[0]
        broken = dict(state, shadow_visibility=state['shadow_visibility'][..., ::-1],
                      shadow_ray_geomid=state['shadow_ray_geomid'][..., ::-1])
    with pytest.raises(AssertionError):
        _check(broken, ref, slice(None))
