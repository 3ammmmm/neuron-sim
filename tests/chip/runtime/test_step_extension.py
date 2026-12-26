"""Real blocking extension launches on the public slider step."""

from dataclasses import replace
from math import prod

import mujoco
import numpy as np
import pytest

from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout
from neuron_sim.runtime.step_extension import RenderChain, enable, read_state, with_extensions
from neuron_sim.sim import Sim
from neuron_sim.render.core.raster import static as raster
from tests.runtime.test_step_extension_behaviour import ADVANCE, SOLVE, XML
from tests.runtime.test_step_extension_behaviour import implementations as implementations
from tests.support import extension_case_runner as gate
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip


def test_resident_history_and_reset():
    seed = np.arange(129, dtype=np.float32)[:, None] - 3
    sim = Sim(XML, len(seed), 'trn')
    enable(sim, ADVANCE, SOLVE, memory=seed.copy())
    assert sim.accounting()['host_copies'] > 0
    with pytest.raises(ValueError, match='not writable'):
        sim.write(memory=seed)
    sim.step()
    sim.reset()
    for scale, velocity in ((1.5, .5), (2.75, 1.25)):
        sample = gate.measure(sim, len(seed), ['slider_solve', 'slider_advance'])
        assert sample['accounting']['host_copies'] == 0
        np.testing.assert_array_equal(read_state(sim)['memory'], seed * scale)
        np.testing.assert_array_equal(sim.read('qvel')['qvel'], seed * velocity)
        assert sim.accounting()['host_copies'] > 0
    sim.reset([0, 128])
    expected = seed * 2.75
    expected[[0, 128]] = seed[[0, 128]]
    np.testing.assert_array_equal(sim.read('memory')['memory'], expected)
    sim.forward()
    np.testing.assert_array_equal(sim.read('qacc')['qacc'], expected)
    np.testing.assert_array_equal(read_state(sim)['memory'], expected)
    sim.step()
    np.testing.assert_array_equal(sim.read('memory', env_ids=[128, 0])['memory'], seed[[128, 0]] * 1.5)


def test_no_extensions():
    sim = Sim(XML, 1, 'trn')
    sim.step()
    sim.reset()
    sample = gate.measure(sim, 1, ['qacc <- qacc_smooth', 'qfrc_constraint', 'integrate_euler'])
    assert read_state(sim) == {}
    assert not any(step['segment'].startswith('slider_') for step in sample['plan']['steps'])
    np.testing.assert_array_equal(sim.read('time')['time'], [.5])


def test_solver_history(monkeypatch):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    binding = replace(SOLVE.binding, writes=(*SOLVE.binding.writes, 'memory'))
    module = registry._PROVIDED[('kernel', 'slider_solve')]
    monkeypatch.setattr(module, 'BINDING', binding)

    def build(model, G=1):
        context = _conv.Context(G)
        smooth, old = (context.temp(1, model.nv) for _ in binding.reads)
        total = context.binary('add', smooth, old)
        shapes, ops = tuple(context.shapes), tuple(context.ops)
        outputs = (total.slot, old.slot, total.slot)
        context.instructions['DMA'] += len(binding.reads) + len(outputs)

        @nki.jit
        def kernel(source, history):
            slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
            nisa.dma_copy(dst=slots[0], src=source)
            nisa.dma_copy(dst=slots[1], src=history)
            _conv.execute_ops(slots, ops)
            results = []
            for index in outputs:
                result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=result, src=slots[index])
                results.append(result)
            return tuple(results)

        return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, context.instructions, context.peak,
                            kernel, shapes[:2])

    monkeypatch.setattr(module, 'build', build)
    sim = Sim(XML, device='trn')
    enable(sim, replace(SOLVE, binding=binding, state=ADVANCE.state))
    sim.write(qfrc_applied=np.ones((1, 1), np.float32))
    sim.forward()
    np.testing.assert_array_equal(sim.read('qacc')['qacc'], [[3]])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])
    sim.step(2)
    np.testing.assert_array_equal(sim.read('qfrc_constraint')['qfrc_constraint'], [[3]])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[4]])
    sim.reset()
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])


def test_no_host_batch():
    sim = Sim(XML)
    with pytest.raises(TypeError, match='DeviceData'):
        launcher.run_plan(with_extensions(sim._model, ADVANCE), sim._data, device='trn')


@pytest.mark.parametrize('bad', ['LocalPlan', 'binding', 'outputs'])
def test_illegal_implementation(monkeypatch, bad):
    from neuron_sim.runtime import conv as _conv

    sim = Sim(XML, device='trn')
    module = registry._PROVIDED[('kernel', 'slider_solve')]
    if bad == 'binding':
        monkeypatch.setattr(module, 'BINDING', ADVANCE.binding)
    else:
        kernel = module.build(sim._model)
        if bad == 'LocalPlan':
            kernel = _conv.LocalPlan(lambda *_: pytest.fail('host fallback'))
        else:
            kernel.output_names = ('time', 'qfrc_constraint')
        monkeypatch.setattr(module, 'build', lambda *args, **kwargs: kernel)
    with pytest.raises((launcher.MissingSegment, ValueError), match='LocalPlan|binding mismatch|ports'):
        enable(sim, SOLVE, ADVANCE)
        sim.step()
    assert launcher.last_run() is None


@pytest.mark.parametrize('name', ['qpos', 'flags', 'time'])
def test_render_permissions(name):
    sim = Sim(XML.replace('<worldbody>', '<worldbody><camera resolution="1 1"/>'), device='trn')
    with pytest.raises(ValueError, match='invalid render outputs'):
        enable(sim, RenderChain((raster.BINDING,), (name,)))
    with pytest.raises(ValueError, match='protected outputs'):
        enable(sim, replace(ADVANCE, binding=replace(ADVANCE.binding, writes=(name,))))


def _probe(model, G=1):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    binding = raster.BINDING
    fields = layout.table(model)
    context = _conv.Context(G)
    for name in binding.writes:
        spec = fields[name]
        width = prod(layout.field_shapes(spec, model)[0])
        tile = context.temp(1, width, nl.float32 if spec.kind == 'real' else nl.int32)
        if name != 'raster_rgb':
            context.issue('fill', tile, tile, 7)
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    rgb = binding.writes.index('raster_rgb')
    context.instructions['DMA'] += len(shapes) + 1

    @nki.jit
    def kernel(position):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[rgb], src=position)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index, shape in enumerate(shapes):
            result = nl.ndarray(shape, types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, context.instructions, context.peak,
                        kernel, (shapes[rgb],), input_names=('geom_xpos',))


def test_render_publication(monkeypatch):
    from neuron_sim.render.core.raster import kernel as raster_kernel

    monkeypatch.setattr(raster_kernel, 'build', _probe)
    monkeypatch.setattr(raster_kernel, 'build_resident', lambda model, counters: _probe(model))
    sim = Sim(XML.replace('<worldbody>', '<worldbody><camera resolution="1 1"/>'), device='trn')
    enable(sim, RenderChain((raster.BINDING,), ('raster_rgb',)))
    sim.step()
    sim.reset(qpos=np.array([[2]], np.float32), qvel=np.array([[1]], np.float32))
    for expected in (2., 2.5):
        sample = gate.measure(sim, 1, ['raster'])
        segments = [step['segment'] for step in sample['plan']['steps']]
        assert segments.index('check_state') < segments.index('raster') < segments.index('integrate_euler')
        result = sim.read('raster_rgb', 'raster_depth', 'flags', 'overflow_count')
        np.testing.assert_array_equal(result['raster_rgb'].reshape(3), [0, 0, expected])
        np.testing.assert_array_equal(result['raster_depth'], -1)
        for name in ('flags', 'overflow_count'):
            np.testing.assert_array_equal(result[name], 0)
    sim.forward()
    np.testing.assert_array_equal(sim.read('raster_rgb')['raster_rgb'], result['raster_rgb'])


def _reference(entry):
    change = entry['qfrc_applied'] * .5
    velocity = entry['qvel'] + change
    expected = dict(memory=entry['memory'] + velocity, qvel=velocity, time=entry['time'] + .5)
    rules = dict(memory=dict(kind='sum', terms=[entry['memory'], velocity], rounds=1),
                 qvel=dict(kind='sum', terms=[entry['qvel'], change], rounds=1), time=dict(kind='exact'))
    return expected, rules


def _score(*, level, frame, entry, actual):
    model = mujoco.MjModel.from_xml_string(XML)
    with harness_path():
        table = metrics.Tolerances.load()
        for env, force in enumerate(entry['qfrc_applied']):
            data = mujoco.MjData(model)
            for name in ('qpos', 'qvel', 'qacc_warmstart'):
                getattr(data, name)[:] = entry[name][env]
            data.qfrc_applied[:] = force
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_fwdVelocity(model, data)
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            rows = metrics.check_solve(model, data, 'solve_newton@validation', table, qacc=actual['qacc'][env])
            yield SpecialtyResult(level, frame, SOLVER, rows, env)


def cases(capability, seed):
    memory = np.arange(7, dtype=np.float32)[:, None] + seed
    yield dict(name='history', capability=capability, source=XML, nenv=7, segments=['slider_advance'], models={},
               extensions=(ADVANCE,), initial=dict(memory=memory), inputs=dict(qvel=np.zeros_like(memory)),
               frames=[dict(qfrc_applied=np.full_like(memory, force)) for force in (2, -4)],
               read_inputs=['qpos', 'qacc_warmstart'], outputs=['memory', 'qvel', 'time', 'qacc'],
               reference=_reference, specialty={SOLVER: ('qacc',)}, score=_score)


def test_sequence():
    report = gate.run('slider_advance', __name__, seed=7)['project_specific']['history']
    assert report['scores']['ok']
    checks = report['scores']['checks']
    assert len([row for row in checks if row['source'] == SOLVER]) == 2 * 2 * 7
    for level in ('3', '4'):
        first, second = report['levels'][level]['frames']
        for sample in (first, second):
            gate.check_step(sample, 7, ['slider_advance'])
        seed = np.arange(7, dtype=np.float32)[:, None] + 7
        assert first['entry_sha256']['memory'] == second['actual_sha256']['memory'] == gate.digest(seed)
        assert first['actual_sha256']['memory'] == second['entry_sha256']['memory'] == gate.digest(seed + 1)


def test_missing_specialty(monkeypatch):
    monkeypatch.setattr(registry.own_module(__name__), '_score', lambda **kwargs: [])
    with pytest.raises(ValueError, match='specialty: missing'):
        gate.run('slider_advance', __name__, levels='3')
