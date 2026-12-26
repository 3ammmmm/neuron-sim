"""Two explicit test capabilities on a unit-mass slider, including real NKI launches."""

from dataclasses import replace
from functools import partial
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.runtime.step_extension import StepExtension, bind_batch, enable, read_state, with_extensions
from neuron_sim.sim import Sim
from neuron_sim.types import Binding
from tests.constraint.core.test_efc_jac import compile_program

XML = """<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>"""
SOLVE = StepExtension(Binding('slider_solve', ('qacc_smooth', 'memory'), ('qacc', 'qfrc_constraint')), 'solve')
MEMORY = layout.FieldSpec('memory', ('nv',), 'real', 'advance', 'memory', zero=2)
ADVANCE = StepExtension(Binding('slider_advance', ('qvel', 'memory'), ('memory',)), 'advance', (MEMORY,))


def _solve(model, data):
    assert model.dtype == data.dtype
    return data.replace(qacc=data.qacc_smooth + data.memory, qfrc_constraint=data.memory.copy())


def _advance(model, data):
    return data.replace(memory=data.memory + data.qvel)


def _build(item, model, G=1):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    binding = item.binding
    solve = item.phase == 'solve'
    shape = (128, G * model.nv)

    @nki.jit
    def kernel(source, history):
        left = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        right = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        total = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=left, src=source)
        nisa.dma_copy(dst=right, src=history)
        nisa.tensor_tensor(dst=total, data1=left, data2=right, op=nl.add, engine=nisa.vector_engine)
        output = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=total)
        if solve:
            force = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=force, src=right)
            return output, force
        return output

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, {'Vector': 1, 'DMA': 3 + int(solve)},
                        12 * shape[1], kernel, (shape, shape))


@pytest.fixture(autouse=True)
def implementations(monkeypatch):
    for item, run in ((SOLVE, _solve), (ADVANCE, _advance)):
        for role in ('reference', 'kernel'):
            module = ModuleType(ops.label(item.binding.segment, role))
            module.BINDING = item.binding
            if role == 'reference':
                module.run = run
            else:
                module.build = partial(_build, item)
            monkeypatch.setitem(registry._PROVIDED, (role, item.binding.segment), module)
    yield
    launcher.set_recorder(None)


def _names():
    return [record['segment'] for record in launcher.last_run()['steps']]


@pytest.mark.compiled
@pytest.mark.parametrize('item', [SOLVE, ADVANCE], ids=['solve', 'advance'])
def test_compiled_entry(item, tmp_path, record_property):
    kernel = _build(item, Sim(XML)._model)
    source = np.arange(128, dtype=np.float32)[:, None]
    memory = np.full_like(source, 2)
    outputs, _, counts = compile_program(kernel, (source, memory), tmp_path)
    record_property('instructions', counts)
    if item is SOLVE:
        outputs, force = outputs
        np.testing.assert_array_equal(force, memory)
    np.testing.assert_array_equal(outputs, source + 2)


@pytest.mark.parametrize(('device', 'nenv'), [('reference', 1), ('reference', 7),
                                              pytest.param('sim', 129, marks=pytest.mark.simulator)])
def test_public_step(monkeypatch, device, nenv):
    sim = Sim(XML, nenv, device)
    enable(sim, ADVANCE, SOLVE)
    other = 'reference' if device == 'sim' else 'kernel'
    for name in ('slider_solve', 'slider_advance'):
        monkeypatch.setitem(registry._PROVIDED, (other, name), None)
    velocity = np.arange(nenv, dtype=np.float32)[:, None]
    sim.write(qvel=velocity)
    sim.step()
    result = sim.read('qvel', 'qpos', 'time', 'qacc', 'qfrc_constraint')
    np.testing.assert_array_equal(result['qvel'], velocity + 1)
    np.testing.assert_array_equal(result['qpos'], (velocity + 1) / 2)
    np.testing.assert_array_equal(result['time'], 0.5)
    np.testing.assert_array_equal(result['qacc'], 2)
    np.testing.assert_array_equal(result['qfrc_constraint'], 2)
    np.testing.assert_array_equal(read_state(sim)['memory'], velocity + 3)
    assert _names()[-5:] == ['acceleration', 'slider_solve', 'check_state', 'integrate_euler', 'slider_advance']
    assert not {'qacc <- qacc_smooth', 'qfrc_constraint'} & set(_names())
    records = [record for record in launcher.last_run()['steps'] if record['segment'].startswith('slider_')]
    assert len(records) == 2
    for record in records:
        assert record['device'] == device
        if device == 'sim':
            assert record['executed'] == 'simulator'
            assert record['kernel_module'] == ops.label(record['segment'], 'kernel')
            assert record['instructions']['Vector'] == 2
        else:
            assert record['kernel'] == ops.label(record['segment'], 'reference')


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_cross_step_and_forward(device):
    sim = Sim(XML, 1, device)
    enable(sim, SOLVE, ADVANCE)
    sim.step(2)
    assert _names().count('slider_advance') == _names().count('integrate_euler') == 2
    np.testing.assert_array_equal(read_state(sim)['memory'], [[5.5]])
    sim.forward()
    assert _names()[-2:] == ['slider_solve', 'check_state']
    assert 'slider_advance' not in _names()
    np.testing.assert_array_equal(sim.read('qacc')['qacc'], [[5.5]])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[5.5]])
    sim.step()
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], [[4.375]])
    np.testing.assert_array_equal(sim.read('time')['time'], [1.5])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[10.75]])


@pytest.mark.parametrize('observe_first', [False, True])
def test_advance_order(monkeypatch, observe_first):
    observed = replace(MEMORY, name='observed', put='observed', zero=0)
    binding = Binding('observe_memory', ('memory',), ('observed',))
    observer = StepExtension(binding, 'advance', (observed,))
    module = ModuleType(ops.label('observe_memory', 'reference'))
    module.BINDING = binding
    module.run = lambda model, data: data.replace(observed=data.memory.copy())
    monkeypatch.setitem(registry._PROVIDED, ('reference', 'observe_memory'), module)
    sim = Sim(XML)
    advances = (observer, ADVANCE) if observe_first else (ADVANCE, observer)
    enable(sim, *advances, SOLVE)
    sim.step()
    assert _names()[-2:] == [item.binding.segment for item in advances]
    np.testing.assert_array_equal(read_state(sim)['observed'], [[2 if observe_first else 3]])


@pytest.mark.parametrize(('device', 'role'), [('reference', 'reference'),
                                              pytest.param('sim', 'kernel', marks=pytest.mark.simulator)])
def test_binding_mismatch(monkeypatch, device, role):
    sim = Sim(XML, device=device)
    enable(sim, SOLVE, ADVANCE)
    module = registry._PROVIDED[(role, 'slider_solve')]
    monkeypatch.setattr(module, 'BINDING', replace(SOLVE.binding, reads=('memory',)))
    with pytest.raises(ValueError, match='slider_solve: implementation binding mismatch'):
        sim.step()
    assert launcher.last_run() is None
    np.testing.assert_array_equal(sim.read('time')['time'], [0])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])


def test_constrained_replacement_and_prefixes():
    sim = Sim(XML.replace('type="slide"', 'type="slide" range="-2 2"'))
    old = sim._model
    enable(sim, SOLVE, ADVANCE)
    for endpoint in ('constraint_assemble', 'acceleration'):
        assert plan.build_plan(sim._model, through=endpoint) == plan.build_plan(old, through=endpoint)
    sim.step()
    assert 'constraint_assemble' in _names()
    assert not {'solve_cg', 'solve_newton', 'newton_islands'} & set(_names())
    assert _names().count('slider_solve') == 1
    np.testing.assert_array_equal(sim.read('qvel')['qvel'], [[1]])


def test_rk4_substages_do_not_advance_history():
    sim = Sim(XML.replace('<option ', '<option integrator="RK4" '))
    with pytest.raises(plan.UnsupportedPlanError, match='RK4'):
        enable(sim, SOLVE, ADVANCE)
    enable(sim, ADVANCE)
    sim.write(qvel=np.ones((1, 1), np.float32))
    sim.step()
    assert _names()[-2:] == ['integrate_rk4', 'slider_advance']
    np.testing.assert_array_equal(read_state(sim)['memory'], [[3]])


def test_model_and_cache_isolation():
    first, plain, second = Sim(XML), Sim(XML), Sim(XML)
    first.forward()
    plain.forward()
    baseline = _names()
    enable(first, SOLVE, ADVANCE)
    enable(second, SOLVE, replace(ADVANCE, state=(replace(MEMORY, zero=8),)))
    for sim in (first, second, plain, first):
        sim.step()
        if sim is plain:
            assert _names() == baseline + ['integrate_euler']
    assert read_state(plain) == {}
    np.testing.assert_array_equal(plain.read('qpos')['qpos'], [[0]])
    np.testing.assert_array_equal(read_state(first)['memory'], [[5.5]])
    np.testing.assert_array_equal(read_state(second)['memory'], [[12]])
    with pytest.raises(ValueError, match='another model'):
        launcher.run_plan(second._model, first._data, device='reference')
    assert launcher.last_run() is None


def test_fresh_batch_and_precision():
    model = with_extensions(Sim(XML)._model, SOLVE, ADVANCE)
    fresh = loader.make_data(model, 7, np.float64)
    one = launcher.run_plan(model, fresh, device='reference')
    two = launcher.run_plan(model, one, device='reference')
    assert two.memory.dtype == np.float64
    np.testing.assert_array_equal(one.memory, 3)
    np.testing.assert_array_equal(two.memory, 5.5)
    np.testing.assert_array_equal(bind_batch(model, fresh).memory, 2)
    assert bind_batch(model, loader.make_data(model, 0, np.float32)).memory.shape == (0, 1)


def test_initial_values_are_batch_local():
    sim = Sim(XML, 2)
    seed = np.array([[2], [-4]], np.float32)
    for invalid in (seed[:1], seed.astype(np.float64)):
        with pytest.raises(ValueError, match='expected initial'):
            enable(sim, ADVANCE, SOLVE, memory=invalid)
    enable(sim, ADVANCE, SOLVE, memory=seed)
    seed.fill(0)
    read_state(sim)['memory'].fill(0)
    sim.step()
    np.testing.assert_array_equal(sim.read('qvel')['qvel'], [[1], [-2]])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[3], [-6]])


def test_forward_does_not_commit_solver_history(monkeypatch):
    sim = Sim(XML)
    binding = replace(SOLVE.binding, writes=(*SOLVE.binding.writes, 'memory'))
    module = registry._PROVIDED[('reference', 'slider_solve')]
    monkeypatch.setattr(module, 'BINDING', binding)
    monkeypatch.setattr(module, 'run', lambda model, data: _solve(model, data).replace(memory=data.memory + 1))
    enable(sim, StepExtension(binding, 'solve', (MEMORY,)))
    sim.forward()
    sim.forward()
    np.testing.assert_array_equal(sim.read('qacc')['qacc'], [[2]])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])
    sim.step()
    np.testing.assert_array_equal(read_state(sim)['memory'], [[3]])


def _renamed(item):
    return replace(item, binding=replace(item.binding, segment='other'), state=())


@pytest.mark.parametrize(('items', 'error'), [
    ((ADVANCE, ADVANCE), 'duplicate extension'),
    ((ADVANCE, SOLVE, _renamed(SOLVE)), 'one replacement solver'),
    ((ADVANCE, _renamed(ADVANCE)), 'duplicate commit'),
    ((ADVANCE, replace(_renamed(ADVANCE), state=(MEMORY,))), 'duplicate state'),
    ((replace(ADVANCE, exclusive='family'), replace(SOLVE, exclusive='family')), 'exclusive group'),
    ((replace(ADVANCE, phase='unknown'),), 'unknown extension phase'),
    ((SOLVE,), 'unknown extension fields'),
    ((replace(ADVANCE, binding=Binding('bad', (), ('time',))),), 'protected outputs'),
    ((replace(ADVANCE, binding=Binding('bad', (), ('memory', 'memory'))),), 'duplicate ports'),
    ((replace(ADVANCE, binding=Binding('bad', (), ('qacc',)), phase='solve'),), 'solver must produce'),
    ((replace(ADVANCE, binding=Binding('integrate_euler', (), ('memory',))),), 'duplicates scheduled'),
])
def test_rejected_before_execution(items, error):
    sim = Sim(XML)
    old = sim._model
    with pytest.raises(ValueError, match=error):
        enable(sim, *items)
    assert sim._model is old and read_state(sim) == {}


@pytest.mark.parametrize(('device', 'role', 'entry'), [('reference', 'reference', 'run'),
                                                       pytest.param('sim', 'kernel', 'build',
                                                                    marks=pytest.mark.simulator)])
def test_error_is_not_rerouted(monkeypatch, device, role, entry):
    sim = Sim(XML, device=device)
    enable(sim, SOLVE, ADVANCE)
    failure = RuntimeError('advance failed')

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(registry._PROVIDED[(role, 'slider_advance')], entry, fail)
    with pytest.raises(RuntimeError) as caught:
        sim.step()
    assert caught.value is failure and launcher.last_run() is None
    np.testing.assert_array_equal(sim.read('time')['time'], [0])
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])


def test_missing_entry_has_context(monkeypatch):
    sim = Sim(XML)
    enable(sim, ADVANCE)
    monkeypatch.setitem(registry._PROVIDED, ('reference', 'slider_advance'), None)
    with pytest.raises(launcher.MissingSegment, match=r'iteration 1, step .*integrate/slider_advance'):
        sim.step()
    assert launcher.last_run() is None


def test_bound_fields_and_bad_output(monkeypatch):
    sim = Sim(XML)
    enable(sim, ADVANCE)

    def malformed(model, data):
        assert not hasattr(data, 'time') and not data.memory.flags.writeable
        return data.replace(memory=data.memory[:, :0])

    monkeypatch.setattr(registry._PROVIDED[('reference', 'slider_advance')], 'run', malformed)
    with pytest.raises(ValueError, match='incompatible output memory'):
        sim.step()
    assert launcher.last_run() is None
    np.testing.assert_array_equal(read_state(sim)['memory'], [[2]])
