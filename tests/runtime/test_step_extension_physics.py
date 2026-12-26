"""Shared three-device probes for step ownership and publication."""

from dataclasses import replace
from functools import partial
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout, plan
from neuron_sim.runtime.step_extension import StepExtension, enable, read_state, reset, with_extensions
from neuron_sim.sim import Sim
from neuron_sim.actuation.core.general_drive_step.static import BINDING
from neuron_sim.types import Binding
from tests.runtime.test_step_extension_behaviour import ADVANCE, SOLVE, XML
from tests.runtime.test_step_extension_behaviour import implementations as implementations
from tests.constraint.core.test_efc_jac import compile_program

DRIVEN = XML.replace('<joint ', '<joint name="slider" ').replace(
    '</mujoco>', '<actuator><general joint="slider" dyntype="integrator"/></actuator></mujoco>')
CONTACT = XML.replace('<worldbody>', '<worldbody><geom type="plane" size="1 1 .1" condim="1"/>').replace(
    '<geom size', '<geom condim="1" size')
CONTACT_FAILURES = (
    (launcher.MissingSegment, 'contact_assemble: host-array LocalPlan needs a resident device implementation'),
    (launcher.MissingSegment, 'missing contact leaf'),
    (RuntimeError, 'resident execution failed'),
)


def _field(name, kind='real'):
    return layout.FieldSpec(name, (1,), kind, 'state', name)


def _probe(phase, names, state=()):
    return StepExtension(Binding('probe_' + phase, names, names), phase, state)


PRE = replace(_probe('pre_step', ('scale', 'key', 'counter'),
                     (_field('scale'), _field('key', 'uint32'), _field('counter', 'uint64'))),
              static_config=(('delta', 1.),))
MATERIAL = _probe('material', ('contact_includemargin', 'restitution_target'), (_field('restitution_target'),))
POST = _probe('post_actuation', ('qfrc_actuator',))
DRIVE = StepExtension(BINDING, 'replace_actuation')
INTEGRATED = _probe('integrated', ('qpos', 'qvel', 'time', 'trace'), (_field('trace'),))


def _offsets(item, model):
    if item == PRE:
        return (model.stat['delta'], None, None)
    if item == MATERIAL:
        return (.125, .25)
    if item == POST:
        return (1.,)
    return (1., 2., model.opt.timestep, 3.)


def _numpy_ref(item, model, data):
    updates = {}
    for name, offset in zip(item.binding.writes, _offsets(item, model), strict=True):
        value = getattr(data, name)
        if offset is None:
            mask = 0x8000000080000000 if value.dtype == np.uint64 else 0x80000000
            updates[name] = value ^ mask
        else:
            updates[name] = value + offset
    return data.replace(**updates)


def _build(item, model, G=1):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    binding = item.binding
    context = _conv.Context(G)
    for name, offset in zip(binding.reads, _offsets(item, model), strict=True):
        tile = context.temp(1, 2 if name == 'counter' else 1, nl.int32 if offset is None else nl.float32)
        if offset is None:
            context.issue('neg', tile, tile)
        else:
            context.issue('offset', tile, tile, float(offset))
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    context.instructions['DMA'] += 2 * len(shapes)

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None):
        sources = (first, second, third, fourth)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(shapes)):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index, shape in enumerate(shapes):
            result = nl.ndarray(shape, types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, context.instructions, context.peak,
                        kernel, shapes, types)


@pytest.fixture(autouse=True)
def probes(monkeypatch):
    for item in (PRE, POST, MATERIAL, INTEGRATED):
        for role, entry, function in (('reference', 'run', _numpy_ref), ('kernel', 'build', _build)):
            module = ModuleType(ops.label(item.binding.segment, role))
            module.BINDING = item.binding
            setattr(module, entry, partial(function, item))
            monkeypatch.setitem(registry._PROVIDED, (role, item.binding.segment), module)


def _records(sim, *items):
    from neuron_sim.runtime import conv as _conv

    record = launcher.last_run()
    steps = record['steps']
    names = [step['segment'] for step in steps]
    for item in items:
        name = item.binding.segment
        assert names.count(name) == 1
        step = steps[names.index(name)]
        assert step['execution'] == {'trn': 'chip', 'sim': 'simulator', 'reference': 'reference'}[sim._device]
        if sim._device == 'trn':
            assert record['execution'] == 'chip' and sim.accounting()['host_copies'] == 0
            assert sum(launch['nenv'] for launch in step['launches']) == sim._data.nenv
            assert all(launch['executed'] == 'chip' for launch in step['launches'])
            assert step['sbuf_peak'] > 0 and step['instructions']['DMA'] > 0
            from neuron_sim.runtime import device as _device

            kernel = sim._model.cache((_device.__name__, name, 'build'), lambda: pytest.fail('missing build'))
            assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    return names


def _step(sim, turn, *items):
    if sim._device == 'trn' and turn > 1:
        from tests.support.extension_case_runner import measure

        measure(sim, sim._data.nenv, [item.binding.segment for item in items])
    else:
        sim.step()


def check_history(device, count):
    sim = Sim(XML, count, device)
    scale = np.arange(count, dtype=np.float32)[:, None]
    key = np.arange(count, dtype=np.uint32)[:, None] + 0xF0010001
    counter = np.arange(count, dtype=np.uint64)[:, None] + 0xFEDCBA9876543210
    enable(sim, ADVANCE, INTEGRATED, PRE, scale=scale, key=key, counter=counter)
    for turn in (1, 2):
        sim.forward()
        names = _records(sim)
        assert 'probe_pre_step' not in names and 'probe_integrated' not in names
        np.testing.assert_array_equal(read_state(sim)['scale'], scale + turn - 1)
        _step(sim, turn, PRE, INTEGRATED, ADVANCE)
        names = _records(sim, PRE, INTEGRATED, ADVANCE)
        assert names[:2] == ['probe_pre_step', 'kinematics']
        assert names[-2:] == ['probe_integrated', 'slider_advance']
        assert not any(name.startswith('integrate_') for name in names)
        state = read_state(sim)
        np.testing.assert_array_equal(state['scale'], scale + turn)
        np.testing.assert_array_equal(state['key'], key ^ (0x80000000 if turn == 1 else 0))
        np.testing.assert_array_equal(state['counter'], counter ^ (0x8000000080000000 if turn == 1 else 0))
        assert state['counter'].dtype == np.uint64 and state['key'].dtype == np.uint32
        np.testing.assert_array_equal(state['trace'], turn * 3)
        np.testing.assert_array_equal(state['memory'], 2 + turn * (turn + 1))
        for name, value in sim.read('time', 'qpos', 'qvel').items():
            np.testing.assert_array_equal(value, turn * {'time': .5, 'qpos': 1, 'qvel': 2}[name])
    selected = [0, count - 1]
    sim.step()
    reset(sim, selected)
    expected = counter ^ 0x8000000080000000
    expected[selected] = counter[selected]
    np.testing.assert_array_equal(read_state(sim)['counter'], expected)
    sim.step()
    turns = np.full_like(scale, 4)
    turns[selected] = 1
    np.testing.assert_array_equal(read_state(sim)['scale'], scale + turns)
    np.testing.assert_array_equal(sim.read('time')['time'], turns[:, 0] * .5)


def check_drive(device, drive):
    sim = Sim(DRIVEN, 7, device)
    enable(sim, drive)
    control = np.arange(7, dtype=np.float32)[:, None] + 1
    sim.write(ctrl=control)
    for turn in (1, 2):
        for advance in (False, True):
            if advance:
                _step(sim, turn, drive)
            else:
                sim.forward()
            names = _records(sim, drive)
            assert names.index(drive.binding.segment) + 1 == names.index('acceleration')
            if drive == POST:
                assert names.index('actuation') + 1 == names.index(drive.binding.segment)
            else:
                assert 'actuation' not in names
            values = sim.read('act', 'act_dot', 'qfrc_actuator', 'qacc', 'time')
            np.testing.assert_array_equal(values['act'], control * .5 * (turn - 1 + advance))
            np.testing.assert_array_equal(values['act_dot'], control)
            np.testing.assert_array_equal(values['time'], .5 * (turn - 1 + advance))
            for name in ('qfrc_actuator', 'qacc'):
                np.testing.assert_array_equal(values[name], control * .5 * (turn - 1) + (drive == POST))


def check_material(device, material=True):
    sim = Sim(CONTACT.replace('<joint ', '<joint axis="1 0 0" '), 7, device)
    items = (SOLVE, MATERIAL) if material else (SOLVE,)
    enable(sim, *items, ADVANCE)
    for turn in (0, 1, 2):
        if turn == 0:
            sim.forward()
        else:
            _step(sim, turn, *items)
        names = _records(sim, *items)
        assert names.count('contact_assemble') == names.count('com_vel') == 1
        start = names.index('contact_assemble')
        middle = ['com_vel', 'probe_material'] if material else []
        assert names[start:start + 2 + len(middle)] == ['contact_assemble', *middle, 'constraint_assemble']
        assert names.count('integrate_euler') == names.count('slider_advance') == int(turn > 0)
        np.testing.assert_array_equal(sim.read('time')['time'], turn * .5)
        state = read_state(sim)
        np.testing.assert_array_equal(state['memory'], (2, 3, 5.5)[turn])
        for value in sim.read('contact_includemargin', 'efc_margin').values():
            assert value.size
            np.testing.assert_array_equal(value, .125 if material else 0)
        if material:
            np.testing.assert_array_equal(state['restitution_target'], (turn + 1) * .25)
    return sim


@pytest.mark.compiled
@pytest.mark.parametrize('item', [PRE, MATERIAL, POST, INTEGRATED], ids=lambda item: item.phase)
def test_compiled_probe(item, tmp_path):
    model = with_extensions(Sim(XML)._model, item)
    kernel = _build(item, model)
    args = tuple(np.arange(np.prod(shape), dtype=dtype).reshape(shape)
                 for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True))
    outputs, _, counts = compile_program(kernel, args, tmp_path)
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    for result, array, delta in zip(outputs, args, _offsets(item, model), strict=True):
        expected = array ^ np.int32(-2147483648) if delta is None else array + delta
        np.testing.assert_array_equal(result, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_history(device):
    check_history(device, 129)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('drive', [POST, DRIVE], ids=['correct', 'replace'])
def test_drive(device, drive):
    check_drive(device, drive)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('material', [False, True])
def test_material(device, material):
    check_material(device, material)


@pytest.mark.simulator
@pytest.mark.parametrize('material', [False, True])
@pytest.mark.parametrize(('failure', 'message'), CONTACT_FAILURES)
def test_contact_dispatch_failure(monkeypatch, tmp_path, material, failure, message):
    from neuron_sim.runtime import device as _device

    model = Sim(CONTACT)._model
    if material:
        model = with_extensions(model, MATERIAL)
    data = _device.DeviceData(0, np.float32, {}, {}, {})
    error = failure(message)
    attempts = []

    def dispatch(model, data, segment, launches, transfers):
        attempts.append(segment)
        if segment == 'contact_assemble':
            raise error

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected launch after contact dispatch failure')

    device_file = tmp_path / 'neuron0'
    device_file.touch()
    monkeypatch.setattr(_device, '_DEVICE', device_file)
    monkeypatch.setattr(launcher, '_resident_kernel', lambda *args: None)
    monkeypatch.setattr(_device, '_dispatch', dispatch)
    monkeypatch.setattr(_device, '_launch', forbidden)
    monkeypatch.setattr(_device, '_resident_launch', forbidden)
    with pytest.raises(failure) as caught:
        launcher.run_plan(model, data, device='trn')
    assert caught.value is error and launcher.last_run() is None
    assert attempts.count('contact_assemble') == 1 and attempts[-1] == 'contact_assemble'
    assert not data.written


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_rk4_samples_once(device):
    sim = Sim(XML.replace('<option ', '<option integrator="RK4" '), device=device)
    enable(sim, PRE)
    sim.forward()
    sim.step(2)
    np.testing.assert_array_equal(read_state(sim)['scale'], 2)


@pytest.mark.parametrize(('phase', 'field'), [
    ('pre_step', 'qpos'), ('material', 'contact_geom'), ('material', 'contact_dim'),
    ('material', 'efc_aref'), ('integrated', 'qacc'), ('advance', 'time'),
    ('post_actuation', 'ctrl'), ('replace_actuation', 'qvel'),
])
def test_protected(phase, field):
    sim = Sim(CONTACT.replace('<joint ', '<joint name="slider" ').replace(
        '</mujoco>', '<actuator><motor joint="slider"/></actuator></mujoco>'))
    required = {'integrated': ('qpos', 'qvel', 'time'), 'post_actuation': ('qfrc_actuator',),
                'replace_actuation': ('qfrc_actuator', 'actuator_force')}
    with pytest.raises(ValueError, match='protected outputs'):
        enable(sim, _probe(phase, (*required.get(phase, ()), field)))
    assert not plan.declarations(sim._model)


@pytest.mark.parametrize(('items', 'message'), [
    ((POST, DRIVE), 'conflicting drive'), ((MATERIAL,), 'contact generation'),
    ((_probe('integrated', ('qpos', 'qvel')),), 'qpos, qvel and time'),
    ((_probe('replace_actuation', ('qfrc_actuator',)),), 'missing replacement'),
    ((INTEGRATED, StepExtension(Binding('other', (), ('time',)), 'integrated')), 'only one integrated'),
    ((PRE, replace(POST, static_config=PRE.static_config)), 'duplicate static key'),
])
def test_conflicts(items, message):
    with pytest.raises(ValueError, match=message):
        enable(Sim(DRIVEN), *items)


@pytest.mark.simulator
def test_default_and_local_config():
    sim = Sim(XML)
    base = sim._model
    plain = plan.build_plan(base)
    model = with_extensions(base, PRE, INTEGRATED)
    assert 'delta' not in base.stat and model.stat['delta'] == 1
    assert plan.forward_steps(plan.build_plan(model)) == plan.forward_steps(plain)
    sim.step()
    assert _records(sim) == [step.name for step in plain.steps]
    assert plan.build_plan(base) == plain


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_combined_step(device):
    xml = DRIVEN.replace('<worldbody>', '<worldbody><geom type="plane" size="1 1 .1" condim="1"/>').replace(
        '<geom size', '<geom condim="1" size')
    sim = Sim(xml, device=device)
    enable(sim, INTEGRATED, SOLVE, ADVANCE, DRIVE, MATERIAL, PRE)
    sim.write(ctrl=np.array([[2]], np.float32))
    sim.step(2)
    names = [step['segment'] for step in launcher.last_run()['steps']]
    expected = [item.binding.segment for item in (PRE, MATERIAL, DRIVE, SOLVE, INTEGRATED, ADVANCE)]
    assert [name for name in names if name in expected] == expected * 2
    assert 'actuation' not in names and 'integrate_euler' not in names
    np.testing.assert_array_equal(sim.read('act')['act'], 2)
    np.testing.assert_array_equal(sim.read('time')['time'], 1)
    np.testing.assert_array_equal(read_state(sim)['scale'], 2)
    sim.forward()
    np.testing.assert_array_equal(sim.read('act')['act'], 2)
    np.testing.assert_array_equal(sim.read('time')['time'], 1)
    np.testing.assert_array_equal(read_state(sim)['trace'], 6)


def test_static_input_snapshot_and_precision():
    base = Sim(XML)._model
    table = np.array([11, 42], np.int32)
    first = with_extensions(base, replace(PRE, static_config=(('table', table),)))
    table[0] = 22
    second = with_extensions(base, replace(PRE, static_config=(('table', table),)))
    assert first.stat['table'][0] == 11 and second.stat['table'][0] == 22
    assert not first.stat['table'].flags.writeable and 'table' not in base.stat
    with pytest.raises(ValueError, match='counter: expected initial'):
        enable(Sim(XML), PRE, counter=np.zeros((1, 1), np.float64))


@pytest.mark.parametrize('extension', [POST, DRIVE, MATERIAL])
def test_reject_unsupported_substages(extension):
    source = CONTACT if extension is MATERIAL else DRIVEN
    sim = Sim(source.replace('<option ', '<option integrator="RK4" '))
    with pytest.raises(plan.UnsupportedPlanError, match='RK4'):
        enable(sim, extension)
