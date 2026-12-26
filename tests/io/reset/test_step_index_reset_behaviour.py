"""Public batch reset, first assembly and extension history handoff."""

import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout
from neuron_sim.io.reset import step_index_reset
from tests.support import fixtures as testing
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.support.cases.index_reset_step_reference import FIELDS, STATE, XML, _snapshot, index_reset_sequence
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations
from tests.io.reset import test_indexed_reset_step as transactions

SCENE = XML.replace('<option ', '<option iterations="2" ')
FORWARD = ('qacc', 'qacc_smooth', 'qfrc_actuator', 'qfrc_bias', 'qfrc_constraint', 'qfrc_passive',
           'qfrc_smooth', 'qfrc_spring', 'qfrc_damper')
TOLERANCES = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
HISTORY = replace(ADVANCE, state=(*ADVANCE.state, *(
    layout.FieldSpec(name, shape, kind, 'advance', name)
    for name, shape, kind in [('ring', (2, 'nv'), 'real'), ('cursor', (), 'int'), ('length', (), 'int'),
                              ('valid', (2,), 'bool'), ('queue', (2,), 'real'), ('queued_step', (2,), 'int'),
                              ('observation', ('nv',), 'real'), ('source_step', (), 'int')]
)))


def _simulation(nenv, device, dtype=np.float32):
    sim = Sim(SCENE, nenv, device, dtype)
    arrays = {}
    for spec in HISTORY.state:
        shape = (nenv, *layout.field_shapes(spec, sim._model)[0])
        kind = {'real': dtype, 'int': np.int32, 'bool': bool}[spec.kind]
        arrays[spec.name] = (np.arange(np.prod(shape)).reshape(shape) + 1).astype(kind)
    enable(sim, HISTORY, **arrays)
    return sim


def _history(sim, before, ids, advanced):
    actual = read_state(sim)
    for name, expected in before.items():
        expected[ids] = {'queued_step': -1, 'source_step': -1, 'memory': 2}.get(name, 0)
        if advanced and name == 'memory':
            expected += sim.read('qvel')['qvel']
        np.testing.assert_array_equal(actual[name], expected, strict=True, err_msg=name)


def _check(sim, expected, *, replay=False):
    forces = FORWARD if 'qacc' in expected else ()
    actual = sim.read(*FIELDS, *forces)
    for name in ('efc_active', 'time', 'ctrl'):
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    active = expected['efc_active']
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(actual[name][active], expected[name][active], strict=True, err_msg=name)
    dtype = actual['qpos'].dtype
    ratios = []
    for name in (*STATE, *forces):
        segment, field = 'step', name
        if name in forces:
            segment = 'forward'
            if name in ('qfrc_spring', 'qfrc_damper'):
                field = 'qfrc_passive'
        elif replay:
            segment = 'integrate_euler'
        elif name == 'qacc_warmstart':
            segment, field = 'forward', 'qacc'
        testing.assert_fields({field: actual[name]}, {field: expected[name]}, segment, dtype=dtype)
        rule = TOLERANCES[segment]['*'][field]
        bound = rule[dtype.name] * (np.abs(expected[name]) + rule['floor'])
        ratios.append(np.max(np.abs(actual[name] - expected[name]) / bound))
    return float(max(ratios))


def _replay(entry):
    model = mujoco.MjModel.from_xml_string(XML)
    rows = [mujoco.MjData(model) for _ in entry['time']]
    for index, row in enumerate(rows):
        row.time = entry['time'][index]
        for name in ('qpos', 'qvel', 'act', 'qacc_warmstart', 'ctrl'):
            getattr(row, name)[:] = entry[name][index]
        mujoco.mj_step(model, row)
    return {**_snapshot(model, rows), **{name: np.stack([getattr(row, name) for row in rows]) for name in FORWARD}}


def _compiled(tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    compiler = compiled.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

    monkeypatch.setattr(compiler, '_compile_bir_to_neff', observe)
    launches = []

    def launch(kernel, *args):
        folder = tmp_path / f'{len(launches)}_{kernel.segment}'
        folder.mkdir()
        _, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert stats['neff_bytes'] > 0 and 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        launches.append(kernel.segment)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return launches


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['reference', pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_cross_batch_first_step(backend, monkeypatch, tmp_path, record_property):
    from neuron_sim.runtime import conv as _conv
    ids = [128, 0, 127, 128]
    sim = _simulation(129, 'reference' if backend == 'reference' else 'sim')
    frames = list(index_reset_sequence(129, [ids], np.float32))
    running, reset, first = frames[2:5]
    sim._data = sim._data.replace(**{name: running.expected[name].astype(getattr(sim._data, name).dtype)
                                     for name in (*STATE, 'ctrl', 'efc_active')})
    sim._data.efc_id[ids] = -77
    sim._data.efc_type[ids] = -88
    before = read_state(sim)
    if backend != 'reference':
        monkeypatch.setitem(registry._PROVIDED, ('reference', 'indexed_reset_step'), None)
        monkeypatch.setitem(registry._PROVIDED, ('reference', 'slider_advance'), None)
    if backend == 'trn2':
        launches = _compiled(tmp_path, monkeypatch)
    elif backend == 'nki':
        launches = []
        simulate = _conv.Kernel.simulate_batch

        def launch(kernel, *args):
            launches.append(kernel.segment)
            return simulate(kernel, *args)

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    step = Sim.step
    entries = []

    def capture(staged):
        entries.append(staged.read(*STATE, 'ctrl'))
        return step(staged)

    monkeypatch.setattr(Sim, 'step', capture)
    receipt = step_index_reset.reset_and_step(sim, **reset.inputs, **first.inputs)
    entry, = entries
    for name in STATE:
        np.testing.assert_array_equal(entry[name], reset.expected[name].astype(np.float32), err_msg=name)
    np.testing.assert_array_equal(entry['ctrl'], first.inputs['ctrl'])
    independent = _replay({**reset.expected, **first.inputs})
    record_property('independent_ratio', _check(sim, {**independent, **first.expected}))
    record_property('replay_ratio', _check(sim, _replay(entry), replay=True))
    _history(sim, before, ids, True)
    order = np.full(129, -1, np.int64)
    order[[0, 127, 128]] = [1, 2, 3]
    np.testing.assert_array_equal(receipt.request_index, order, strict=True)
    np.testing.assert_array_equal(receipt.selected, order >= 0, strict=True)
    assert first.expected['efc_active'][ids].any(axis=1).all()
    steps = [item['segment'] for item in launcher.last_run()['steps']]
    assert steps.count('constraint_assemble') == 1
    assert steps[-2:] == ['integrate_euler', 'slider_advance']
    if backend != 'reference':
        assert launches[:2] == ['indexed_reset_step'] * 2
        for name in ('indexed_reset_step', 'constraint_assemble', 'integrate_euler', 'slider_advance'):
            assert launches.count(name) == 2


@pytest.mark.parametrize('device,nenv,selections,default,dtype', [
    ('reference', 1, [[0]], False, np.float64),
    ('reference', 7, [[], [5, 1]], True, np.float32),
    ('reference', 131, [[130, 127, 128], [128, 1], [127, 128, 0]], False, np.float32),
    pytest.param('sim', 7, [[0, 3, 5]], False, np.float32, marks=pytest.mark.simulator),
])
def test_continuous_steps(device, nenv, selections, default, dtype, record_property):
    sim = _simulation(nenv, device, dtype)
    independent_ratio = replay_ratio = 0
    previous = None
    for frame in index_reset_sequence(nenv, selections, dtype, default_reset=default):
        history = read_state(sim)
        expected = frame.expected
        if frame.action == 'reset':
            ids = frame.inputs['env_ids']
            before = transactions._snapshot(sim._data)
            receipt = step_index_reset.reset(sim, **frame.inputs)
            selected = np.isin(np.arange(nenv), ids)
            np.testing.assert_array_equal(receipt.selected, selected)
            for name, value in before.items():
                assert getattr(sim._data, name)[~selected].tobytes() == value[~selected].tobytes(), name
            for name in (*STATE, 'ctrl', 'efc_active'):
                np.testing.assert_array_equal(sim.read(name)[name][ids], frame.expected[name][ids], err_msg=name)
            _history(sim, history, ids, False)
        else:
            expected = {**_replay({**previous, **frame.inputs}), **expected}
            sim.write(**frame.inputs)
            replay = _replay(sim.read(*STATE, 'ctrl'))
            sim.step()
            _history(sim, history, [], True)
            replay_ratio = max(replay_ratio, _check(sim, replay, replay=True))
        independent_ratio = max(independent_ratio, _check(sim, expected))
        previous = frame.expected
    record_property('independent_ratio', float(independent_ratio))
    record_property('replay_ratio', float(replay_ratio))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_reset_all_declared_defaults(device):
    sim = _simulation(7, device)
    before = read_state(sim)
    receipt = step_index_reset.reset(sim)
    np.testing.assert_array_equal(receipt.selected, np.ones(7, bool), strict=True)
    np.testing.assert_array_equal(receipt.request_index, np.arange(7), strict=True)
    _history(sim, before, slice(None), False)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_dynamic_requests_and_opt_in(device):
    sim = _simulation(131, device)
    initial = sim._data.replace(time=np.arange(131, dtype=np.float32) + 1)
    before = transactions._snapshot(sim._data)
    for ids in ([130, 127, 130], [128, 0, 127], []):
        poses = np.arange(len(ids) * 3, dtype=np.float32).reshape(-1, 3)
        batch, selected, order = step_index_reset.reset_batch(
            sim._model, sim._data, ids, device=device, initial=initial, qpos=poses, qvel=-poses,
            history_fields=('queued_step', 'ring'))
        expected = np.full(131, -1, np.int64)
        for index, env in enumerate(ids):
            expected[env] = index
        np.testing.assert_array_equal(order, expected)
        np.testing.assert_array_equal(selected, expected >= 0)
        np.testing.assert_array_equal(batch.time[selected], initial.time[selected])
        np.testing.assert_array_equal(batch.qpos[selected], poses[expected[selected]])
        np.testing.assert_array_equal(batch.qvel[selected], -poses[expected[selected]])
        np.testing.assert_array_equal(batch.queued_step[selected], -1)
        np.testing.assert_array_equal(batch.ring[selected], 0)
        np.testing.assert_array_equal(batch.memory, before['memory'])
        transactions._check(sim._data, before)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('request_args,error', [
    ({'env_ids': [0, 129]}, IndexError), ({'env_ids': [128, True]}, ValueError),
    ({'env_ids': [127, 128], 'qvel': np.ones((1, 3), np.float32)}, ValueError),
    ({'env_ids': [128], 'history_fields': ('memory', 'missing')}, ValueError),
    ({'env_ids': [127], 'ctrl': np.zeros((1, 1), np.float32)}, ValueError),
])
def test_atomic_rejection(device, request_args, error):
    sim = _simulation(129, device)
    original = sim._data
    before = transactions._snapshot(original)
    with pytest.raises(error):
        step_index_reset.reset_and_step(sim, **request_args)
    assert sim._data is original
    transactions._check(sim._data, before)


@pytest.mark.simulator
@pytest.mark.parametrize('failure', [pytest.param('second_batch', marks=pytest.mark.simulator), 'advance'])
def test_late_failure(monkeypatch, failure):
    from neuron_sim.runtime import conv as _conv
    sim = _simulation(129, 'sim' if failure == 'second_batch' else 'reference')
    original = sim._data
    before = transactions._snapshot(original)
    if failure == 'second_batch':
        simulate = _conv.Kernel.simulate_batch
        calls = []

        def launch(kernel, *args):
            assert kernel.segment == 'indexed_reset_step'
            calls.append(kernel)
            if len(calls) == 2:
                raise RuntimeError('second_batch')
            return simulate(kernel, *args)

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    else:
        def fail(model, data):
            np.testing.assert_array_equal(data.memory[[0, 128]], 2)
            raise RuntimeError('advance')

        monkeypatch.setattr(ops.locate('slider_advance', 'reference'), 'run', fail)
    with pytest.raises(RuntimeError, match=failure):
        step_index_reset.reset_and_step(sim, [0, 128], ctrl=np.ones((129, 1), np.float32))
    assert sim._data is original
    transactions._check(sim._data, before)
