"""Public Sim integration: only the FEM physical launch changes at level two."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, plan
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime.step_extension import read_state, with_extensions
from neuron_sim.sim import Sim
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core.fem_batch_state import reference as fem_batch_state
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from tests.fem.core.test_fem_step_state import _case
from tests.support import compiled

XML = '''<mujoco><option timestep="0.015625" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''


@pytest.fixture(params=['nki', 'trn2'])
def launches(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.fem.core import fem_step_entry
    from tests.support.kernel_contract_checks import simulator_only

    observed = []
    original = fem_step_entry.StepKernel.simulate_batch
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()

    def launch(program, *ports):
        observed.append(program.segment)
        assert program.G == 1 and 0 < program.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with simulator_only():
                return original(program, *ports)
        folder = tmp_path / str(len(observed))
        folder.mkdir()
        path, outputs = tools['compile_trn2'](program.function, *ports, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        counts = tools['instruction_counts'](folder)
        assert Path(path).stat().st_size and counts['TENSOR_TENSOR'] > 0
        return outputs

    monkeypatch.setattr(fem_step_entry.StepKernel, 'simulate_batch', launch)
    yield observed
    launcher.set_recorder(None)


def _start(mesh, data, history, device='sim'):
    sim = Sim(XML, data.nenv, device)
    sim.write(qvel=np.ones((data.nenv, 1), np.float32))
    step_fem.enable(sim, mesh, data, history=history)
    return sim


def _snapshot(sim):
    return state.FemData(sim._data.nenv, np.float32, **read_state(sim))


def _replay(mesh, before, history):
    if history:
        batch = fem_batch_state.FemBatch(before.nenv, before.dtype, **state.batch_fields(mesh, before))
        return state.batch_outputs(mesh, before, fem_batch_state.step(batch, state.batch_dt(before)))
    return state.elastic_outputs(before, fem_elastic_step(**state.elastic_inputs(mesh, before)))


def _bits(left, right, name):
    assert left.shape == right.shape and left.dtype == right.dtype, name
    assert left.tobytes() == right.tobytes(), name


def _ratio(actual, expected, writes):
    ratios = {}
    for name in writes:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        assert_array_equal(np.isfinite(got), np.isfinite(want))
        finite = np.isfinite(want)
        assert_array_equal(got[~finite], want[~finite])
        reference = want[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
        ratios[name] = float(np.max(abs(got[finite] - reference) / bound, initial=0))
    worst = max(ratios, key=ratios.get)
    return worst, ratios[worst]


def _check(mesh, before, actual, history):
    writes = (state.HISTORY_BINDING if history else state.BINDING).writes
    expected = _replay(mesh, before, history)
    for spec in state.FIELDS:
        name = spec.name
        got, old = getattr(actual, name), getattr(before, name)
        if name not in writes:
            _bits(got, old, name)
        elif name in state.MOTION:
            held = before.fixed | (before.dt == 0)
            _bits(got[held], old[held], name)
        elif state.AXES[name][1] == 'element':
            _bits(got[~before.valid], getattr(expected, name)[~before.valid], name)
    worst, ratio = _ratio(actual, expected, writes)
    assert ratio <= 1, (worst, ratio)
    local = actual.element_force if history else actual.elastic_force + actual.viscous_force
    assert_array_equal(actual.internal_force[:, 1], local[:, 0, 1] + local[:, 1, 3])
    if not history:
        assert_array_equal(actual.reaction[before.fixed], -actual.total_force[before.fixed])
        assert_array_equal(actual.reaction[~before.fixed], 0)


def _advance(sim, launches, history, count=1):
    from neuron_sim.fem.core import fem_step_entry

    item = step_fem.HISTORY if history else step_fem.ELASTIC
    ports = state.HISTORY_BINDING if history else state.BINDING
    kernel = fem_step_entry.HISTORY_BINDING if history else fem_step_entry.BINDING
    schedule = plan.build_plan(sim._model)
    assert [step.extension for step in schedule.steps if step.kind == 'extension'] == [item]
    assert schedule.steps[-1].extension == item
    assert item.phase == 'advance' and item.binding.writes == ports.writes
    start = len(launches)
    sim.step(count)
    records = launcher.last_run()['steps']
    assert [record['segment'] for record in records] == [step.name for step in schedule.steps] * count
    assert records[-1]['executed'] == 'simulator' and records[-1]['sbuf_peak'] > 0
    assert launches[start:] == [kernel.segment] * (count * ((sim._data.nenv + 127) // 128))
    return _snapshot(sim)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['release', 'rest', 'fixed', 'mixed', 'same_material', 'inactive'])
def test_trajectory(launches, case):
    history = case in ('mixed', 'same_material', 'inactive')
    mesh, data = _case(1 if case == 'rest' else 7)
    for name in state.SCRATCH:
        getattr(data, name).fill(71)
    if case == 'rest':
        data.position[:] = mesh.reference
        data.velocity.fill(0)
        data.acceleration.fill(0)
    if case == 'fixed':
        data.fixed[::2] = True
        data.dt[:, 1] = 0
    if case == 'same_material':
        mesh.material_index[:] = 2
        mesh.material_id[:] = mesh.material_key[2]
        data.history[:, 1, 2, 2] = -.125
    if case == 'inactive':
        data.valid.fill(False)
    sim = _start(mesh, data, history)
    numpy_ref = _start(mesh, data, history, 'reference')
    before = _snapshot(sim)
    sim.forward()
    sim.step(0)
    assert not launches
    for name, value in read_state(sim).items():
        _bits(value, getattr(before, name), name)
    steps = {'release': 4, 'mixed': 3, 'same_material': 2}.get(case, 1)
    for index in range(steps):
        if case == 'release' and index == 2:
            load = np.zeros_like(data.acceleration)
            for target in (sim, numpy_ref):
                step_fem.set_acceleration(target, load)
            load.fill(99)
            before = before.replace(acceleration=np.zeros_like(load))
        actual = _advance(sim, launches, history)
        _check(mesh, before, actual, history)
        numpy_ref.step()
        _ratio(actual, _snapshot(numpy_ref), plan.declarations(sim._model)[0].binding.writes)
        for spec in state.MODEL_FIELDS:
            value = getattr(sim._model, spec.name)
            assert not value.flags.writeable
            assert_array_equal(value, getattr(mesh, spec.name))
        if case == 'release':
            assert_array_equal(actual.nodal_mass[0], [2, 3, 2, 3, 1, 1])
            assert_array_equal(actual.nodal_load[0, 1, 2], -6 if index < 2 else 0)
            assert np.any(actual.internal_force[0, 1]) and np.any(actual.position != before.position)
        if case == 'mixed':
            assert np.any(actual.history != before.history)
            assert actual.equivalent_plastic_strain[0, 1] > 0
        if case == 'rest':
            assert_array_equal(actual.internal_force, 0)
            _bits(actual.position, before.position, 'rest')
        before = actual
    rigid = sim.read('time', 'qpos', 'qvel')
    assert_array_equal(rigid['time'], steps / 64)
    assert_array_equal(rigid['qpos'], steps / 64)
    assert_array_equal(rigid['qvel'], 1)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('history', [False, True])
def test_tail_isolation(launches, history):
    mesh, data = _case(129)
    data.valid[-1] = True
    first = _start(mesh, data, history)
    data.position[-1, 5, 0] += .125
    second = _start(mesh, data, history)
    pair = []
    for sim in (first, second):
        before = _snapshot(sim)
        actual = _advance(sim, launches, history)
        _check(mesh, before, actual, history)
        pair.append(actual)
    for name in plan.declarations(first._model)[0].binding.writes:
        left, right = (getattr(frame, name) for frame in pair)
        _bits(left[:-1], right[:-1], name)
        if state.AXES[name][1] == 'element':
            _bits(left[-1, 1], right[-1, 1], name)
        else:
            _bits(left[-1, [0, 2]], right[-1, [0, 2]], name)
    assert np.any(pair[0].internal_force[-1, 1] != pair[1].internal_force[-1, 1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['reference', 'duplicate', 'fixed'])
def test_detect_fault(launches, monkeypatch, fault):
    from neuron_sim.fem.core import fem_step_entry

    mesh, data = _case(1)
    sim = _start(mesh, data, False)
    before = _snapshot(sim)
    original = fem_step_entry.StepKernel.simulate

    def corrupt(program, batch):
        if fault == 'reference':
            batch = batch.replace(position=program.model.reference[None].copy())
        result = original(program, batch)
        if fault == 'duplicate':
            return original(program, result)
        if fault == 'fixed':
            result.position[batch.fixed] += np.float32(1e-8)
        return result

    monkeypatch.setattr(fem_step_entry.StepKernel, 'simulate', corrupt)
    sim.step()
    assert launches
    with pytest.raises(AssertionError, match='position|velocity|piola|force|strain|reaction'):
        _check(mesh, before, _snapshot(sim), False)


@pytest.mark.simulator
@pytest.mark.compiled
def test_atomic_binding_and_multistep(launches):
    mesh, data = _case(7)
    sim = Sim(XML, 7, 'sim')
    base = sim._model
    mesh.reference[1] = mesh.reference[3]
    with pytest.raises(ValueError, match='reference'):
        step_fem.enable(sim, mesh, data)
    assert sim._model is base and not read_state(sim)
    mesh, data = _case(7)
    step_fem.enable(sim, mesh, data)
    with pytest.raises(ValueError, match='already enabled'):
        step_fem.enable(sim, mesh, data, history=True)
    with pytest.raises(ValueError, match='exclusive'):
        with_extensions(sim._model, step_fem.HISTORY)
    other = _start(mesh, data, False)
    mesh.reference.fill(0)
    data.position.fill(3)
    _advance(sim, launches, False, 2)
    for _ in range(2):
        _advance(other, launches, False)
    expected = read_state(other)
    for name, value in read_state(sim).items():
        _bits(value, expected[name], name)
