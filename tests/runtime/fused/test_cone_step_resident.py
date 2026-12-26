"""Execute the expanded resident graph with physical NKI or compiled leaf outputs.
"""

from contextlib import nullcontext
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim, prepare
from neuron_sim.solver.core.cone_step.static import BINDING
from neuron_sim.solver.core.cone_step import reference as cone_step
from tests.support.cases.cone_step_reference import TABLE, _source, check_cone_step, cone_trace, metrics, mjref
from tests.solver.core.test_step_friction_cone_behaviour import _batch, _single


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


def _prefix(engine, data):
    for segment in ('kinematics', 'com_pos', 'crb', 'factor_m', 'com_vel', 'passive', 'rne', 'acceleration'):
        data = launcher.run_segment(engine, data, segment, device='sim')
    return data


def _launch(level, leaf, args, folder):
    from neuron_sim.runtime import conv as _conv

    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    if level == 'nki':
        return leaf.simulate_batch(*args)
    from tests.support import compiled

    folder.mkdir(parents=True)
    neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size
    return outputs


def _execute(program, data, level, folder):
    chunks = {key: [] for key in program.commits}
    for start in range(0, data.nenv, 128):
        indices = np.arange(start, start + 128)
        indices[indices >= data.nenv] = start
        storage = {key: np.ascontiguousarray(getattr(data, key)[indices], dtype=spec.dtype)
                   for key, spec in program.specs.items() if key not in program.slots}
        for step in program.steps:
            leaf = step.kernel
            names = leaf.input_names if leaf.input_names is not None else leaf.reads
            args = [storage[program.slots.get(step.inputs[key], step.inputs[key])].reshape(shape)
                    for key, shape in zip(names, leaf.shapes, strict=True)]
            outputs = _launch(level, leaf, args, folder / str(start) / step.path)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            names = leaf.output_names if leaf.output_names is not None else leaf.writes
            for key, array in zip(names, outputs, strict=True):
                value = step.outputs[key]
                spec = program.specs[value]
                assert array.dtype == spec.dtype and array.nbytes == spec.size, key
                storage[program.slots[value]] = array
        for key, version in program.commits.items():
            host = getattr(data, key)
            array = storage[program.slots[version]].reshape(128, *host.shape[1:])
            chunks[key].append(array.astype(host.dtype, copy=False))
    return data.replace(**{key: np.concatenate(parts)[:data.nenv] for key, parts in chunks.items()})


def _run(engine, entry, level, folder, program=None):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.runtime.fused import cone_step_resident
    from tests.support import kernel_contract_checks as _testing

    with mjref.blocked() as blocked:
        data = _prefix(engine, entry)
    assert not blocked
    with mjref.blocked() as blocked, (_testing.simulator_only() if level == 'nki' else nullcontext()):
        if program is None:
            program = _resident_plan.build(engine, cone_step_resident.build(engine))
        result = _execute(program, data, level, folder)
    assert not blocked
    return result


def _owners(engine, data):
    layout = make_constraint_layout(engine)
    for key in ('efc_type', 'efc_id'):
        actual = getattr(data, key)
        np.testing.assert_array_equal(actual, np.broadcast_to(getattr(layout, key), actual.shape), err_msg=key)


def _compare(engine, entry, data, segment='solve_newton@validation'):
    from tests.support import kernel_contract_checks as _testing

    _owners(engine, data)
    assembled = data.replace(qacc_warmstart=entry.qacc_warmstart)
    expected = cone_step.run(engine, assembled)
    keys = ('qacc', 'qfrc_constraint', 'efc_force')
    actual = {key: getattr(data, key) for key in keys}
    reference = {key: getattr(expected, key) for key in keys}
    _testing.assert_kernel_fields(segment, '*', actual, reference)


@pytest.fixture(scope='module')
def trace():
    frames = list(cone_trace(np.float32))
    model = frames[0][0]
    model.opt.iterations, model.opt.ls_iterations = 4, 5
    engine = loader.put_model(model).cast(np.float32)
    return model, engine, [frame[2] for frame in frames]


@pytest.fixture(scope='module')
def replay(level, trace, tmp_path_factory):
    model, engine, entries = trace
    batch = _batch((entries * 10)[:129])
    for key in ('efc_type', 'efc_id', 'contact_cand', 'contact_dim', 'contact_geom'):
        getattr(batch, key).fill(-17)
    for key in ('efc_J', 'efc_D', 'efc_aref', 'efc_force', 'qfrc_constraint', 'qacc', 'contact_friction'):
        getattr(batch, key).fill(np.nan)
    data = _run(engine, batch, level, tmp_path_factory.mktemp('replay'))
    _compare(engine, batch, data)
    samples, ratios = [], []
    for index in range(batch.nenv):
        sample, ratio = check_cone_step(model, engine, _single(batch, index), _single(data, index))
        samples.append(sample)
        ratios.append(ratio)
    return data, samples


@pytest.mark.parametrize('frame,sign', [(0, 1), (2, -1), (4, 1), (128, -1)])
def test_sliding_and_reversal(replay, frame, sign):
    data, samples = replay
    assert data.ncon[frame] == len(samples[frame]) == 2
    velocity, normal, tangent = samples[frame][0, 1]
    np.testing.assert_array_equal(np.sign(velocity[:2]), [sign, -sign])
    assert normal[2] > 0 and np.all(velocity[:2] * tangent[:2] < 0)


def test_partial_release(replay):
    data, samples = replay
    index = next(index for index, sample in enumerate(samples) if set(sample) == {(0, 2)})
    assert 4 < index < samples.index({})
    assert data.efc_active[index].sum() == 3
    assert not data.efc_force[index, ~data.efc_active[index]].any()


def test_airborne(replay):
    data, samples = replay
    index = samples.index({})
    assert not data.efc_active[index].any() and not data.qfrc_constraint[index].any()
    np.testing.assert_array_equal(data.qacc[index], data.qacc_smooth[index])


def test_reentry(replay):
    data, samples = replay
    assert samples.index({}) < 13 and set(samples[13]) == {(0, 1), (0, 2)}
    assert data.efc_active[13].all()
    assert all(normal[2] > 0 and velocity @ tangent < 0 for velocity, normal, tangent in samples[13].values())


def test_partial_reset(level, trace, tmp_path):
    model, engine, entries = trace
    sim = FrictionConeSim(model, 2, dtype=np.float32)
    initial = entries[0]
    sim.reset(qpos=initial.qpos.repeat(2, 0), qvel=initial.qvel.repeat(2, 0))
    sim.step()
    sim.reset([1], qpos=initial.qpos, qvel=initial.qvel)
    entry = sim._data
    assert entry.time[0] > entry.time[1] == 0
    _owners(engine, entry)
    data = _run(engine, entry, level, tmp_path)
    _compare(engine, entry, data)
    for index in range(2):
        check_cone_step(model, engine, _single(entry, index), _single(data, index))


@pytest.mark.parametrize('offset', [0., 1e-10])
def test_capped(level, offset, tmp_path):
    for dtype in (np.float64, np.float32):
        model, _, entry, _ = next(cone_trace(dtype, capped=True, offset=offset))
        model.opt.iterations, model.opt.ls_iterations = 2, 4
        engine = loader.put_model(model).cast(dtype)
        if dtype == np.float64:
            engine, entry = prepare(engine, entry)
            data = launcher.run_plan(engine, entry, device='reference')
        else:
            data = _run(engine, entry, level, tmp_path)
            _compare(engine, entry, data)
        ledger, ratio = check_cone_step(model, engine, entry, data)
        pair, = ledger
        if dtype == np.float64:
            assert pair == (0, 2 if offset else 1)
        else:
            assert pair in {(0, 1), (0, 2)}


def test_cg(level, tmp_path):
    model, _, entry, _ = next(cone_trace(np.float32))
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.iterations, model.opt.ls_iterations, model.opt.tolerance = 1, 3, 0
    engine = loader.put_model(model).cast(np.float32)
    data = _run(engine, entry, level, tmp_path)
    _compare(engine, entry, data, 'solve_cg@training')
    source, mapping = _source(model, entry, data)
    assert len(mapping) == 2
    forces = data.efc_force.reshape(2, 3)[sorted(mapping, key=mapping.get)].ravel()
    reports = metrics.check_solve(model, source, 'solve_cg@training', TABLE, 'float32', qacc=data.qacc[0],
                                  efc_force=forces, qfrc_constraint=data.qfrc_constraint[0])
    assert len(reports) == 3 and all(report.ok for report in reports), [report.line() for report in reports]
    source.qacc[:] = data.qacc[0]
    mujoco.mj_Euler(model, source)
    keys = ('qpos', 'qvel', 'time', 'qacc_warmstart')
    testing.assert_fields({key: getattr(data, key)[0] for key in keys},
                          {key: getattr(source, key) for key in keys}, 'integrate_euler', dtype=np.float32)


def test_version_edges(level, trace):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.runtime.fused import cone_step_resident

    _, engine, _ = trace
    plan = cone_step_resident.build(engine)
    contacts, owners, rows, solve, advance = _resident_plan.build(engine, plan).steps
    assert solve.kernel.segment == BINDING.segment
    for producer in (contacts, owners, rows):
        for key in producer.outputs.keys() & solve.inputs.keys():
            assert solve.inputs[key] == producer.outputs[key]
    assert not any(key.startswith(('efc_', 'contact_')) for key in plan.inputs)
    assert solve.outputs['qacc'] == advance.inputs['qacc'] == plan.outputs['qacc']
    assert solve.inputs['qacc_warmstart'] == 'qacc_warmstart'
    assert plan.outputs['qacc_warmstart'] == advance.outputs['qacc_warmstart']


@pytest.mark.parametrize('solver', ['CG', 'Newton'])
def test_empty_layout(level, solver, tmp_path):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option solver="{solver}" timestep=".0078125" gravity="0 0 -8" iterations="2" ls_iterations="2">
          <flag island="disable"/>
        </option><worldbody><body><joint type="slide" axis="0 0 1"/>
          <geom size=".125" mass="1"/></body></worldbody></mujoco>''')
    model = mjref.round_model_f32(model)
    engine = loader.put_model(model).cast(np.float32)
    entry = loader.make_data(engine, 7, np.float32)
    entry.qfrc_applied[:, 0] = np.arange(7)
    entry.qfrc_constraint.fill(11)
    entry.qacc.fill(13)
    data = _run(engine, entry, level, tmp_path)
    assert data.efc_force.shape == (7, 0)
    np.testing.assert_array_equal(data.qfrc_constraint, 0)
    expected = entry.qfrc_applied - 8
    np.testing.assert_array_equal(data.qacc, expected)
    np.testing.assert_array_equal(data.qacc_warmstart, expected)
    np.testing.assert_array_equal(data.qvel, expected / 128)
    np.testing.assert_array_equal(data.qpos, expected / 16384)
    np.testing.assert_array_equal(data.time, 1 / 128)


@pytest.mark.simulator
def test_nki_cg_history(tmp_path):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.runtime.fused import cone_step_resident

    model, _, entry, _ = next(cone_trace(np.float32))
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.iterations, model.opt.ls_iterations = 4, 5
    engine = loader.put_model(model).cast(np.float32)
    program = _resident_plan.build(engine, cone_step_resident.build(engine))
    rounds = [step for step in program.steps if step.path.startswith('round_')]
    assert len(rounds) == 4
    for previous, following in pairwise(rounds):
        assert following.inputs['entry_active'] == previous.outputs['next_active']
        for key in ('gradold', 'Mgradold', 'searchold', 'qacc', 'efc_force'):
            assert following.inputs[key] == previous.outputs[key]
    assert program.slots[rounds[0].outputs['grad']] == program.slots[rounds[2].outputs['grad']]
    data = _run(engine, entry, 'nki', tmp_path, program)
    _compare(engine, entry, data, 'solve_cg@validation')
    source, mapping = _source(model, entry, data)
    forces = data.efc_force.reshape(2, 3)[sorted(mapping, key=mapping.get)].ravel()
    reports = metrics.check_solve(model, source, 'solve_cg@validation', TABLE, 'float32', qacc=data.qacc[0],
                                  efc_force=forces, qfrc_constraint=data.qfrc_constraint[0])
    assert len(reports) == 3 and all(report.ok for report in reports), [report.line() for report in reports]


@pytest.mark.simulator
@pytest.mark.parametrize('stage,port,wrong', [('cone_step', 'efc_id', 'efc_type'),
                                             ('cone_step', 'contact_dim', 'contact_cand'),
                                             ('advance', 'qacc', 'qacc_warmstart')])
def test_nki_bad_edge(trace, tmp_path, stage, port, wrong):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.runtime.fused import cone_step_resident

    model, engine, entries = trace
    plan = cone_step_resident.build(engine)
    steps = list(plan.steps)
    index = next(index for index, step in enumerate(steps) if step.name == stage)
    step = steps[index]
    source = wrong if wrong in plan.inputs else plan.outputs[wrong]
    steps[index] = replace(step, inputs={**step.inputs, port: source})
    broken = _resident_plan.build(engine, replace(plan, steps=tuple(steps)))
    data = _run(engine, entries[0], 'nki', tmp_path, broken)
    with pytest.raises(AssertionError):
        check_cone_step(model, engine, entries[0], data)
