"""Execute the resident SSA edges with NKI or compiler-side physical batches."""

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as reference_contacts
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.runtime import loader
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.types import DisableBit, SolverType
from tests.chip.contact.test_broadphase import segment_resources
from tests.solver.sleep.test_newton_islands_reference import _slots
from tests.support import compiled
from tests.support.cases.noslip_step_reference import TABLE, _scene, c_reference, metrics, mjref

if TYPE_CHECKING:
    # Only for the Run.program annotation; the tests import the module where they build a program.
    from neuron_sim.runtime import resident_plan as _resident_plan


@dataclass
class Run:
    base: mujoco.MjModel
    active: mujoco.MjModel
    sources: list
    post_sources: list
    rows: list
    model: object
    program: '_resident_plan.Program'
    entry: object
    accepted: object
    result: object


def _execute(program, entry, launch):
    chunks = {value: [] for value in program.slots}
    for start in range(0, entry.nenv, 128):
        lanes = np.arange(start, start + 128)
        lanes[lanes >= entry.nenv] = 0
        buffers = {name: np.ascontiguousarray(getattr(entry, name)[lanes], dtype=spec.dtype)
                   for name, spec in program.specs.items() if name not in program.slots}
        for step in program.steps:
            args = []
            for port, shape in zip(step.kernel.input_names, step.kernel.shapes, strict=True):
                value = step.inputs[port]
                args.append(buffers[program.slots.get(value, value)].reshape(shape))
            outputs = launch(step.kernel, *args)
            for port, array in zip(step.kernel.output_names, outputs, strict=True):
                value = step.outputs[port]
                spec = program.specs[value]
                assert array.dtype == spec.dtype and array.nbytes == spec.size
                buffers[program.slots[value]] = array
                chunks[value].append(array.reshape(128, *spec.shape))

    def snapshot(mapping):
        return entry.replace(**{name: np.concatenate(chunks[value])[:entry.nenv] for name, value in mapping.items()})

    return snapshot(program.steps[0].outputs), snapshot(program.commits)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=[(1, 1), (7, 0), (129, 2)], ids=['moving', 'disabled', 'mixed'])
def run(backend, request, tmp_path_factory):
    from nki import _config

    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
    from neuron_sim.solver.noslip import noslip_resident
    from tests.support import kernel_contract_checks as _testing

    count, rounds = request.param
    base, initial = _scene('moving', np.float32)
    base.opt.iterations, base.opt.ls_iterations = 3, 4
    model = step_noslip.with_noslip(loader.put_model(base).cast(np.float32), rounds)
    active = copy(base)
    active.opt.noslip_iterations = rounds
    sources, post_sources = [], []
    for lane in range(count):
        state = copy(initial)
        state.time = lane * .002
        if lane % 3 == 1:
            state.qvel *= -1
        if lane % 3 == 2:
            state.qpos[-1] = .03
        mjref.round_data_f32(state)
        sources.append(c_reference(base, state, np.float32)[0])
        post_sources.append(c_reference(active, state, np.float32)[0])
    entry = loader.put_data(base, sources, model, np.float32)
    program = _resident_plan.build(model, noslip_resident.build(model))
    assembly = contact_assemble.build(model)
    if backend == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, *args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if backend == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        folder = tmp_path_factory.mktemp(kernel.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        report = segment_resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    entry = assembly.run(entry, launch)
    rows = []
    for lane, source in enumerate(sources):
        collision = copy(source)
        mujoco.mj_collision(base, collision)
        mujoco.mj_makeConstraint(base, collision)
        assert collision.nefc == source.nefc
        rows.append(_slots(base, collision, entry, lane, 'custom'))
    entry.efc_force.fill(17)
    entry.qacc.fill(23)
    entry.qfrc_constraint.fill(-13)
    accepted, result = _execute(program, entry, launch)
    return Run(base, active, sources, post_sources, rows, model, program, entry, accepted, result)


def _solve(model, source, data, lane, rows):
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, 'kernel',
                                  qacc=data.qacc[lane], efc_force=data.efc_force[lane, rows],
                                  qfrc_constraint=data.qfrc_constraint[lane])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()
    return max(report.err / report.tol for report in reports)


def _compare(actual, expected, names):
    for name in names:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.dtype == want.dtype
        if got.dtype != np.float32:
            np.testing.assert_array_equal(got, want)
            continue
        error = np.abs(got.astype(np.float64) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(want)))
        assert ratio.max() <= 1, name


@pytest.mark.simulator
def test_plan_requires_explicit_activation():
    from neuron_sim.solver.noslip import noslip_resident

    base, _ = _scene('moving', np.float32)
    model = loader.put_model(base).cast(np.float32)
    with pytest.raises(ValueError, match='enable NoSlip'):
        noslip_resident.build(replace(model, opt=replace(model.opt, noslip_iterations=1)))
    for count in (-1, True, 1.5):
        with pytest.raises(ValueError, match='nonnegative integer'):
            noslip_resident.build(replace(model, opt=replace(model.opt, noslip_iterations=count)))
    for options in (replace(model.opt, solver=SolverType.CG),
                    replace(model.opt, disableflags=model.opt.disableflags & ~DisableBit.ISLAND)):
        with pytest.raises(NotImplementedError, match='Newton with islands disabled'):
            noslip_resident.build(replace(model, opt=options))


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', [0, 1])
def test_damped_euler_inputs(rounds):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.solver.noslip import noslip_resident

    base, _ = _scene('moving', np.float32)
    base.dof_damping[:] = .05
    base.opt.iterations, base.opt.ls_iterations = 3, 4
    model = step_noslip.with_noslip(loader.put_model(base).cast(np.float32), rounds)
    program = _resident_plan.build(model, noslip_resident.build(model))
    solve, euler = program.steps[-2:]
    assert solve.path == ('noslip_step' if rounds else 'solve_newton')
    for field in ('qacc', 'qfrc_constraint'):
        assert euler.inputs[field] == program.commits[field] == solve.outputs[field]


def test_newton_accept(run):
    _compare(run.accepted, solve_newton.run(run.model, run.entry), solve_newton.BINDING.writes)
    max(_solve(run.base, source, run.accepted, lane, run.rows[lane])
        for lane, source in enumerate(run.sources))


def test_corrected_exit(run):
    expected = noslip_step.run(run.model, run.accepted)
    _compare(run.result, expected, solve_newton.BINDING.writes)
    max(_solve(run.active, source, run.result, lane, run.rows[lane])
        for lane, source in enumerate(run.post_sources))
    if run.active.opt.noslip_iterations:
        assert not np.array_equal(run.result.efc_force[0, 1:], run.accepted.efc_force[0, 1:])
        with pytest.raises(AssertionError, match='efc_force'):
            _compare(run.accepted, expected, ('efc_force',))
    else:
        for name in solve_newton.BINDING.writes:
            np.testing.assert_array_equal(getattr(run.result, name), getattr(run.accepted, name))


def test_contact_rows(run):
    for lane, rows in enumerate(run.rows):
        if lane % 3 == 2:
            assert not rows.size
            np.testing.assert_array_equal(run.result.efc_force[lane], 0)
            np.testing.assert_array_equal(run.result.qfrc_constraint[lane], 0)
            np.testing.assert_array_equal(run.result.qacc[lane], run.entry.qacc_smooth[lane])
        else:
            assert rows.size == 3
            forces = run.result.efc_force[lane, rows]
            assert forces[0] == run.accepted.efc_force[lane, rows[0]] > 0
            slip = run.entry.efc_J[lane, rows[1:]] @ run.entry.qvel[lane]
            assert forces[1:] @ slip < 0
    if len(run.rows) > 1:
        assert run.result.efc_force[0, 1:] @ run.result.efc_force[1, 1:] < 0
        with pytest.raises(AssertionError):
            _solve(run.active, run.post_sources[2], run.result, 1, run.rows[2])


def test_euler_handoff(run):
    newton, *middle, euler = run.program.steps
    assert [stage.path for stage in middle] == (['noslip_step'] if run.active.opt.noslip_iterations else [])
    if middle:
        for field in noslip_step.BINDING.writes:
            assert middle[0].inputs[field] == newton.outputs[field]
        for field in ('efc_J', 'efc_active', 'efc_D', 'efc_aref', 'efc_frictionloss', 'contact_friction'):
            assert middle[0].inputs[field] == newton.inputs[field] == field
    assert euler.inputs['qacc'] == run.program.commits['qacc'] == run.program.steps[-2].outputs['qacc']
    np.testing.assert_array_equal(run.result.qacc_warmstart, run.result.qacc)
    solved = run.entry.replace(qacc=run.result.qacc, qfrc_constraint=run.result.qfrc_constraint)
    expected = integrate_euler.run(run.model, solved)
    _compare(run.result, expected, euler.outputs)
    if middle:
        with pytest.raises(AssertionError, match='qvel'):
            _compare(run.result, integrate_euler.run(run.model, run.accepted), ('qvel',))
    advanced = []
    for lane, source in enumerate(run.post_sources):
        state = copy(source)
        state.qacc[:] = run.result.qacc[lane]
        state.qfrc_constraint[:] = run.result.qfrc_constraint[lane]
        mujoco.mj_Euler(run.active, state)
        advanced.append(state)
    for name in euler.outputs:
        rule = TABLE.for_model('custom').lookup('integrate_euler', name, 'float32')
        report = metrics.check_array(name, getattr(run.result, name),
                                     np.array([getattr(state, name) for state in advanced]), *rule, np.float32)
        assert report.ok, report.line()


def test_float64_reference(run):
    base, state = _scene('moving', np.float64)
    rounds = run.active.opt.noslip_iterations
    model = step_noslip.with_noslip(loader.put_model(base), rounds)
    source, _ = c_reference(base, state)
    entry = reference_contacts.run(model, loader.put_data(base, [source], model, np.float64))
    rows = _slots(base, source, entry, 0, 'custom')
    active = copy(base)
    active.opt.noslip_iterations = rounds
    post, _ = c_reference(active, state)
    actual = step_noslip.run(model, entry)
    np.testing.assert_array_equal(rows, run.rows[0])
    reports = metrics.check_solve(active, post, 'solve_newton@validation', TABLE, 'float64',
                                  qacc=actual.qacc[0], efc_force=actual.efc_force[0, rows],
                                  qfrc_constraint=actual.qfrc_constraint[0])
    for report in reports:
        assert report.ok, report.line()
