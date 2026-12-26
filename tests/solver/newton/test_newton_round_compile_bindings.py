"""Exercise the full resident Newton round and audit each lowered physical batch."""

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.solver.linesearch.solver_linesearch import reference as lines
from neuron_sim.primitives.support.reference import full_m
from tests.support.chip_probe import resources
from tests.solver.newton.test_newton_gradient_replay import MODEL_XML
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.newton.test_solve_newton_iter import check_step, hessian
from tests.support.solver.newton_iter_inputs import pack
from tests.solver.linesearch.test_solver_linesearch import KEY
from tests.solver.core.test_solver_common import compare
from tests.solver.newton.test_newton_initial_gradient_cases import XML
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_direction_witness import expected_direction, newton_witness
from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice
from tests.solver.linesearch.test_newton_linesearch_budget import problem

POINTS = ('reject', 'friction4', 'humanoid2', 'humanoid3', 'curvature', 'warm129', 'joint')


def _forward(scene, source):
    mujoco.mj_fwdPosition(scene, source)
    mujoco.mj_fwdVelocity(scene, source)
    mujoco.mj_fwdActuation(scene, source)
    mujoco.mj_fwdAcceleration(scene, source)
    source.efc_force.fill(0)
    return source


def _humanoid(metrics, mjref, budget):
    recipe, = (item for item in HUMANOID if item.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    for dtype in (np.float64, np.float32):
        frame, _ = record(recipe, dtype)
        scene, _ = frame.restore()
        if dtype == np.float32:
            scene = mjref.round_model_f32(scene)
        scene.opt.iterations, scene.opt.ls_iterations, scene.opt.tolerance = 1, budget, 1e-8
        source = mujoco.MjData(scene)
        mujoco.mj_setState(scene, source, frame.state.astype(float), INTEGRATION)
        _forward(scene, source)
        model = loader.put_model(scene).cast(dtype)
        data = loader.put_data(scene, [source], model, dtype)
        contacts = mjref.contacts(scene, source)
        replay = None if dtype == np.float64 else [
            metrics.replay32_source(scene, source.geom_xpos, source.geom_xmat, contacts)]
        assembled = run_segment(model, data, 'contact_assemble', device='reference')
        match = metrics.match_contacts(scene, [contacts], loader.get_data(model, assembled), 'contact_assemble',
                                       metrics.Tolerances.load().for_model('humanoid'), np.dtype(dtype).name, dtype,
                                       params=True, pointwise=dtype == np.float64, replay=replay)
        assert source.ncon and all(item.ok for item in match.results), [item.line() for item in match.results]
    reflected = copy.copy(source)
    reflected.qacc_warmstart[:] = 2 * source.qacc_smooth - source.qacc_warmstart
    return scene, [source, reflected]


def _sources(point, metrics, mjref):
    if point.startswith('humanoid'):
        return _humanoid(metrics, mjref, int(point[-1]))
    if point in ('reject', 'friction4'):
        _, scene, first, _, _ = problem(2 if point == 'reject' else 4, equality=False)
        first.efc_force.fill(0)
        second = mujoco.MjData(scene)
        second.qfrc_applied[:] = .125
        return scene, [first, _forward(scene, second)]
    if point == 'curvature':
        scene, source = newton_witness()
        return scene, [source]
    if point == 'warm129':
        scene = mujoco.MjModel.from_xml_string(XML)
        _, frozen, _ = rebuild_newton_initial_choice(np.float64)
        sources = []
        for lane in range(2):
            source = mujoco.MjData(scene)
            source.qfrc_applied[:] = frozen.qfrc_smooth[lane]
            source.qacc_warmstart[:] = frozen.qacc_warmstart[lane]
            sources.append(_forward(scene, source))
        return scene, sources
    assert point == 'joint'
    scene = mujoco.MjModel.from_xml_string(MODEL_XML)
    scene.opt.ls_iterations = 1
    source = mujoco.MjData(scene)
    source.qfrc_applied[:] = [1, -2]
    _forward(scene, source)
    source.efc_D[:] = source.efc_R[:] = 1
    return scene, [source] * 3


def _case(point, reverse, metrics, mjref):
    scene, sources = _sources(point, metrics, mjref)
    scene.opt.iterations = 1
    if point in ('curvature', 'warm129'):
        scene.opt.ls_iterations = 4
    order = np.arange(len(sources))
    if reverse:
        order = order[::-1]
    if point == 'warm129':
        order = np.resize(order, 129)
    sources = [sources[index] for index in order]
    model = loader.put_model(scene).cast(np.float32)
    data = loader.put_data(scene, sources, model, np.float32)
    start = solve_newton.init(model, data)
    if point == 'joint':
        qacc = np.column_stack((-2 - order, 1 + 5 * order)).astype(np.float32)
        base = _solver.init_context(model, data, qacc)
        start = solve_newton._direction(model, data, replace(start, **vars(base)))
    if point == 'warm129':
        _, _, witness = rebuild_newton_initial_choice(np.float64)
        np.testing.assert_array_equal(start.qacc, witness.qacc[order].astype(np.float32))
    if point == 'curvature':
        full, mass = expected_direction(scene, sources[0], start.qacc[0])
        assert np.linalg.norm(full - mass) > 1
    layout = layout_constraint.make_constraint_layout(model)
    sizes = (model.nv, layout.ne, layout.nf, layout.nl, layout.nc)
    humanoid = point.startswith('humanoid')
    if humanoid:
        expected = np.where(order[:, None] == 0, data.qacc_warmstart, data.qacc_smooth)
        np.testing.assert_array_equal(start.qacc, expected)
    if point in POINTS[:4]:
        assert sizes == ((27, 0, 0, 42, 32) if humanoid else (1, 0, 1, 0, 0))
        assert scene.opt.tolerance == 1e-8 and data.nenv == 2
    case = SimpleNamespace(mjm_e=scene, inputs=sources, model='humanoid' if humanoid else '*')
    return case, model, data, start, order


@dataclass(frozen=True)
class Allocation:
    neff: Path
    declared: int
    measured: int

    def check(self):
        from neuron_sim.runtime import conv as _conv

        assert 0 < self.measured <= self.declared <= _conv.CAPACITY, self


def _compile(wrapper, packed, args, folder, batch):
    from nki.compiler import driver
    from nki.framework import compiled as frontend

    folder.mkdir()
    function = wrapper.function
    key = wrapper.build_key
    compile_neff = driver._compile_bir_to_neff
    calls = []
    lanes = np.arange(128) + 128 * batch
    lanes[lanes >= packed.nenv] = 0
    for name, value in zip(wrapper.input_names, args, strict=True):
        expected = getattr(packed, name)[lanes].astype(value.dtype).reshape(value.shape)
        np.testing.assert_array_equal(value, expected, strict=True)

    def observe(graph, options, inputs):
        assert options.enable_simulation and Path(options.artifacts_dir) == folder
        assert tuple(inputs) == tuple(f'arg{index}' for index in range(len(args)))
        for value, expected in zip(inputs.values(), args, strict=True):
            np.testing.assert_array_equal(value, expected, strict=True)
        compiled = compile_neff(graph, options, inputs)
        assert compiled.target == 'trn2' and Path(compiled.neff_path) == folder / 'kernel.neff'
        calls.append(compiled)
        return compiled

    with (patch.object(frontend, 'compile_kernel_to_nir', wraps=frontend.compile_kernel_to_nir) as trace,
          patch.object(driver, '_compile_bir_to_neff', observe), wrapper.compilation(folder)):
        outputs, _, _ = compile_program(wrapper, args, folder)
    compiled, = calls
    trace.assert_called_once()
    assert trace.call_args.args[0].func is function.func
    assert wrapper.function is function and wrapper.build_key == key

    def spec(name):
        array = getattr(packed, name)
        shape = (*array.shape[1:], 1) if array.ndim == 2 else array.shape[1:] or (1, 1)
        return (128, 1, *shape), 'float32' if array.dtype.kind == 'f' else 'int32'

    inputs = tuple((item.name, tuple(item.shape), str(item.dtype)) for item in compiled.input_specs)
    results = tuple((tuple(item.shape), str(item.dtype)) for item in compiled.output_specs)
    assert inputs == tuple((f'arg{index}', *spec(name)) for index, name in enumerate(wrapper.input_names))
    assert results == tuple(map(spec, wrapper.output_names))
    assert results == tuple((item.shape, str(item.dtype)) for item in outputs)
    stats = resources(folder)
    audit = Allocation(Path(compiled.neff_path), wrapper.sbuf_allocated, stats['sbuf_bytes_per_partition'])
    audit.check()
    with pytest.raises(AssertionError):
        replace(audit, declared=audit.measured - 1).check()
    return outputs


def _replay(model, data, start):
    last = np.full(data.nenv, np.nan, np.float32)
    probe = lines._probe

    def observe(evaluate, alpha, active, previous):
        last[active] = alpha[active]
        return probe(evaluate, alpha, active, previous)

    with patch.object(lines, '_probe', observe):
        reference = solve_newton.iteration(model, data, start)
    assert np.isfinite(last).all()
    trial = _solver.init_context(model, data, start.qacc + last[:, None] * start.search)
    return reference, last, trial


def _start_direction(metrics, case, model, data, start):
    table = metrics.Tolerances.load()
    layout = layout_constraint.make_constraint_layout(model)
    for lane, source in enumerate(case.inputs):
        slots = layout_constraint._destinations(case.mjm_e, source, model, layout)
        assert (slots >= 0).all()
        checks = metrics.check_newton_direction(
            case.mjm_e, source, start.qacc[lane], KEY, table, 'kernel', model=case.model,
            search=start.search[lane], grad=start.grad[lane], Mgrad=start.Mgrad[lane], Ma=start.Ma[lane],
            Jaref=start.Jaref[lane, slots], state=start.active[lane, slots])
        for item in checks:
            assert item.ok, (lane, item.line())
    matrix, _ = hessian(model, data, start)
    check_residual(matrix, start.Mgrad[..., None], start.grad[..., None], 'kernel')


def _commit(case, wrapper, model, data, start, actual):
    accepted = replace(start, qacc=actual.qacc, Ma=actual.Ma, Jaref=actual.Jaref)
    replay = _solver.update_constraint(model, data, accepted)
    keys = ('efc_force', 'active', 'qfrc_constraint', 'cost', 'gauss', 'dm', 'u', 'h')
    return compare(case.model, wrapper, actual, replay, data.replace(qacc=actual.qacc), keys=keys)


def _check(metrics, case, wrapper, model, data, start, actual, reference):
    check_step(metrics, case, model, data, start, actual)
    _commit(case, wrapper, model, data, start, actual)
    matrix, _ = hessian(model, data, actual)
    check_residual(matrix, actual.Mgrad[..., None], actual.grad[..., None], 'kernel')
    np.testing.assert_array_equal(actual.search, -actual.Mgrad)
    np.testing.assert_array_equal(actual.alpha == 0, reference.alpha == 0)
    np.testing.assert_array_equal(actual.flags, data.flags)
    for name in ('prev_cost', 'not_spd', 'fri'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name))
    rejected = actual.alpha == 0
    np.testing.assert_array_equal(actual.improvement[rejected], 0)
    for name in ('qacc', 'Ma', 'Jaref', 'active'):
        np.testing.assert_array_equal(getattr(actual, name)[rejected], getattr(start, name)[rejected])
    trace = np.trace(full_m(model, data), axis1=1, axis2=2)
    tolerance = model.opt.tolerance
    delta = actual.improvement / trace
    decrement = (actual.grad * actual.Mgrad).sum(axis=1) * .5 / trace
    done = rejected | ((delta > 0) & (delta < tolerance)) | (decrement < tolerance)
    done |= np.linalg.norm(actual.grad, axis=1) / trace < tolerance
    np.testing.assert_array_equal(actual.done, done & bool(tolerance))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('reverse', 'point'), [(reverse, point) for reverse in (False, True)
                                               for point in (POINTS[::-1] if reverse else POINTS)])
def test_round(reverse, point, tmp_path, monkeypatch):
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    case, model, data, start, order = _case(point, reverse, metrics, mjref)
    wrapper = kernel.build(model, G=1)
    packed = pack(data, start)
    binding = kernel.BINDING
    assert (wrapper.segment, wrapper.G, wrapper.reads, wrapper.writes) == (binding.segment, 1, binding.reads,
                                                                         binding.writes)
    assert wrapper.input_names == tuple(name for name in binding.reads if getattr(packed, name).size)
    assert wrapper.output_names == tuple(name for name in binding.writes if getattr(packed, name).size)
    assert wrapper.sbuf_allocated is None
    reference, last, trial = _replay(model, data, start)
    _start_direction(metrics, case, model, data, start)
    with _testing.simulator_only():
        simulated = wrapper.simulate(packed)
    assert wrapper.sbuf_allocated is None
    batches = iter(range((data.nenv + 127) // 128))

    def lower(*args):
        index = next(batches)
        return _compile(wrapper, packed, args, tmp_path / str(index), index)

    with patch.object(wrapper, 'simulate_batch', lower):
        compiled = wrapper.simulate(packed)
    assert next(batches, None) is None
    for actual in (simulated, compiled):
        _check(metrics, case, wrapper, model, data, start, actual, reference)
        lane = np.flatnonzero(order == 0)[0]
        if point in ('reject', 'humanoid2'):
            assert actual.alpha[lane] == 0 and actual.alpha[1 - lane] > 0
        if point in ('humanoid3', 'friction4'):
            assert actual.alpha[lane] > 0
        if point == 'humanoid2':
            assert np.any(trial.active[lane] != actual.active[lane])
        if point in ('friction4', 'humanoid2', 'reject'):
            assert last[lane] != reference.alpha[lane]
            force = actual.efc_force.copy()
            force[lane] = trial.efc_force[lane]
            assert np.max(abs(force - actual.efc_force)) > .1
            with pytest.raises(AssertionError, match='efc_force'):
                _commit(case, wrapper, model, data, start, actual.replace(efc_force=force))
