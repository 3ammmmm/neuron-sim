"""Run the resident plan port bindings, including the actual HBM workspace reuse."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.solver.newton.solve_newton import reference as numpy_ref
from neuron_sim.types import SolverType


def problem(rounds=3, tolerance=1e-8, constrained=True):
    limit = 'range="-1 1"' if constrained else ''
    friction = 1 if constrained else 0
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0" iterations="{rounds}" ls_iterations="4" tolerance="{tolerance}">
        <flag island="disable"/>
      </option>
      <worldbody><body>
        <joint type="slide" axis="1 0 0" {limit} frictionloss="{friction}"/>
        <joint type="slide" axis="0 1 0" {limit}/>
        <geom size=".1" mass="1"/>
      </body></worldbody>
    </mujoco>""")
    return mjm, loader.put_model(mjm).cast(np.float32)


def execute(program, data, level, directory):
    from tests.support import compiled
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    padded, _ = layout.pad(data, 1)
    records = [{} for _ in program.steps]
    for offset in range(0, data.nenv, 128):
        memory = {key: getattr(padded, key)[offset:offset + 128] for key in program.specs if key not in program.slots}
        for step, record in zip(program.steps, records, strict=True):
            kernel = step.kernel
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            args = []
            for key, shape, dtype in zip(kernel.input_names, kernel.shapes, kernel.dtypes, strict=True):
                value = step.inputs[key]
                array = memory[program.slots.get(value, value)]
                args.append(np.ascontiguousarray(array, dtype=dtype).reshape(shape))
            if level == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                path = directory / f'{offset}_{step.path}'
                path.mkdir()
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            for key, result in zip(kernel.output_names, outputs, strict=True):
                value = step.outputs[key]
                spec = program.specs[value]
                assert result.dtype == spec.dtype and result.nbytes == spec.size
                memory[program.slots[value]] = result
                record.setdefault(key, []).append(result.reshape(128, -1))
    return [{key: np.concatenate(parts)[:data.nenv] for key, parts in record.items()} for record in records]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('rounds,tol,count,constrained', [
    (0, 1e-8, 7, True), (1, 1e-8, 1, False), (2, 0., 7, True), (3, 1e-8, 129, True),
])
def test_solve(rounds, tol, count, constrained, level, tmp_path, monkeypatch):
    from neuron_sim.solver.newton import newton_resident_plan as newton
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, model = problem(rounds, tol, constrained)
    sources = [mujoco.MjData(mjm) for _ in range(count)]
    for index, source in enumerate(sources):
        source.qpos[:] = [(0, 0), (0, 1.01), (1.01, 1.01)][index % 3]
        if not constrained:
            source.qfrc_applied[:] = (2, -3)
    sources = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    for source in sources:
        mjref.round_data_f32(source)
    data = loader.put_data(mjm, sources, model, np.float32)
    data.flags[:] = 1 << 28
    data.overflow_count[:] = (1 << 25) + 1
    plan = newton.build(model)
    program = newton.validate(model, plan)
    *states, result = execute(program, data, level, tmp_path)
    key = 'solve_newton@validation' if tol else 'solve_newton@training'
    tols = metrics.Tolerances.load()
    info = layout_constraint.make_constraint_layout(model)
    errors = {}
    for index, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, info)
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[index]))
        force = result['efc_force'][index, slots] if constrained else np.empty(0, np.float32)
        checks = metrics.check_solve(mjm, source, key, tols, 'kernel', qacc=result['qacc'][index],
                                     qfrc_constraint=result['qfrc_constraint'][index], efc_force=force)
        assert len(checks) == 3
        for number, state in enumerate(states):
            direction = metrics.check_newton_direction(
                mjm, source, state['qacc'][index], key, tols, 'kernel', search=state['search'][index],
                grad=state['grad'][index], Mgrad=state['Mgrad'][index], Ma=state['Ma'][index],
                Jaref=state['Jaref'][index, slots] if constrained else None)
            assert len(direction) == 3
            checks.extend(direction)
            if number and not states[number - 1]['done'][index, 0]:
                before = states[number - 1]
                checks.extend(metrics.check_line_update(
                    mjm, source, before['qacc'][index], before['search'][index], state['alpha'][index, 0],
                    qacc=state['qacc'][index], Ma=state['Ma'][index], Ma0=before['Ma'][index],
                    Jaref=state['Jaref'][index, slots] if constrained else None,
                    Jaref0=before['Jaref'][index, slots] if constrained else None))
        for check in checks:
            assert check.ok, (index, check.line())
            errors[check.field] = max(errors.get(check.field, 0.), check.err / check.tol)
    expected = numpy_ref.run(model, data)
    fields = ('qacc', 'qfrc_constraint', 'efc_force') if constrained else ('qacc', 'qfrc_constraint')
    _testing.assert_kernel_fields(key, '*', {name: result[name] for name in fields},
                                  {name: getattr(expected, name) for name in fields})
    missed = (states[-1]['done'][:, 0] == 0) & bool(tol)
    counts = data.overflow_count.copy()
    counts[:, counter_index('solver_not_converged')] += missed
    np.testing.assert_array_equal(result['overflow_count'], counts)
    flags = data.flags | (missed.astype(np.int32) << bit('SOLVER_NOT_CONVERGED'))
    np.testing.assert_array_equal(result['flags'][:, 0], flags)
    if not tol:
        assert not any(state['done'].any() for state in states)
    if rounds == 3:
        assert states[0]['done'][0] and not states[0]['done'][1]
        assert states[1]['done'][1] and not states[1]['done'][2]
        assert states[2]['alpha'][2] != 0
        assert np.any(states[2]['qacc'][2] != states[1]['qacc'][2])
        for previous, current in zip(states[:-1], states[1:], strict=True):
            frozen = previous['done'][:, 0].astype(bool)
            for field in previous.keys() - {'solver_niter'}:
                np.testing.assert_array_equal(current[field][frozen], previous[field][frozen])
        stale, = metrics.check_newton_direction(mjm, sources[2], states[1]['qacc'][2], key, tols, 'kernel',
                                                grad=states[0]['grad'][2])
        assert not stale.ok


@pytest.mark.simulator
@pytest.mark.parametrize('port', ['grad', 'search', 'qacc', 'active', 'done', 'alpha'])
def test_stale_backedge(port):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.solver.newton import newton_resident_plan as newton

    _, model = problem()
    plan = newton.build(model)
    plan.steps[2].inputs[port] = plan.steps[0].outputs[port]
    with pytest.raises(ValueError, match='still live'):
        newton.validate(model, plan)
    plan = replace(plan, workspace={})
    _resident_plan.build(model, plan)
    with pytest.raises(ValueError, match='stale or miswired ' + port):
        newton.validate(model, plan)


@pytest.mark.simulator
def test_invalid_configuration():
    from neuron_sim.solver.newton import newton_resident_plan as newton

    _, model = problem()
    with pytest.raises(ValueError, match='G=1'):
        newton.build(model, 2)
    with pytest.raises(NotImplementedError):
        newton.build(replace(model, opt=replace(model.opt, solver=SolverType.CG)))


@pytest.mark.simulator
def test_cone_ports_and_workspace():
    from neuron_sim.solver.newton import newton_resident_plan as newton

    mjm = testing.model('quadratic_frictionloss')
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mjm.opt.iterations = 3
    model = loader.put_model(mjm).cast(np.float32)
    program = newton.validate(model, newton.build(model))
    initial, first, second, third, final = program.steps
    assert first.kernel is second.kernel is third.kernel
    assert set(program.commits) == set(newton.BINDING.writes)
    assert set(initial.inputs) == set(newton.BINDING.reads)
    for port, width in [('h', 36), ('fri', 6), ('dm', 1), ('u', 6)]:
        shape = program.specs[initial.outputs[port]].shape
        assert shape[0] > 0 and shape[1] == width
        assert second.inputs[port] == first.outputs[port]
        assert program.slots[first.outputs[port]] == program.slots[third.outputs[port]]
        assert program.slots[first.outputs[port]] != program.slots[second.outputs[port]]
    assert final.inputs['fri'] == third.outputs['fri']
