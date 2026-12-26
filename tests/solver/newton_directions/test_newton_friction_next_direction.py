import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton_directions.newton_friction_next_direction.reference import newton_friction_next_direction
from neuron_sim.types import make_data_class
from tests.solver.newton_directions.test_newton_friction_direction import final_bracket
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_chol import _assert_close
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.linesearch.test_solver_linesearch import kernel_candidates, scalar_problem


def witness(start, smooth, accepted, last, monkeypatch):
    problem = scalar_problem([start], [smooth], np.float32, iterations=3)
    lo, hi, alpha, last_alpha = final_bracket(problem, monkeypatch)
    trace, _, _ = observe(problem, monkeypatch)
    assert alpha in [step for _, _, step in trace]
    points = np.array([start + point.alpha.item() for point in kernel_candidates(*problem)], np.float32)
    assert start + alpha == accepted and points[-1] == start + last_alpha == last != accepted
    source = np.flatnonzero(points == accepted)[0]
    acc = np.column_stack((points, np.zeros_like(points)))
    matrix = np.array([[1, .5], [.5, 2]], np.float32)
    forces = np.array([smooth, 3], np.float32)
    jac = np.array([1, 0], np.float32)
    unit = np.ones(1, np.float32)
    expected = newton_friction_next_direction(lo, hi, acc[:1], jac[None], matrix[None], forces[None],
                                              jac[None], 0 * unit, unit, unit)
    fields = dict(source_index=np.int32(source), qacc_records=acc, efc_force_records=-np.clip(points, -1, 1),
                  trial_Jaref=points, M=matrix[np.tril_indices(2)], qfrc_smooth=forces, efc_J=jac,
                  efc_D=unit, efc_frictionloss=unit, direction=np.full(2, np.nan, np.float32))
    return fields, expected[0]


CASES = ((-8, -.5, -.25, -3.75), (-5, 5, 4, .5), (0, .5, .25, .125), (-8, -3, -2, -5))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,cases', [(1, CASES[:1]), (7, CASES[1:2]), (7, CASES[2:]), (129, CASES)],
                         ids=['to-quadratic', 'to-linear', 'same-segment', 'mixed'])
def test_accepted_direction(level, count, cases, monkeypatch, tmp_path):
    from neuron_sim.solver.newton_directions.newton_friction_next_direction import kernel
    from tests.support import kernel_contract_checks as _testing

    samples = [witness(*case, monkeypatch) for case in cases]
    batch = [samples[index % len(samples)] for index in range(count)]
    fields = {name: np.stack([sample[name] for sample, _ in batch]) for name in batch[0][0]}
    expected = np.stack([direction for _, direction in batch])
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    model = loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" frictionloss="1"/><geom size=".1"/><body><joint type="slide"/>
        <geom size=".1"/></body></body></worldbody></mujoco>'''))
    group = (count + 127) // 128
    program = kernel.build(model, group, record_count=fields['trial_Jaref'].shape[1])
    if level == 'nki':
        with _testing.simulator_only():
            actual = program.simulate(packet).direction
    else:
        args, = program.batches(packet)
        result, _, _ = compile_program(program, args, tmp_path)
        assert result.shape == (128, group, model.nv)
        actual = result.reshape(-1, model.nv)[:count]
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    _assert_close(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.newton_directions.newton_friction_next_direction import kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(kernel.BINDING.segment, 'humanoid', group)
