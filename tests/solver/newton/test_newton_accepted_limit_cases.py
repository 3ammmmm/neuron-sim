"""Adopted limit states, with the chronological record table resident on device."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as search
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.linesearch.test_solver_linesearch import kernel_candidates


def limit_trace(start, smooth, monkeypatch):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" gravity="0 0 0" ls_iterations="4"/>
      <worldbody><body><joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"/>
      <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[0] = 1.125
    mujoco.mj_forward(mjm, source)
    boundary = -source.efc_aref.item()
    source.qfrc_applied[:] = boundary + smooth
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    row, = np.flatnonzero(data.efc_active[0])
    qacc = np.full_like(data.qacc, boundary + start)
    ctx = replace(init_context(model, data, qacc), search=np.ones_like(qacc))
    trace, alpha, _ = observe((model, data, ctx), monkeypatch)
    assert alpha in [step for _, _, step in trace]
    points = kernel_candidates(model, data, ctx)
    steps = np.array([point.alpha.item() for point in points], np.float32)
    jac = source.efc_J.item()
    mass = source.M.item()
    residuals = jac * (qacc.item() + steps) - source.efc_aref.item()
    fields = ([point.cost.item() for point in points], [point.deriv_0.item() for point in points],
              len(points), residuals, data.efc_active[0, row], source.efc_D.item(), jac)

    endpoint = np.array([boundary + smooth / (2 if smooth > 0 else 1)])
    assert qacc.item() + alpha == endpoint.item() and alpha != steps[-1]
    jar = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, jar, endpoint)
    jar -= source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, jar, None)
    active = source.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    action = mass + jac**2 * source.efc_D.item() * active
    refreshed, _, _ = search.linesearch_result(model, data, ctx)
    assert refreshed.Jaref[0, row] == jar.item() and refreshed.active[0, row] == active
    assert _curvature(model, data, refreshed).item() == action
    return model, fields, (jar.item(), active, action), np.flatnonzero(steps == alpha)[0]


def launch(kernel, values, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    args = tuple(np.ascontiguousarray(value, dtype).reshape(shape) for value, dtype, shape in
                 zip(values, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    result, _, counts = compile_program(kernel, args, tmp_path)
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_adopted_limit_states(count, level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import newton_accepted_limit as accepted

    cases = [limit_trace(start, smooth, monkeypatch) for start, smooth in ((-16, 4), (16, -4), (-16, -4))]
    assert len({index for _, _, _, index in cases}) == 3
    for _, fields, (_, active, _), _ in cases[:2]:
        assert (fields[3][-1] < 0) != active
    model, first, _, _ = cases[0]
    group = (count + 127) // 128
    kernel = accepted.build(model, group, records=first[2])
    lanes = (np.arange(128 * group) % count) % len(cases)
    values = [np.asarray(column)[lanes] for column in zip(*(case[1] for case in cases), strict=True)]
    residual, state, matrix = launch(kernel, values, level, tmp_path)
    expected = np.array([case[2] for case in cases])[lanes[:count]]
    action = 1 + matrix.ravel()[:count]
    testing.assert_fields({'qfrc_smooth': action}, {'qfrc_smooth': expected[:, 2]}, 'acceleration', dtype=np.float32)
    np.testing.assert_array_equal(residual.ravel()[:count], expected[:, 0])
    np.testing.assert_array_equal(state.ravel()[:count], expected[:, 1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_runtime_prefix_and_row(level, tmp_path):
    from neuron_sim.solver.newton import newton_accepted_limit as accepted

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide"/>'
                             '<joint/><geom size=".1"/></body></worldbody></mujoco>'))
    kernel = accepted.build(model, records=3)
    lanes = np.arange(128) % 4
    values = (np.tile([0, -1, -3], (128, 1)), np.tile([-2, -1, 0], (128, 1)), np.array([2, 3, 2, 0])[lanes],
              np.tile([0, -2, 1], (128, 1)), np.array([1, 1, 0, 1])[lanes], np.full(128, 3),
              np.tile([2, -1], (128, 1)))
    residual, active, matrix = launch(kernel, values, level, tmp_path)
    np.testing.assert_array_equal(residual.ravel(), np.array([-2, 1, -2, 0])[lanes])
    np.testing.assert_array_equal(active.ravel(), lanes == 0)
    np.testing.assert_array_equal(matrix.reshape(-1, 2, 2), (lanes == 0)[:, None, None] * [[12, -6], [-6, 3]])


@pytest.mark.simulator
def test_resident_ownership():
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_accepted_limit as accepted

    cx = _conv.Context(2)
    tables = [cx.temp(8, 1) for _ in range(3)]
    count, valid, diagonal, jac = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, 3)
    initial = cx.live
    costs, slopes, residuals = (table.rows(2, 5) for table in tables)
    outputs = accepted.emit(cx, costs, slopes, count, residuals, valid, diagonal, jac)
    assert [tile.shape for tile in outputs] == [(1, 1), (1, 1), (3, 3)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == initial and cx.instructions['DMA'] == 0
    assert all(tile.slot not in cx.free for tile in (*tables, count, valid, diagonal, jac))


@pytest.mark.simulator
def test_capacity():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_accepted_limit as accepted

    peaks = [_testing.check_capacity(accepted.BINDING.segment, 'arm', group) for group in (1, 2, 4)]
    assert peaks == [group * peaks[0] for group in (1, 2, 4)]
