"""Share mass, smooth inputs and current rows; carry only qacc via qacc_warmstart.

CG's old gradient, preconditioned gradient and search, and Newton's active
curvature and factorization belong to one solve, even on a switch back.
"""

import copy
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton

XML = """<mujoco>
  <option solver="{solver}" gravity="0 0 0" jacobian="dense" iterations="8" tolerance="0">
    <flag island="disable" warmstart="{warmstart}"/>
  </option>
  <default><joint type="slide" range="-.25 .25" solreflimit=".0625 1"/></default>
  <worldbody><body>
    <joint axis="1 0 0" solimplimit=".5 .5 .001"/>
    <joint axis="0 1 0" solimplimit=".75 .75 .001"/>
    <geom size=".1" mass="1" contype="0" conaffinity="0"/>
  </body></worldbody>
</mujoco>"""

POSITIONS = np.array([[.3125, -.28125], [0, 0], [-.3125, 0], [0, .3125], [.28125, .3125]])
SOLVERS = {'CG': solve_cg, 'Newton': solve_newton}


def _source(mjm, position, lane, warmstart, dtype):
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = (lane + 1, -2 - lane)
    if warmstart is None:
        seed = copy.copy(source)
        seed.qpos[:] = position * .9375
        mujoco.mj_forward(mjm, seed)
        warmstart = seed.qacc.astype(dtype)
    source.qpos[:] = position
    source.qacc_warmstart[:] = warmstart
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    if dtype == np.float32:
        from tests.support.mujoco_reference import mjref
        mjref.round_data_f32(source)
    return source


def _first(mjm, source):
    probe = copy.copy(source)
    model = copy.copy(mjm)
    model.opt.iterations = 0
    mujoco.mj_fwdConstraint(model, probe)
    return probe.qacc


def _switch(previous, fresh, indices, binding, changing):
    """Leave stale exits in place, but refresh the physical inputs when rows change."""
    values = {field: previous_value[indices] for field, previous_value in vars(previous).items()
              if isinstance(previous_value, np.ndarray)}
    if changing:
        values.update({field: getattr(fresh, field) for field in binding.reads})
    values['qacc_warmstart'] = values['qacc'].copy()
    data = previous.replace(**values)
    for field in binding.reads:
        np.testing.assert_array_equal(getattr(data, field), getattr(fresh, field), err_msg=field)
    return data


def _require(results):
    assert len(results) == 3 and all(result.ok for result in results), [result.line() for result in results]


def _direction(metrics, mjm, source, start, key, table, search, grad, mgrad):
    level = start.dtype.name
    if mjm.opt.solver == mujoco.mjtSolver.mjSOL_CG:
        return metrics.check_cg_direction(mjm, source, start, None, None, None, 0., key, table, level,
                                          search=search, grad=grad, Mgrad=mgrad)
    return metrics.check_newton_direction(mjm, source, start, key, table, level,
                                          search=search, grad=grad, Mgrad=mgrad)


@pytest.mark.parametrize('first,other', [('CG', 'Newton'), ('Newton', 'CG')])
@pytest.mark.parametrize('warm', [False, True], ids=['cold', 'warm'])
@pytest.mark.parametrize('changing', [False, True], ids=['fixed', 'changing'])
@pytest.mark.parametrize('shuffle', [False, True], ids=['ordered', 'permuted'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_switch_history(first, other, warm, changing, shuffle, dtype, monkeypatch):
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    level = np.dtype(dtype).name
    models = {}
    previous = None
    history = None
    warmstarts = [None] * len(POSITIONS)
    order = np.arange(len(POSITIONS))
    for step, name in enumerate((first, other, first)):
        solver = SOLVERS[name]
        key = f'{solver.BINDING.segment}@training'
        mjm = mujoco.MjModel.from_xml_string(XML.format(solver=name, warmstart='enable' if warm else 'disable'))
        if name not in models:
            models[name] = loader.put_model(mjm).cast(dtype)
        model = models[name]
        layout = layout_constraint.make_constraint_layout(model)
        indices = np.roll(np.arange(len(order)), step) if shuffle else np.arange(len(order))
        order = order[indices]
        positions = np.roll(POSITIONS, step if changing else 0, axis=0)
        sources = [_source(mjm, positions[env], env, warmstarts[env], dtype) for env in order]
        fresh = loader.put_data(mjm, sources, model, dtype)
        data = fresh if previous is None else _switch(previous, fresh, indices, solver.BINDING, changing)
        with patch.object(solver, 'linesearch_result', wraps=solver.linesearch_result) as calls:
            output = solver.run(model, data)
        ctx = calls.call_args_list[0].args[2]
        assert ctx.search.dtype == dtype
        assert {source.nefc for source in sources} == {0, 1, 2}
        choices = set()
        for lane, source in enumerate(sources):
            start = _first(mjm, source).astype(dtype)
            np.testing.assert_array_equal(ctx.qacc[lane], start)
            if not warm or not source.nefc:
                np.testing.assert_array_equal(start, data.qacc_smooth[lane])
            elif not changing or not step:
                np.testing.assert_array_equal(start, data.qacc_warmstart[lane])
                assert np.any(start != data.qacc_smooth[lane])
            elif np.any(source.qacc_warmstart != source.qacc_smooth):
                choices.add(np.array_equal(start, source.qacc_warmstart))
            args = metrics, mjm, source, start, key, table
            _require(_direction(*args, ctx.search[lane], ctx.grad[lane], ctx.Mgrad[lane]))
            if step and not warm and not changing and source.nefc == 2:
                stale = history.search[indices[lane]]
                wrong = _direction(*args, stale, ctx.grad[lane], ctx.Mgrad[lane])
                assert [result.field for result in wrong if not result.ok] == [f'{name.lower()}:search']
            slots = layout_constraint._destinations(mjm, source, model, layout)
            np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[lane]))
            _require(metrics.check_solve(mjm, source, key, table, level, qacc=output.qacc[lane],
                                         qfrc_constraint=output.qfrc_constraint[lane],
                                         efc_force=output.efc_force[lane, slots]))
        if step and warm and changing:
            assert choices == {False, True}
        warmstarts = output.qacc[np.argsort(order)]
        previous, history = output, ctx
