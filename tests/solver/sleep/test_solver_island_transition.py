"""Restore global solver outputs across a changing equality bridge."""

import copy
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.solver.sleep.newton_islands import reference as newton_islands
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.solver.sleep.test_newton_islands_reference import DTYPES, TABLE, VALIDATION, _check_partition, c_reference, metrics, mjref


def _model(solver, dtype, reverse):
    chains = [f'''
        <body><joint name="{side}x" axis="1 0 0"/><geom/>
          <body><joint name="{side}y" axis="0 1 0"/><geom/></body>
        </body>''' for side in ('left', 'right')]
    if reverse:
        chains.reverse()
    model = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option solver="{solver}" jacobian="dense" gravity="0 0 0" timestep=".001953125"/>
      <default>
        <joint type="slide"/>
        <geom size=".05" mass="1" contype="0" conaffinity="0"/>
        <equality solref=".125 1" solimp=".5 .5 .001"/>
      </default>
      <worldbody>{''.join(chains)}</worldbody>
      <equality>
        <joint name="bridge" joint1="lefty" joint2="righty"/>
        <joint joint1="righty"/><joint joint1="leftx"/>
        <joint joint1="rightx"/><joint joint1="lefty"/>
      </equality>
    </mujoco>''')
    model = mjref.with_options(model, VALIDATION)
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    if solver == 'CG':
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    return model


def _blocks(source):
    blocks = []
    for group in range(source.nisland):
        first = source.island_idofadr[group]
        dofs = source.map_idof2dof[first:first + source.island_nv[group]].copy()
        start = source.island_iefcadr[group]
        rows = source.map_iefc2efc[start:start + source.island_nefc[group]].copy()
        blocks.append((dofs, rows))
    return blocks


def _rebuild(model, source, blocks):
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, source, mass)
    jac = source.efc_J.reshape(source.nefc, model.nv)
    qacc = source.qacc_smooth.copy()
    force = np.zeros(source.nefc)
    constraint = np.zeros(model.nv)
    for dofs, rows in blocks:
        local = jac[np.ix_(rows, dofs)]
        weighted = local.T * source.efc_D[rows]
        matrix = mass[np.ix_(dofs, dofs)] + weighted @ local
        rhs = source.qfrc_smooth[dofs] + weighted @ source.efc_aref[rows]
        qacc[dofs] = np.linalg.solve(matrix, rhs)
        force[rows] = source.efc_D[rows] * (source.efc_aref[rows] - local @ qacc[dofs])
        constraint[dofs] = local.T @ force[rows]
    return qacc, force, constraint


def _score(model, source, key, dtype, qacc, force, constraint):
    reports = metrics.check_solve(model, source, key, TABLE, np.dtype(dtype).name, qacc=qacc,
                                  efc_force=force, qfrc_constraint=constraint)
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()


def _check(model, source, result, lane, partition, key, count):
    assert source.ncon == 0 and source.nefc == count
    assert np.all(source.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    slots = source.efc_id.copy()
    np.testing.assert_array_equal(slots, np.flatnonzero(source.eq_active))
    np.testing.assert_array_equal(result.efc_active[lane], source.eq_active)
    jac = source.efc_J.reshape(count, model.nv)
    np.testing.assert_array_equal(result.efc_J[lane, slots], jac)
    if partition is not None:
        assert source.nisland == {0: 0, 4: 2, 5: 1}[count]
        _check_partition(partition, lane, slots, source)
        blocks = _blocks(source)
        if count:
            assert sorted(len(dofs) for dofs, rows in blocks) == ([4] if count == 5 else [2, 2])
    else:
        assert source.nisland == 0
        blocks = [(np.arange(model.nv), np.arange(count))] if count else []
    _score(model, source, key, result.dtype, *_rebuild(model, source, blocks))
    _score(model, source, key, result.dtype, result.qacc[lane], result.efc_force[lane, slots],
           result.qfrc_constraint[lane])
    terms = jac * result.efc_force[lane, slots, None]
    error = np.abs(result.qfrc_constraint[lane] - terms.sum(axis=0))
    bound = 16 * np.finfo(result.dtype).eps * (np.abs(terms).sum(axis=0) + 1)
    assert np.all(error <= bound), ('force balance', error, bound)
    assert not result.efc_force[lane, ~source.eq_active].any()
    if count:
        assert np.all(result.efc_force[lane, slots] != 0)
    else:
        np.testing.assert_array_equal(result.qacc[lane], source.qacc_smooth)
        assert not result.qfrc_constraint[lane].any()


def _solve(host, entry, segment):
    selected = []
    local_solve, initialize = newton_islands._solve, solve_cg.init

    def capture(data, start):
        for smooth, active, values in zip(data.qfrc_smooth, data.efc_active, start, strict=True):
            selected.append((tuple(smooth), tuple(np.flatnonzero(active)), tuple(values)))

    def local(model, data, start):
        capture(data, start)
        return local_solve(model, data, start)

    def global_init(model, data):
        context = initialize(model, data)
        capture(data, context.qacc)
        return context

    with patch.object(newton_islands, '_solve', local), patch.object(solve_cg, 'init', global_init):
        with mjref.blocked() as blocked:
            result = launcher.run_segment(host, entry, segment, device='reference')
            advanced = launcher.run_segment(host, result, 'integrate_euler', device='reference')
    assert not blocked
    return result, advanced, selected


def _starts(zero_rounds, sources, frame):
    expected = []
    for lane, source in enumerate(sources):
        initial = copy.copy(source)
        mujoco.mj_fwdConstraint(zero_rounds, initial)
        if frame and lane == len(sources) - 1 and source.nefc:
            np.testing.assert_array_equal(initial.qacc, source.qacc_warmstart)
            assert np.all(initial.qacc != source.qacc_smooth)
        if zero_rounds.opt.solver == mujoco.mjtSolver.mjSOL_CG:
            expected.append((tuple(source.qfrc_smooth), tuple(source.efc_id), tuple(initial.qacc)))
        else:
            for dofs, rows in _blocks(source):
                expected.append((tuple(source.qfrc_smooth[dofs]), tuple(sorted(source.efc_id[rows])),
                                 tuple(initial.qacc[dofs])))
    assert len({record[:2] for record in expected}) == len(expected)
    return expected


def _transition(solver, dtype, nenv, reverse=False, release=False):
    model = _model(solver, dtype, reverse)
    host = loader.put_model(model).cast(dtype)
    zero_rounds = copy.copy(model)
    zero_rounds.opt.iterations = 0
    segment = 'newton_islands' if solver == 'Newton' else 'solve_cg'
    key = f'solve_{solver.lower()}@validation'
    states = [mujoco.MjData(model) for _ in range(nenv)]
    for lane, state in enumerate(states):
        state.qpos[:] = np.array([3, -4, -2, 5]) / 128
        state.qvel[:] = np.array([1, 2, -1, -3]) / 64
        state.qfrc_applied[:] = np.array([1, -2, 3, -4]) * (lane + 1) / 512
        state.eq_active[0] = lane % 3 == 1
        if lane % 3 == 2:
            state.eq_active[:] = False
    previous = None
    for frame in range(3):
        states[-1].eq_active[:] = True
        states[-1].eq_active[0] = frame == 1
        if release and frame == 2:
            states[-1].eq_active[:] = False
        sources = [c_reference(model, state, dtype)[0] for state in states]
        entry = loader.put_data(model, sources, host, dtype)
        if previous is not None:
            np.testing.assert_array_equal(entry.qacc_warmstart, previous.qacc)
            entry = entry.replace(qacc=previous.qacc.copy(), efc_force=previous.efc_force.copy(),
                                  qfrc_constraint=previous.qfrc_constraint.copy())
        result, advanced, selected = _solve(host, entry, segment)
        assert result.qacc.dtype == result.efc_force.dtype == result.qfrc_constraint.dtype == dtype
        partition = newton_islands.decompose(host, entry) if solver == 'Newton' else None
        for lane, source in enumerate(sources):
            count = np.count_nonzero(states[lane].eq_active)
            _check(model, source, result, lane, partition, key, count)
            for field in ('qpos', 'qvel', 'qacc_warmstart'):
                getattr(states[lane], field)[:] = getattr(advanced, field)[lane]
        np.testing.assert_array_equal(advanced.qacc_warmstart, result.qacc, err_msg='global warmstart')
        assert sorted(selected) == sorted(_starts(zero_rounds, sources, frame)), 'local warmstart'
        previous = result


@pytest.mark.parametrize('solver', ['Newton', 'CG'])
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('nenv,reverse,release', [(1, False, False), (7, True, False), (1, True, True),
                                                  (129, False, False)])
def test_transition(solver, dtype, nenv, reverse, release):
    _transition(solver, dtype, nenv, reverse, release)


@pytest.mark.parametrize('fault,message', [('stale', 'solve:qacc'), ('missing', 'solve:qacc'),
                                           ('duplicate', 'force balance'), ('cold', 'local warmstart')])
def test_reject_bad_restore(monkeypatch, fault, message):
    run = newton_islands.run
    previous = None

    def inject(host, entry):
        nonlocal previous
        joined = entry.eq_active[-1, 0]
        if joined and fault == 'stale':
            with patch.object(newton_islands, 'decompose', return_value=previous):
                return run(host, entry)
        if joined and fault == 'cold':
            return run(host, entry.replace(qacc_warmstart=np.zeros_like(entry.qacc_warmstart)))
        result = run(host, entry)
        if joined and fault == 'duplicate':
            result.qfrc_constraint[-1] += entry.efc_J[-1, 0] * result.efc_force[-1, 0]
        if not joined and previous is not None and fault == 'missing':
            result.qacc[-1, 2:] = entry.qacc[-1, 2:]
        previous = newton_islands.decompose(host, entry)
        return result

    monkeypatch.setattr(newton_islands, 'run', inject)
    with pytest.raises(AssertionError, match=message):
        _transition('Newton', np.float32, 1)
