# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Adapted from MuJoCo 4.1.0 engine_forward.c: mj_RungeKutta and mj_step1."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.solver.core.solver_common import reference as _solver
from tests.rigid.integrators.test_rk4_stage_rows import _geometry, _rows
from tests.rigid.integrators.test_rk4_final_state_behaviour import _forward
from tests.rigid.integrators.test_rk4_contact_warmstart_handoff import CASES, assert_handoff, handoff_case


def _first_step(model, initial, cases):
    derivatives = []
    state = initial
    for index in range(4):
        if index:
            state = _rk4_stage_state.run(model, initial, derivatives, stage=index)
        state = _forward(model, state)
        np.testing.assert_array_equal(state.ncon, [case[2][index] for case in cases])
        derivatives.append((state.qvel.copy(), state.qacc.copy(), state.act_dot.copy()))
    final = _rk4_final_state.run(model, initial, derivatives)
    return final.replace(time=state.time, qacc_warmstart=state.qacc.copy()), state


def _check_contacts(mjm, model, rows, refs, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    contacts, replay = [], []
    for ref in refs:
        if dtype == np.float32:
            ref = copy.copy(ref)
            ref.geom_xpos[:] = ref.geom_xpos.astype(dtype)
            ref.geom_xmat[:] = ref.geom_xmat.astype(dtype)
            mujoco.mj_collision(mjm, ref)
        contacts.append(mjref.contacts(mjm, ref))
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, ref.geom_xpos, ref.geom_xmat, contacts[-1]))
    matched = metrics.match_contacts(mjm, contacts, loader.get_data(model, rows), 'contact_assemble',
                                     metrics.Tolerances.load(), np.dtype(dtype).name, dtype, params=True, replay=replay)
    for result in matched.results:
        assert result.ok, result.line()


def _check_rows(mjm, model, rows, refs, initial, dtype):
    from tests.support.mujoco_reference import segments

    layout = layout_constraint.make_constraint_layout(model)
    assert not mujoco.mj_isSparse(mjm)
    names = ('type', 'id', *segments.get('constraint_assemble').row_fields)
    fields = ['efc_' + name for name in names]
    residuals = []
    slots = []
    for lane, ref in enumerate(refs):
        dest = layout_constraint._destinations(mjm, ref, model, layout)
        np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(rows.efc_active[lane]))
        slots.append(dest)
        expected = {name: getattr(ref, name) for name in fields}
        expected['efc_J'] = ref.efc_J.reshape(ref.nefc, mjm.nv)
        testing.assert_fields({name: getattr(rows, name)[lane, dest] for name in fields}, expected,
                              'constraint_assemble', dtype=dtype)
        residuals.append(expected['efc_J'] @ ref.qacc_warmstart - ref.efc_aref)

    def check_residual(warmstart):
        ctx = _solver.init_context(model, rows, warmstart)
        actual = np.concatenate([ctx.Jaref[lane, dest] for lane, dest in enumerate(slots)])
        testing.assert_fields({'Jaref': actual}, {'Jaref': np.concatenate(residuals)}, 'solve_cg@training', dtype=dtype)

    check_residual(rows.qacc_warmstart)
    if any(ref.nefc for ref in refs):
        with pytest.raises(AssertionError, match=r'^Jaref: .* > '):
            check_residual(initial.qacc_warmstart)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cases', [(case,) for case in CASES] + [CASES],
                         ids=['enter', 'recontact', 'separated', 'release', 'contact', 'mixed'])
def test_rk4_contact_next_step_input(monkeypatch, dtype, cases):
    mjm, source, model, initial, stepped = handoff_case(dtype, cases[0])
    sources, refs = [source], [stepped]
    for height, speed, _ in cases[1:]:
        other = copy.copy(source)
        other.qpos[0], other.qvel[0] = dtype(height), dtype(speed)
        sources.append(other)
        refs.extend(testing.staged(mjm, [other], mujoco.mj_step))
    if len(cases) > 1:
        initial = loader.put_data(mjm, sources, model, dtype)
    final, fourth = _first_step(model, initial, cases)
    for ref in refs:
        mujoco.mj_step1(mjm, ref)
        mujoco.mj_fwdActuation(mjm, ref)
        mujoco.mj_fwdAcceleration(mjm, ref)
        assert not ref.warning.number.any()

    def expected(name):
        return np.stack([getattr(ref, name) for ref in refs])

    np.testing.assert_array_equal(final.time, expected('time'))
    fields = ('qpos', 'qvel', 'act')
    testing.assert_fields({name: getattr(final, name) for name in fields},
                          {name: expected(name) for name in fields}, 'integrate_rk4', dtype=dtype)
    geometry = _geometry(model, final)
    testing.assert_fields({'geom_xpos': geometry.geom_xpos, 'geom_xmat': geometry.geom_xmat},
                          {'geom_xpos': expected('geom_xpos'), 'geom_xmat': expected('geom_xmat').reshape(
                              len(refs), mjm.ngeom, 3, 3)}, 'kinematics', dtype=dtype)
    rows = _rows(model, run_segment(model, geometry, 'crb', device='reference'))
    assert_handoff(rows.qacc_warmstart, expected('qacc_warmstart'), dtype)
    _check_contacts(mjm, model, rows, refs, dtype)
    _check_rows(mjm, model, rows, refs, initial, dtype)
    if len(cases) == 1 and cases[0][2] == (0, 1, 1, 0):
        stale = _rows(model, _geometry(model, final.replace(qpos=fourth.qpos)))
        assert stale.ncon[0] == 0 and not stale.efc_active.any()
        assert rows.ncon[0] == stepped.ncon == 1 and stepped.nefc > 0
