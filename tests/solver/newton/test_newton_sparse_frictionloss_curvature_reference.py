# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Check sparse friction curvature against dense C rows and changes in generalized force."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base

DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
TENDON = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
QUADRATIC = int(mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
BRANCHES = {
    'quadratic': (.25, QUADRATIC),
    'negative': (-1.5, int(mujoco.mjtConstraintState.mjCNSTRSTATE_LINEARNEG)),
    'positive': (1.5, int(mujoco.mjtConstraintState.mjCNSTRSTATE_LINEARPOS)),
}


def _frame(layout):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="{layout}" solver="Newton"/>
      <default><geom size=".1" mass="1" pos=".3 0 0" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint/><geom/>
        <body pos=".6 0 0"><joint name="shared" frictionloss="2"/><geom/>
          <body pos=".6 0 0"><joint/><geom/>
            <body pos=".6 0 0"><joint name="tip"/><geom/></body>
          </body></body></body></worldbody>
      <tendon><fixed frictionloss="3"><joint joint="shared" coef="2"/>
        <joint joint="tip" coef="-1"/></fixed></tendon></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[:] = [.3, -.4, .5, -.2]
    source.qvel[:] = [.02, -.01, .03, .01]
    mujoco.mj_forward(mjm, source)
    assert mujoco.mj_isSparse(mjm) == (layout == 'sparse')
    assert source.nefc == source.nf == 2 and set(source.efc_type) == {DOF, TENDON}
    assert np.all(source.efc_D > 0) and np.all(source.efc_frictionloss > 0)
    return mjm, source


def _update(mjm, source, qacc):
    jar = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, jar, qacc)
    jar -= source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, jar, None)
    return source.qfrc_constraint.copy()


@pytest.fixture(params=[np.float32, np.float64])
def friction_trial(request, dof, tendon):
    """Return a sparse trial and an independently updated dense frame at the same acceleration."""
    dtype = request.param
    mjm, source = _frame('sparse')
    dense_model, dense = _frame('dense')
    jac = dense.efc_J.reshape(dense.nefc, dense_model.nv)
    branches = {DOF: BRANCHES[dof], TENDON: BRANCHES[tendon]}
    fractions = np.array([branches[kind][0] for kind in dense.efc_type])
    target = dense.efc_aref + fractions * dense.efc_R * dense.efc_frictionloss
    qacc = np.linalg.lstsq(jac, target, rcond=None)[0].astype(dtype)
    for model, frame in ((mjm, source), (dense_model, dense)):
        _update(model, frame, qacc.astype(np.float64))
        np.testing.assert_array_equal(frame.efc_state, [branches[kind][1] for kind in frame.efc_type])
    model = loader.put_model(mjm).cast(dtype)
    base = mass_base(model, loader.put_data(mjm, [source], model, dtype))[0]
    mass = np.empty_like(base, dtype=np.float64)
    mujoco.mj_fullM(dense_model, dense, mass)
    assert mass[0, 2] != 0
    testing.assert_fields({'M': base}, {'M': mass}, 'crb', dtype=dtype)
    return mjm, source, qacc, base, dense, jac, mass


def _sparse_blocks(source, qacc):
    blocks = {}
    columns = {}
    for row, kind in enumerate(source.efc_type):
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        assert 0 <= start < stop <= source.nJ
        cols = source.efc_J_colind[start:stop]
        values = source.efc_J[start:stop].astype(qacc.dtype)
        assert np.all(np.diff(cols) > 0) and 0 <= cols[0] <= cols[-1] < qacc.size
        assert np.all(values != 0)
        columns[kind] = cols
        jar = values @ qacc[cols] - qacc.dtype.type(source.efc_aref[row])
        weight = source.efc_D[row:row + 1].astype(qacc.dtype)
        loss = source.efc_frictionloss[row:row + 1].astype(qacc.dtype)
        local = friction_curvature(values[None], weight, loss, jar[None])[0]
        assert local.dtype == qacc.dtype
        assert local.any() == (source.efc_state[row] == QUADRATIC)
        block = np.zeros((qacc.size, qacc.size), dtype=qacc.dtype)
        block[np.ix_(cols, cols)] = local
        blocks[kind] = block
    assert len(columns[DOF]) == 1 and columns[DOF][0] in columns[TENDON]
    assert np.any(np.diff(columns[TENDON]) > 1)
    return blocks, columns


@pytest.mark.parametrize('dof', BRANCHES)
@pytest.mark.parametrize('tendon', BRANCHES)
def test_sparse_friction_curvature(friction_trial):
    mjm, source, qacc, base, dense, jac, mass = friction_trial
    blocks, columns = _sparse_blocks(source, qacc)
    curvature = blocks[DOF] + blocks[TENDON]
    expected = mass.copy()
    for row, kind in enumerate(dense.efc_type):
        np.testing.assert_array_equal(source.efc_id[source.efc_type == kind], dense.efc_id[row:row + 1])
        np.testing.assert_array_equal(columns[kind], np.flatnonzero(jac[row]))
        active = dense.efc_state[row] == QUADRATIC
        full = dense.efc_D[row] * np.outer(jac[row], jac[row])
        reference = full if active else np.zeros_like(full)
        expected += reference
        testing.assert_fields({'M': blocks[kind]}, {'M': reference}, 'crb', dtype=qacc.dtype)
        if not active:
            assert not blocks[kind].any()
        elif kind == TENDON:
            assert np.any(np.triu(blocks[kind], 1))
    testing.assert_fields({'M': base + curvature}, {'M': expected}, 'crb', dtype=qacc.dtype)

    states = source.efc_state.copy()
    step = np.min(dense.efc_R * dense.efc_frictionloss) / (8 * np.max(np.abs(jac)))
    for axis in columns[TENDON]:
        offset = np.zeros_like(qacc)
        offset[axis] = step
        lower, upper = qacc - offset, qacc + offset
        before = _update(mjm, source, lower.astype(np.float64))
        np.testing.assert_array_equal(source.efc_state, states)
        after = _update(mjm, source, upper.astype(np.float64))
        np.testing.assert_array_equal(source.efc_state, states)
        if not np.any(states == QUADRATIC):
            np.testing.assert_array_equal(after, before)
        predicted = -curvature @ (upper - lower)
        testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': after - before},
                              'solve_newton@training', dtype=qacc.dtype)
