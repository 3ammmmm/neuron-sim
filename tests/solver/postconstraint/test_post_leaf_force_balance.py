# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: paired wrench sign test.
"""Replay a fixed motion with zero and opposite leaf loads on both kernel levels."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.solver.postconstraint.test_postconstraint_internal_tree import _run
from tests.runtime.test_postconstraint_applied_wrench import applied_wrench_cases
from tests.rigid.core.test_rne_post_external_sign import _replay


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('direction,nenv', [(0, 1), (1, 7), (-1, 129)], ids=['zero', 'positive', 'negative'])
def test_leaf_force_balance(direction, nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_leaf_force_balance as _post_leaf_force_balance
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = testing.model('pendula')
    model, cases, leaf, _ = applied_wrench_cases(np.float32)
    base = mujoco.MjData(scene)
    base.qpos[:] = cases.qpos[0]
    base.joint('joint9').qvel[:] = .5
    mujoco.mj_fwdPosition(scene, base)
    mujoco.mj_fwdVelocity(scene, base)
    assert base.ncon == base.nefc == 0 and leaf not in model.body_parentid
    base.joint('joint9').qacc[:] = -.25
    mujoco.mj_rnePostConstraint(scene, base)
    states = [copy.copy(base) for _ in range(nenv)]
    force, torque = cases.xfrc_applied[:2, leaf]
    loads = (force, torque, force + torque)
    for lane, state in enumerate(states[1:], start=1):
        state.xfrc_applied[leaf] = direction * loads[(lane - 1) % len(loads)]

    data = loader.put_data(scene, states, model, np.float32)
    numpy_ref = _replay(model, data)['cfrc_int']
    outputs = testing.staged(scene, states, 'mj_rnePostConstraint')
    reference = np.stack([state.cfrc_int for state in outputs])
    external = np.stack([state.cfrc_ext[leaf] for state in outputs])
    if direction:
        assert np.all(external[1] != 0) and np.all(external[2, :3] != 0)
        np.testing.assert_array_equal(external[2, 3:], 0)

    kernel = _post_leaf_force_balance.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    actual = _run(kernel, [getattr(data, name) for name in kernel.reads], compiled, tmp_path / 'compiled')
    _testing.assert_kernel_fields('rne_postconstraint', 'pendula', {'cfrc_int': actual}, {'cfrc_int': numpy_ref})
    bounds = metrics.Tolerances.load().for_model('pendula').lookup('rne_postconstraint', 'cfrc_int', 'float32')
    check = metrics.check_array('cfrc_int', actual, reference, *bounds, np.float32)
    assert check.ok and check.n == reference.size, check.line()

    path = [leaf]
    while path[-1] != 0:
        path.append(model.body_parentid[path[-1]])
    delta = actual - actual[:1]
    expected = np.zeros_like(reference)
    expected[:, path] = -external[:, None]
    testing.assert_fields({'cfrc_int': delta}, {'cfrc_int': expected}, 'rne_postconstraint', 'pendula', np.float32)
    np.testing.assert_array_equal(delta[:, np.isin(np.arange(model.nbody), path, invert=True)], 0)
