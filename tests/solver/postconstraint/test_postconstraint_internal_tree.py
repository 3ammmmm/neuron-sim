# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: paired leaf-load fixture.
"""Internal body wrenches of a loaded tree checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from neuron_sim.runtime import loader
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.solver.postconstraint.test_postconstraint_leaf_external_force import _TREE
from tests.support import fixtures as testing


def _inputs(scene, model, states):
    def batch(name):
        return np.stack([getattr(state, name) for state in states], dtype=np.float32)

    cacc = postconstraint_dof_acc(model, batch('cdof'), batch('cdof_dot'), batch('qvel'), batch('qacc'))
    cacc[:, 0, 3:] = -model.opt.gravity
    for body in range(1, model.nbody):
        cacc[:, body] += cacc[:, model.body_parentid[body]]
    force, torque = np.split(batch('xfrc_applied'), 2, axis=-1)
    arm = batch('xipos') - batch('subtree_com')[:, model.body_rootid]
    external = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    reference = np.stack([out.cfrc_int for out in testing.staged(scene, states, 'mj_rnePostConstraint')])
    return (batch('cinert'), batch('cvel'), cacc, external), reference


def _run(kernel, inputs, compiled, artifacts):
    import nki

    from tests.support import kernel_contract_checks as _testing

    lanes = np.arange(128 * kernel.G)
    lanes[lanes >= len(inputs[0])] = 0
    args = [field[lanes].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        artifacts.mkdir()
        neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*args)
    assert output.shape == args[-1].shape
    return output.reshape(-1, *output.shape[2:])[:len(inputs[0])]


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,load', [(1, (3, -2, 5, 0, 0, 0)), (7, (0, 0, 0, -4, 2, 3)),
                                      (129, (1, 3, -2, 4, -1, 2)), (7, (0,) * 6)],
                         ids=['force', 'torque', 'combined', 'replay'])
def test_internal_tree(nenv, load, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_internal_tree as _postconstraint_internal_tree
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = mujoco.MjModel.from_xml_string(_TREE)
    model = loader.put_model(scene).cast(np.float32)
    tip, fork, root, sibling = (scene.body(name).id for name in ('tip', 'fork', 'root', 'sibling'))
    state = mujoco.MjData(scene)
    state.qpos[:] = (.25, -.5, .75, -.25)
    state.qvel[:] = (-.125, .25, -.375, .5)
    state.xfrc_applied[sibling] = (0, 1, 2, 3, 0, 0)
    mujoco.mj_fwdPosition(scene, state)
    mujoco.mj_fwdVelocity(scene, state)
    assert state.ncon == state.nefc == 0
    state.qacc[:] = (.5, -.25, .125, -.375)

    kernel = _postconstraint_internal_tree.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    bounds = metrics.Tolerances.load().for_model('leaf_load').lookup('rne_postconstraint', 'cfrc_int', 'float32')
    actual_pair, references = [], []
    for step in ('baseline', 'perturbed'):
        states = testing.staged(scene, [state] * nenv)
        if step == 'perturbed':
            for lane, source in enumerate(states):
                source.xfrc_applied[tip] = np.asarray(load) * (-1 if lane % 2 else 1) * (1 + lane / 128)
        inputs, reference = _inputs(scene, model, states)
        numpy_ref = postconstraint_force_scan(model, postconstraint_body_wrench(*inputs))
        actual = _run(kernel, inputs, compiled, tmp_path / step)
        actual_pair.append(actual)
        references.append(reference)
        got = {'cfrc_int': actual}
        _testing.assert_kernel_fields('rne_postconstraint', 'leaf_load', got, {'cfrc_int': numpy_ref})
        testing.assert_fields(got, {'cfrc_int': reference}, 'rne_postconstraint', 'leaf_load', np.float32)
        checked = metrics.check_array('cfrc_int', actual, reference, *bounds, np.float32)
        assert checked.ok and checked.n == reference.size, checked.line()

    delta = actual_pair[1] - actual_pair[0]
    np.testing.assert_array_equal(delta[:, sibling], 0)
    if any(load):
        path = [tip, fork, root, 0]
        expected_delta = (references[1] - references[0])[:, path]
        assert np.all(np.any(expected_delta != 0, axis=-1))
        np.testing.assert_array_equal(np.sign(delta[:, path]), np.sign(expected_delta))
    else:
        np.testing.assert_array_equal(*actual_pair)
