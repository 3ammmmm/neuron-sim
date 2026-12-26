# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched user wrench.
"""Single-solve snapshots, extended with independent source perturbations."""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.rigid.tendons.test_spatial_tendon_body_force import MOTOR, PAIR, model_for


@pytest.fixture(scope='module')
def snapshots():
    from neuron_sim.solver.postconstraint import tendon_user_body_wrench as _tendon_user_body_wrench

    mjm = model_for(PAIR, MOTOR)
    tip, guide = (mjm.body(name).id for name in ('tip', 'guide'))
    solved = mujoco.MjData(mjm)
    solved.ctrl[:] = 512
    solved.xfrc_applied[tip] = (-512, 48, -26, 13, -7, 5)
    mujoco.mj_forward(mjm, solved)
    assert solved.ncon == solved.nefc == 0
    states = [copy.copy(solved) for _ in range(7)]
    for env in (0, 2):
        states[env].actuator_force[:] = 0
    for env in (0, 1):
        states[env].xfrc_applied[:] = 0
    for state in states[4:6]:
        start, count = state.ten_wrapadr[0], state.ten_wrapnum[0]
        state.wrap_xpos.reshape(-1, 3)[start:start + count] += [0, 1, .5]
    states[5].xfrc_applied[tip] *= -.5
    states[6].xfrc_applied[[guide, tip]] = states[6].xfrc_applied[[tip, guide]]

    model = put_model(mjm)
    fields = {}
    for name in _tendon_user_body_wrench.BINDING.reads:
        source = 'actuator_force' if name == 'ten_frc' else name
        values = np.stack([getattr(state, source) for state in states])
        fields[name] = values.astype(np.float32) if values.dtype.kind == 'f' else values
    numpy_ref = spatial_tendon_body_force(model, **{key: fields[key] for key in
                                     ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'ten_frc', 'subtree_com')})
    applied = fields['xfrc_applied'][:, 1:]
    arm = fields['xipos'][:, 1:] - fields['subtree_com'][:, model.body_rootid[1:]]
    numpy_ref[:, 1:, :3] += applied[:, :, 3:] + np.cross(arm, applied[:, :, :3])
    numpy_ref[:, 1:, 3:] += applied[:, :, :3]
    answers = testing.staged(mjm, states, 'mj_rnePostConstraint')
    reference = np.stack([answer.cfrc_ext for answer in answers])
    assert np.any(reference[1, tip, :3]) and np.any(reference[2, tip, :3])
    assert np.any(reference[4, tip, :3] != reference[3, tip, :3])
    assert np.any(reference[5, tip, 3:] != reference[4, tip, 3:])
    assert np.any(reference[6, guide, 3:])
    return model, fields, numpy_ref, reference, tip, guide


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_body_wrench(snapshots, nenv, compiled, tmp_path, monkeypatch, record_property):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import tendon_user_body_wrench as _tendon_user_body_wrench
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, fields, numpy_ref, reference, tip, guide = snapshots
    group = (nenv + 127) // 128
    cases = (np.arange(nenv) + 3) % len(reference)
    lanes = cases[np.arange(128 * group) % nenv]
    kernel = _tendon_user_body_wrench.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args = [fields[name][lanes].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True)]
    if compiled:
        compiler = compiled_support.fresh()
        neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    record_property('max_abs_reference', float(np.max(np.abs(actual - numpy_ref[cases]))))
    record_property('max_abs_mujoco', float(np.max(np.abs(actual - reference[cases]))))
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref[cases]})
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    result = metrics.check_array('cfrc_ext', actual, reference[cases], *bounds, np.float32)
    assert result.ok and result.n == actual.size, result.line()
    if nenv >= len(reference):
        both, moved, changed, split, zero, tendon, user = actual[:7]
        np.testing.assert_array_equal(zero, 0)
        np.testing.assert_array_equal(both, tendon + user)
        np.testing.assert_array_equal(split[tip], tendon[tip])
        np.testing.assert_array_equal(split[guide, 3:], user[tip, 3:])
        for source, answer in ((tendon, reference[1]), (user, reference[2])):
            assert np.dot(source[tip, :3], answer[tip, :3]) > 0
        for before, after, ref_before, ref_after, columns in (
            (both, moved, 3, 4, slice(0, 3)), (moved, changed, 4, 5, slice(3, 6)),
        ):
            delta = (after - before)[tip, columns]
            assert np.dot(delta, (reference[ref_after] - reference[ref_before])[tip, columns]) > 0
