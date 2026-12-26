import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.multi_tendon_wrench import multi_tendon_wrench
from tests.rigid.tendons.test_spatial_tendon_body_force import forward, model_for


def _model():
    return model_for('<spatial name="first"><site site="anchor"/><geom geom="sphere"/><site site="tip"/></spatial>'
                     '<spatial name="second"><site site="anchor"/><site site="next"/></spatial>',
                     '<motor tendon="first"/><motor tendon="second"/>')


def _reference(model, state, loads):
    snapshot = copy.copy(state)
    snapshot.actuator_force[:] = 0
    mujoco.mj_rnePostConstraint(model, snapshot)
    unloaded = snapshot.cfrc_ext.copy()
    snapshot.actuator_force[:] = loads
    mujoco.mj_rnePostConstraint(model, snapshot)
    return snapshot.cfrc_ext - unloaded


def _compare(actual, expected):
    testing.assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=np.float32)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'nenv'), [('shared', 1), ('load', 7), ('point', 129)])
def test_two_tendons(case, nenv, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons import two_tendon_wrenches as _two_tendon_wrenches

    mjm = _model()
    model = put_model(mjm)
    initial = forward(mjm, [7, -5])
    states = [initial] * nenv
    if nenv > 1:
        clear = copy.copy(initial)
        clear.qpos[0] = 3
        mujoco.mj_forward(mjm, clear)
        assert clear.ten_wrapadr[1] != initial.ten_wrapadr[1]
        states[1:-1:2] = [clear] * len(states[1:-1:2])
        changed = states[-1] = copy.copy(initial)
        if case == 'load':
            changed.actuator_force[1] = 0
        else:
            start, count = changed.ten_wrapadr[1], changed.ten_wrapnum[1]
            changed.wrap_xpos.reshape(-1, 3)[start:start + count] += [0, 3, -2]

    fields = [np.stack([getattr(state, name) for state in states]).astype(dtype) for name, dtype in zip(
        ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'actuator_force', 'subtree_com'),
        (np.int32,) * 3 + (np.float32,) * 3, strict=True)]
    numpy_ref = multi_tendon_wrench(model, *fields)
    reference = np.stack([_reference(mjm, state, state.actuator_force) for state in states])
    group = (nenv + 127) // 128
    kernel = _two_tendon_wrenches.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    inputs = [field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, out = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = kernel.simulate_batch(*inputs)
    assert out.shape == (128, group, model.nbody, 6)
    actual = out.reshape(-1, model.nbody, 6)[:nenv]
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref})
    _compare(actual, numpy_ref)
    _compare(actual, reference)

    tip = mjm.body('tip').id
    first = _reference(mjm, initial, [7, 0])
    second = _reference(mjm, initial, [0, -5])
    assert min(np.linalg.norm(first[tip, 3:]), np.linalg.norm(second[tip, 3:])) > 4
    _compare(actual[0], first + second)
    np.testing.assert_allclose(actual[0, tip], (first + second)[tip], atol=1e-5)
    if nenv > 1:
        delta = actual[-1] - actual[0]
        _compare(delta, reference[-1] - reference[0])
        np.testing.assert_array_equal(actual[2:-1:2], np.broadcast_to(actual[0], actual[2:-1:2].shape))
        if case == 'load':
            np.testing.assert_allclose(delta[tip], -second[tip], atol=1e-5)
        else:
            np.testing.assert_allclose(delta[tip, 3:], 0, atol=1e-5)
            np.testing.assert_allclose(delta[tip, :3], np.cross([0, 3, -2], second[tip, 3:]), atol=1e-5)
