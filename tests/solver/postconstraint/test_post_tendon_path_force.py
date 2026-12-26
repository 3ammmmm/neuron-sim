"""Spatial tendon path wrenches checked against the reference and MuJoCo C, simulated and compiled.
"""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.rigid.tendons.test_spatial_tendon_body_force import MOTOR, PAIR, forward, model_for


def _cases(case):
    if case == 'wrap':
        branch = ('<spatial name="first"><site site="anchor"/><geom geom="sphere"/><site site="tip"/>'
                  '<pulley divisor="3"/><site site="anchor"/><site site="tip"/><site site="next"/>'
                  '<site site="anchor"/></spatial>')
        model = model_for(branch + PAIR, '<motor tendon="first"/>' + MOTOR)
        wrapped = forward(model, [4, -1])
        clear = copy.copy(wrapped)
        clear.qpos[0] = 3
        mujoco.mj_forward(model, clear)
        assert clear.ten_wrapadr[1] != wrapped.ten_wrapadr[1]
        return model, [wrapped, clear]
    if case == 'fixed':
        model = model_for('<fixed name="pair"><joint joint="offset" coef="1"/></fixed>', MOTOR)
        return model, [forward(model, 2)]
    model = model_for(PAIR, MOTOR)
    initial = forward(model, 2)
    moved, shifted, coincident = (copy.copy(initial) for _ in range(3))
    moved.wrap_xpos.reshape(-1, 3)[:2] += [0, 1, .5]
    end = initial.ten_wrapnum[0]
    shifted.ten_wrapadr[0] = 1
    shifted.wrap_xpos.reshape(-1, 3)[1:1 + end] = initial.wrap_xpos.reshape(-1, 3)[:end]
    shifted.wrap_obj.flat[1:1 + end] = initial.wrap_obj.flat[:end]
    dirty = copy.copy(shifted)
    for index in (0, end + 1):
        dirty.wrap_xpos.reshape(-1, 3)[index] = [np.nan, np.inf, -np.inf]
        dirty.wrap_obj.flat[index] = 179
    coincident.wrap_xpos.reshape(-1, 3)[1] = coincident.wrap_xpos.reshape(-1, 3)[0]
    return model, [initial, moved, dirty, forward(model, -2), forward(model, 0), coincident, shifted]


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'nenv'), [('pair', 7), ('wrap', 129), ('fixed', 1)])
def test_path_force(case, nenv, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_tendon_path_force as _post_tendon_path_force
    from tests.support import kernel_contract_checks as _testing

    mjm, states = _cases(case)
    model = put_model(mjm)
    selection = np.arange(nenv) % len(states)
    if case == 'wrap':
        selection[-1] = 1
    fields = [np.stack([getattr(state, name) for state in states])[selection].astype(dtype)
              for name, dtype in zip(('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'actuator_force',
                                      'subtree_com'), [np.int32] * 3 + [np.float32] * 3, strict=True)]
    numpy_ref = spatial_tendon_body_force(model, *fields)
    reference = []
    for state in states:
        loaded, unloaded = copy.copy(state), copy.copy(state)
        unloaded.actuator_force[:] = 0
        for snapshot in (loaded, unloaded):
            mujoco.mj_rnePostConstraint(mjm, snapshot)
        reference.append(loaded.cfrc_ext - unloaded.cfrc_ext)
    reference = np.stack(reference)[selection]

    group = (nenv + 127) // 128
    kernel = _post_tendon_path_force.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    args = [field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, out = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = kernel.simulate_batch(*args)
    assert out.shape == (128, group, model.nbody, 6)
    actual = out.reshape(-1, model.nbody, 6)[:nenv]
    got = {'cfrc_ext': actual}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': numpy_ref})
    testing.assert_fields(got, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=np.float32)
    guide = mjm.body('guide').id
    if case == 'pair':
        tip = mjm.body('tip').id
        np.testing.assert_allclose(actual[0, tip, 3:], actual[1, tip, 3:], atol=2e-7)
        shift = actual[1, tip, :3] - actual[0, tip, :3]
        expected_shift = np.cross([0, 1, .5], actual[0, tip, 3:])
        assert np.dot(shift, expected_shift) > 0 and np.max(abs(shift)) > 1
        np.testing.assert_array_equal(actual[0], actual[2])
        np.testing.assert_array_equal(actual[6], actual[2])
        np.testing.assert_array_equal(actual[0], -actual[3])
        np.testing.assert_array_equal(actual[4:6], 0)
        np.testing.assert_array_equal(actual[:, np.arange(model.nbody) != tip], 0)
    elif case == 'wrap':
        assert np.dot(actual[0, guide, 3:], reference[0, guide, 3:]) > 0
        np.testing.assert_array_equal(actual[-1, guide], 0)
    else:
        np.testing.assert_array_equal(actual, 0)


@pytest.mark.simulator
def test_clipped_snapshot():
    """A positive load and plausible next site must not extend a one-point interval."""
    from neuron_sim.solver.postconstraint import post_tendon_path_force as _post_tendon_path_force
    from tests.support import kernel_contract_checks as _testing

    mjm, states = _cases('pair')
    model = put_model(mjm)
    state = states[0]
    fields = [np.asarray(getattr(state, name))[None].astype(dtype) for name, dtype in zip(
        ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'actuator_force', 'subtree_com'),
        [np.int32] * 3 + [np.float32] * 3, strict=True)]
    fields[1][:] = 1
    numpy_ref = spatial_tendon_body_force(model, *fields)
    np.testing.assert_array_equal(numpy_ref, 0)
    kernel = _post_tendon_path_force.build(model)
    args = [np.repeat(field, 128, axis=0).reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    with _testing.simulator_only():
        out = kernel.simulate_batch(*args)
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': out[0]}, {'cfrc_ext': numpy_ref})
    np.testing.assert_array_equal(out, 0)
