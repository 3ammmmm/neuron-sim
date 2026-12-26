"""Compare the resident weld correction with the NumPy reference and same-frame C rows."""

from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import quat_inv, quat_mul, quat_mul_axis
from neuron_sim.runtime import loader
from tests.runtime.test_weld_jdotv_rotation import _frame, _model, _weld_jdotv
from tests.support import fixtures as testing


def _run(model, data, compiled, tmp_path, monkeypatch):
    from neuron_sim.constraint.core import weld_rotation_jdotv
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    group = (data.nenv + 127) // 128
    with nullcontext() if compiled else _testing.simulator_only():
        kernel = weld_rotation_jdotv.build(model, group)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if not compiled:
            return kernel.simulate(data)
    from tests.support.compiled import compile_trn2

    args, = kernel.batches(data)
    neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    assert output.shape == (128, group, 1, 3) and output.dtype == np.float32
    flat = output.reshape(-1, 3)
    np.testing.assert_array_equal(flat[data.nenv:], np.broadcast_to(flat[0], flat[data.nenv:].shape))
    return flat[:data.nenv]


def _check(actual, expected):
    testing.assert_fields({'efc_aref': actual}, {'efc_aref': expected}, 'constraint_assemble', dtype=np.float32)


def _witness(model, data, reference):
    first, second = model.eq_obj1id[0], model.eq_obj2id[0]
    omega1, omega2 = data.cvel[:1, [first, second], :3].swapaxes(0, 1)
    cross = np.cross(omega1, omega2)
    assert np.any(cross)
    left = quat_inv(data.xquat[:1, second])
    right = quat_mul(data.xquat[:1, first], model.eq_data[0, 6:10])
    factor = np.float32(.5) * model.eq_data[0, 10]
    contribution = factor * quat_mul(quat_mul_axis(left, cross), right)[:, 1:]
    swapped = factor * quat_mul(right, quat_mul_axis(left, cross))[:, 1:]
    without = reference[:1].astype(np.float32) - contribution
    for wrong in (without, without + swapped):
        with pytest.raises(AssertionError, match='efc_aref:'):
            _check(wrong, reference[:1])


def _verify(scene, frames, compiled, tmp_path, monkeypatch):
    model = loader.put_model(scene).cast(np.float32)
    data = loader.put_data(scene, frames, model, np.float32)
    actual = _run(model, data, compiled, tmp_path, monkeypatch)
    _, numpy_ref = _weld_jdotv(model, data)
    aref = np.stack([frame.efc_aref[3:] for frame in frames])
    base = []
    for frame in frames:
        stiffness, damping, impedance, _ = frame.efc_KBIP[3:].T
        base.append(-damping * frame.efc_vel[3:] - stiffness * impedance * (frame.efc_pos[3:] - frame.efc_margin[3:]))
    base = np.stack(base)
    reference = base - aref
    restored = base.astype(np.float32) - actual
    _check(numpy_ref, reference)
    from tests.support.mujoco_reference.kernel_compare import metrics

    bounds = metrics.Tolerances.load().for_model('*').lookup('constraint_assemble', 'efc_aref', 'kernel')
    comparison = metrics.check_array('efc_aref', actual, numpy_ref.astype(np.float64), *bounds, np.float32)
    assert comparison.ok, comparison.line()
    _check(actual, reference)
    _check(restored, aref)
    if len(frames) > 1:
        np.testing.assert_array_equal(actual[0], actual[1])
        assert not actual[2].any()
    if not model.eq_data[0, 10]:
        assert not actual.any()
    else:
        assert actual[0].any()
    return model, data, reference


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['body', 'site', 'fixed'])
@pytest.mark.parametrize('scale,count,compiled', [(0., 7, False), (1., 1, False), (.25, 7, False),
                                                 (2.5, 129, False),
                                                 pytest.param(1., 7, True, marks=pytest.mark.compiled)])
def test_weld_rotation(kind, scale, count, compiled, tmp_path, monkeypatch):
    scene = _model('site' if kind == 'site' else 'body', scale)
    if kind == 'fixed':
        scene.eq_obj2id[0] = 0
    if kind == 'body':
        scene.eq_data[0, 6:10] *= 1.25
    frames = []
    for env in range(count):
        frame = _frame(scene, np.float32, (env // 3) * .05, env % 3 != 2)
        if env % 3 == 1:
            frame.qvel[:] *= -1
            mujoco.mj_forward(scene, frame)
        frames.append(frame)
    model, data, reference = _verify(scene, frames, compiled, tmp_path, monkeypatch)
    if kind == 'body' and scale:
        _witness(model, data, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_ball_under_moving_parent(compiled, tmp_path, monkeypatch):
    scene = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <default><geom size=".1" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body><joint axis="0 0 1"/><geom/>
          <body name="tip" pos="0 .3 0"><joint type="ball"/><geom/></body>
        </body>
        <body name="other"><joint axis="1 0 0"/><geom/></body>
      </worldbody>
      <equality><weld body1="tip" body2="other" relpose="0 0 0 .5 -.5 .5 .5" solref=".2 1"/></equality>
    </mujoco>''')
    frames = []
    for sign in (1, -1, 0):
        frame = mujoco.MjData(scene)
        frame.qpos[:] = np.array([.3, .5, .5, -.5, .5, -.4], np.float32)
        frame.qvel[:] = sign * np.array([1.3, -.5, 1.2, .8, -2.], np.float32)
        mujoco.mj_forward(scene, frame)
        frames.append(frame)
    _verify(scene, frames, compiled, tmp_path, monkeypatch)
