"""Fixed-configuration MuJoCo force differences and exact gain breakpoints, then the kernel against the reference.

The kernel part exercises the standalone derivative in the NKI simulator and as a trn2 compiled program.
"""

import copy
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.implicit_muscle_velocity.static import READS
from neuron_sim.actuation.core.implicit_muscle_velocity import reference as muscle
from neuron_sim.actuation.core.implicit_muscle_velocity import reference as numpy_ref
from neuron_sim.rigid.integrators.integrate_implicit import reference as integrate_implicit
from tests.support import compiled
from tests.support.chip_probe import resources


def _model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <site name="origin"/>
        <body pos="1 .75 0">
          <joint name="slide_x" type="slide" axis="1 0 0"/>
          <joint name="slide_y" type="slide" axis="0 1 0"/>
          <geom type="sphere" size=".1"/>
          <site name="tip"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="radial"><site site="origin"/><site site="tip"/></spatial>
        <fixed name="pair"><joint joint="slide_x" coef="-.5"/><joint joint="slide_y" coef="1"/></fixed>
      </tendon>
      <actuator>
        <motor joint="slide_y"/>
        <muscle tendon="radial" lengthrange=".5 2" force="12" group="2"/>
        <muscle tendon="pair" lengthrange="-1 1" force="7" group="3"/>
        <muscle joint="slide_x" lengthrange="-1 1" gear="-2" scale="5"/>
      </actuator>
    </mujoco>""")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("velocity, slope", [(-1.25, 0), (-1, 0), (-.75, .5), (0, 2),
                                             (.125, 1.5), (.5, 0), (.75, 0)])
def test_gain_branches(dtype, velocity, slope):
    normalized = np.array([.25, .5, .625, .75, .875, 1, 1.125, 1.25, 1.375, 1.5, 1.75], dtype=dtype)
    length_gain = np.array([0, 0, .125, .5, .875, 1, .875, .5, .125, 0, 0])
    prm = np.array([[.5, 1.5, 12, 0, .5, 1.5, 2, 1, 1.5]], dtype=dtype)
    length = (2 * normalized - 1)[:, None]
    actual = muscle.muscle_gain_vel(length, np.full_like(length, velocity * 4),
                                    np.array([[0, 2]], dtype=dtype), np.ones(1, dtype=dtype), prm)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, -3 * slope * length_gain[:, None])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_precedes_extension_plateau(dtype):
    prm = np.array([[.5, 1.5, -1, 12, .5, 1.5, 2, 1, 1]], dtype=dtype)
    velocity = np.array([[-1], [0], [1]], dtype=dtype)
    actual = muscle.muscle_gain_vel(np.zeros_like(velocity), velocity, np.array([[-1, 1]], dtype=dtype),
                                    np.array([3], dtype=dtype), prm)
    np.testing.assert_array_equal(actual, [[-1.5], [-2], [0]])


def _differences(model, source):
    step = 2**-10

    def evaluate(offset, direction):
        frame = copy.copy(source)
        if direction is None:
            frame.actuator_velocity[:] += offset
        else:
            frame.qvel[:] += offset * direction
            mujoco.mj_fwdVelocity(model, frame)
        mujoco.mj_fwdActuation(model, frame)
        return frame.actuator_force.copy() if direction is None else frame.qfrc_actuator.copy()

    def central(direction):
        return (evaluate(step, direction) - evaluate(-step, direction)) / (2 * step)

    slopes = central(None)
    zero = source.actuator_velocity == 0
    if np.any(zero):
        left = (3 * source.actuator_force - 4 * evaluate(-step, None) + evaluate(-2 * step, None)) / (2 * step)
        slopes[zero] = left[zero]
    matrix = np.stack([central(axis) for axis in np.eye(model.nv)], axis=1)
    return slopes, matrix, central(_direction(model.nv))


def _direction(nv):
    return np.arange(nv) * 1.25 - .75


def _check(model, dtype, nenv):
    for field in (model.actuator_gainprm, model.actuator_lengthrange, model.actuator_acc0):
        field[:] = field.astype(dtype)
    sources = []
    for env in range(nenv):
        frame = mujoco.MjData(model)
        frame.qpos[:] = np.linspace(.05, .25, model.nq, dtype=dtype) + dtype(env * .025)
        frame.qvel[:] = np.linspace(.375, -.25, model.nv, dtype=dtype) * (-1 if env % 2 else 1)
        frame.ctrl[:] = dtype(.875)
        frame.act[:] = np.linspace(.125, .75, model.na, dtype=dtype) + dtype(env / 64)
        mujoco.mj_forward(model, frame)
        for field in (frame.actuator_length, frame.actuator_velocity, frame.actuator_moment):
            field[:] = field.astype(dtype)
        mujoco.mj_fwdActuation(model, frame)
        sources.append(frame)
    expected = [_differences(model, source) for source in sources]
    slopes, matrix, action = map(np.stack, zip(*expected, strict=True))
    loaded = loader.put_model(model).cast(dtype)
    data = loader.put_data(model, sources, loaded, dtype)
    before = {name: getattr(data, name).copy() for name in READS}
    actual, jacobian = muscle.run(loaded, data)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value)
    testing.assert_fields({"actuator_force": actual, "qfrc_actuator": jacobian},
                          {"actuator_force": slopes, "qfrc_actuator": matrix}, "actuation", "actuator", dtype)
    testing.assert_fields({"qfrc_actuator": jacobian @ _direction(model.nv).astype(dtype)},
                          {"qfrc_actuator": action}, "actuation", "actuator", dtype)
    return loaded, data, actual, jacobian, sources


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_public_actuator(dtype, index):
    model = testing.model("actuator", index)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    loaded, data, slopes, matrix, sources = _check(model, dtype, 1 if index == 0 else 7)
    if index < 2:
        assert np.any(slopes)
    else:
        assert not np.any(slopes) and not np.any(matrix)
    result = integrate_implicit.run(loaded, data)
    assert np.isfinite(result.qvel).all()
    for frame in sources:
        for name in integrate_implicit.BINDING.reads:
            if name != "time":
                field = getattr(frame, name)
                field[:] = field.astype(dtype)
        mujoco.mj_implicit(model, frame)
    exits = ("qpos", "qvel", "act", "time", "qacc_warmstart")
    testing.assert_fields(
        {name: getattr(result, name) for name in exits},
        {name: np.stack([getattr(frame, name) for frame in sources]) for name in exits},
        "integrate_implicit", "actuator", dtype,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", ["active", "group", "disabled", "early", "force", "tendon"])
def test_shared_dofs(dtype, mode):
    model = _model()
    if mode == "disabled":
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    elif mode == "group":
        model.opt.disableactuator = 1 << 3
    elif mode == "early":
        model.actuator_actearly[1] = True
    elif mode == "force":
        model.actuator_forcelimited[1] = True
        model.actuator_forcerange[1] = [-.25, .25]
    elif mode == "tendon":
        model.tendon_actfrclimited[0] = True
        model.tendon_actfrcrange[0] = [-.25, .25]
    _, data, slopes, matrix, _ = _check(model, dtype, 7)
    if mode == "disabled":
        assert not np.any(slopes) and not np.any(matrix)
    else:
        assert np.all(matrix[:, 0, 1] != 0)
        assert not np.array_equal(data.actuator_moment[0, 1], data.actuator_moment[-1, 1])
        if mode == "active":
            assert np.all(slopes[:, 1:] < 0)
        if mode == "group":
            assert not np.any(slopes[:, 2])
        if mode in ("force", "tendon"):
            assert not np.any(slopes[:, 1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_joint_skip_and_zero_activation(dtype):
    model = _model()
    model.jnt_actfrclimited[0] = True
    model.jnt_actfrcrange[0] = [-.125, .125]
    frame = mujoco.MjData(model)
    frame.act[:] = [.5, .25, .75]
    mujoco.mj_forward(model, frame)
    assert abs(frame.qfrc_actuator[0]) == .125
    loaded = loader.put_model(model).cast(dtype)
    data = loader.put_data(model, [frame], loaded, dtype)
    actual, matrix = muscle.run(loaded, data)
    assert actual[0, 3] == 0
    assert np.all(actual[0, 1:3] < 0)
    assert matrix[0, 0, 0] < 0
    data.act[:] = 0
    data.ctrl[:] = 1
    slopes, matrix = muscle.run(loaded, data)
    assert not np.any(slopes) and not np.any(matrix)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_stateless_clamped_control(dtype):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody><body><joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
      <actuator>
        <general joint="slide" gaintype="muscle" gainprm=".5 1.5 3 1 .5 1.5 2 1 1.5"
                 lengthrange="-1 1" ctrllimited="true" ctrlrange="0 .5"/>
      </actuator>
    </mujoco>""")
    _, _, slopes, _, _ = _check(model, dtype, 1)
    assert slopes[0, 0] < 0


BOUND = 16 * np.finfo(np.float32).eps
CASES = [('mixed', 1), ('mixed', 7), ('mixed', 129), ('length', 129), ('group', 7), ('disabled', 7),
         ('limits', 7), ('early', 7), ('control', 7), ('plateau', 7), ('public0', 7), ('public1', 7)]


def _case(mode, nenv):
    if mode.startswith('public'):
        return _check(testing.model('actuator', int(mode[-1])), np.float32, nenv)[:2]
    source = _model()
    if mode == 'group':
        source.opt.disableactuator = 1 << 3
    elif mode == 'disabled':
        source.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    elif mode == 'limits':
        source.actuator_forcelimited[1] = source.tendon_actfrclimited[1] = source.jnt_actfrclimited[0] = True
        source.actuator_forcerange[1] = source.tendon_actfrcrange[1] = source.jnt_actfrcrange[0] = [-1, 1]
        source.actuator_trntype[0] = mujoco.mjtTrn.mjTRN_TENDON
        source.actuator_trnid[0, 0] = 1
    elif mode == 'early':
        source.actuator_actearly[1:] = True
        source.actuator_dyntype[1] = mujoco.mjtDyn.mjDYN_FILTEREXACT
        source.actuator_actlimited[1:] = True
        source.actuator_actrange[1:] = [.2, .7]
    elif mode == 'control':
        source = mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody><body><joint name="j" type="slide"/><geom size=".1"/></body></worldbody>
        <actuator><general joint="j" gaintype="muscle" gainprm=".5 1.5 3 1 .5 1.5 2 1 1.5"
          lengthrange="-1 1" ctrlrange="0 .5" biastype="affine" biasprm="0 0 .25"/></actuator></mujoco>''')
    else:
        source.actuator_gainprm[1:, :9] = [.5, 1.5, 12, 1, .5, 1.5, 2, 1, 1.5]
        source.actuator_lengthrange[1:] = [-1, 1]
        if mode == 'plateau':
            source.actuator_gainprm[1:, 8] = 1
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, nenv, np.float32)
    env = np.arange(nenv)[:, None]
    lanes = env + np.arange(model.nout)
    data.act[:] = ((env + np.arange(model.na)) % 9 + 1) / 12
    data.act_dot[:] = (env % 3 - 1) * 100
    data.ctrl[:] = (env - 1) / 4
    data.actuator_moment[:] = (1 + env[:, :, None] / 256) * np.arange(1, model.nv + 1)
    if model.nv == 2:
        data.actuator_moment[:, 2, 0] = -.375
        data.actuator_moment[:, 3, 1] = 0
    data.actuator_velocity[:] = np.array([0, -1, .5, -4, 2, -5, 3])[lanes % 7]
    if mode == 'length':
        data.actuator_length[:] = (lanes % 21 - 10) / 8
    if mode in ('limits', 'early', 'group', 'disabled'):
        data.actuator_length[:, 1] = 1.25
        data.actuator_velocity[:] *= .125
    if mode == 'limits':
        data.actuator_force[:, 1] = [-1, 1, 0, .5, -.5, 1.25, -2]
        data.actuator_force[:, 0] = [.6, -.6, .6, -.6, .6, -.6, 0]
        data.actuator_force[:, 2] = [.4, -.4, .39998, -.39998, .399995, -.399995, 0]
        data.qfrc_actuator[:, 0] = [0, .5, 1, -1, 2, -2, 0]
    return model, data


def _compare(outputs, expected):
    from neuron_sim.actuation.core.implicit_muscle_velocity import kernel as device

    for name, actual, reference in zip(device.BINDING.writes, outputs, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        target = reference.astype(np.float64)
        ratio = abs(actual - target) / (abs(target) + 1)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= BOUND, (name, worst, actual[worst], reference[worst])


def _compiled(kernel, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    assert os.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] == 'trn2'
    assert os.environ['NEURON_LOGICAL_NC_CONFIG'] == '1'
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] > 0
        tails = (data.actuator_force.shape[1:], (data.qfrc_actuator.shape[1],) * 2)
        for tile, tail in zip(outputs, tails, strict=True):
            assert tile.shape == (128, kernel.G, *tail) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return tuple(np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
                 for parts in zip(*batches, strict=True))


@pytest.mark.simulator
@pytest.mark.parametrize('mode,nenv', CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_derivative(level, mode, nenv, tmp_path):
    from neuron_sim.actuation.core.implicit_muscle_velocity import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, data = _case(mode, nenv)
    previous = None
    for frame in range(3 if mode == 'mixed' else 1):
        before = {name: getattr(data, name).copy() for name in READS}
        expected = numpy_ref.run(model, data)
        if level == 'nki':
            with _testing.simulator_only():
                kernel = device.build(model)
                outputs, info = _conv.run_segment(model, data, device.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
                'implicit_muscle_velocity', 'kernel')
        else:
            kernel = device.build(model)
            outputs = _compiled(kernel, data, tmp_path / str(frame))
        assert kernel.reads == READS and kernel.sbuf_peak <= _conv.CAPACITY
        _compare(outputs, expected)
        np.testing.assert_array_equal(outputs[0][expected[0] == 0], 0)
        if mode == 'disabled':
            np.testing.assert_array_equal(outputs[1], 0)
        for name, original in before.items():
            np.testing.assert_array_equal(getattr(data, name), original)
        if mode == 'mixed':
            assert outputs[1][0, 0, 1] != 0
            if previous is not None:
                assert not np.array_equal(previous, outputs[0])
            previous = outputs[0].copy()
            data.actuator_velocity[:] *= -.5
            data.act[:] = .875 - .5 * data.act
            data.actuator_moment[:, 1, 0] += .125
        if mode == 'plateau':
            np.testing.assert_array_equal(outputs[0][6, 1], -6 * data.act[6, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['old_activation', 'speed_sign', 'missing_coupling'])
def test_nki_faults(fault):
    from neuron_sim.actuation.core.implicit_muscle_velocity import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model, data = _case('mixed', 7)
    old = data.act.copy()
    data.act[:] *= .5
    expected = numpy_ref.run(model, data)
    if fault == 'old_activation':
        data.act[:] = old
    if fault == 'speed_sign':
        data.actuator_velocity[:] *= -1
    with _testing.simulator_only():
        outputs = device.build(model).simulate(data)
    if fault == 'missing_coupling':
        outputs[1][:, 0, 1] = 0
    with pytest.raises(AssertionError, match='matrix' if fault == 'missing_coupling' else 'slopes'):
        _compare(outputs, expected)
