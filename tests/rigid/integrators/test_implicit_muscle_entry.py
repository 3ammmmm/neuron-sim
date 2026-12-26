"""Same-frame MuJoCo systems and implicitfast state exits for mixed actuators."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_implicit import static as integrate_implicit
from neuron_sim.rigid.integrators.integrate_implicit import reference as numpy_ref

SEGMENT = 'integrate_implicit'
FIELDS = integrate_implicit.BINDING.writes
SPEEDS = (np.array([-1., 0., .5])[:, None] + np.array([-.125, -.01, -1e-6, 0., 1e-6, .01, .125])).ravel()


def scene(dtype):
    source = mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="implicitfast" timestep=".0078125"/>
      <worldbody><site name="root"/><body pos="1 .75 0">
        <joint name="first" type="slide" axis="1 0 0" damping=".25"/><geom size=".1" mass="1"/>
        <body><joint name="second" type="slide" axis=".6 .8 0" damping=".5"/>
          <geom size=".1" mass="2"/><site name="tip"/></body>
      </body></worldbody>
      <tendon><spatial name="line" damping=".75"><site site="root"/><site site="tip"/></spatial></tendon>
      <actuator>
        <general joint="second" gaintype="affine" gainprm="1 0 -2" biastype="affine" biasprm="0 0 -1"/>
        <muscle tendon="line" lengthrange=".25 2.25" range=".5 1.5" force="64" vmax="2" fvmax="1.5"/>
      </actuator></mujoco>''')
    for array in (source.actuator_gainprm, source.actuator_biasprm, source.actuator_dynprm):
        array[:] = array.astype(dtype)
    return source, loader.put_model(source).cast(dtype)


def inputs(source, model, count, mode='mixed'):
    rng = np.random.default_rng(958)
    frames = []
    for index in range(count):
        frame = mujoco.MjData(source)
        frame.time = index / 1024
        frame.qpos[:] = rng.uniform(-.25, .25, 2)
        frame.qvel[:] = rng.uniform(-1, 1, 2)
        frame.ctrl[:] = rng.uniform(.125, .875, 2)
        frame.act[:] = rng.random() if mode == 'mixed' else (index % 21) / 20
        mujoco.mj_forward(source, frame)
        if mode != 'mixed':
            frame.actuator_velocity[1] = 4 * SPEEDS[(index // 21) % len(SPEEDS)]
        for name in integrate_implicit.BINDING.reads:
            value = getattr(frame, name)
            if name != 'time':
                value[:] = value.astype(model.dtype)
        frames.append(frame)
    data = loader.put_data(source, frames, model, model.dtype)
    for frame in frames:
        mujoco.mj_implicit(source, frame)
    reference = {name: np.stack([getattr(frame, name) for frame in frames]) for name in FIELDS}
    return data, reference, np.stack([frame.qDeriv for frame in frames])


def fields(state):
    return {name: getattr(state, name) for name in FIELDS}


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode,count', [('mixed', 1), ('mixed', 7), ('mixed', 129), ('grid', 441)])
def test_discrete_system(dtype, mode, count):
    source, model = scene(dtype)
    data, reference, expected = inputs(source, model, count, mode)
    derivative = numpy_ref.deriv_smooth_vel(model, data)
    testing.assert_fields({'qfrc_damper': derivative}, {'qfrc_damper': expected}, 'passive', dtype=dtype)
    matrix = data.M - model.opt.timestep * derivative[:, model.mapD2M]
    want = data.M - source.opt.timestep * expected[:, source.mapD2M]
    np.testing.assert_allclose(matrix, want, rtol=16 * np.finfo(dtype).eps, atol=16 * np.finfo(dtype).eps)
    testing.assert_fields(fields(numpy_ref.run(model, data)), reference, SEGMENT, dtype=dtype)


@pytest.mark.simulator
@pytest.mark.parametrize('mode,count,group', [('mixed', 1, 1), ('mixed', 7, 1), ('mixed', 129, 1),
                                              ('grid', 441, 1), ('grid', 441, 4), ('mixed', 2048, 4)])
def test_resident_frames(mode, count, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source, model = scene(np.float32)
    data, _, _ = inputs(source, model, count, mode)
    kernel = integrate_implicit.build(model, group)
    for frame in (data, data.replace(act=1 - data.act, actuator_velocity=-data.actuator_velocity,
                                    actuator_length=data.actuator_length + .125,
                                    actuator_moment=data.actuator_moment * .75)):
        expected = fields(numpy_ref.run(model, frame))
        with _testing.simulator_only():
            actual = fields(kernel.simulate(frame))
        _testing.assert_kernel_fields(SEGMENT, '*', actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['omitted', 'stale'])
def test_bad_kernel_rejected(monkeypatch, fault):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source, model = scene(np.float32)
    previous, _, _ = inputs(source, model, 7)
    current = previous.replace(act=1 - previous.act, actuator_velocity=-previous.actuator_velocity)
    kernel = integrate_implicit.build(model)
    previous_output = kernel.simulate(previous)
    _testing.assert_kernel_fields(SEGMENT, '*', fields(previous_output), fields(numpy_ref.run(model, previous)))
    expected = numpy_ref.run(model, current).qvel
    if fault == 'omitted':
        monkeypatch.setattr(integrate_implicit, 'implicit_muscles', lambda model: ())
        kernel = integrate_implicit.build(model, G=4)
    else:
        current = current.replace(act=previous.act)
    actual = kernel.simulate(current).qvel
    with pytest.raises(AssertionError, match='qvel'):
        _testing.assert_kernel_fields(SEGMENT, '*', {'qvel': actual}, {'qvel': expected})


@pytest.mark.compiled
def test_compiled_exit(tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source, model = scene(np.float32)
    data, _, _ = inputs(source, model, 128)
    kernel = integrate_implicit.build(model)
    compile_trn2 = compiled.namespace()['compile_trn2']
    _, results = compile_trn2(kernel.function, *next(kernel.batches(data)),
                              artifacts_dir=str(tmp_path), simulate_compiled=True)
    actual = {key: value[:, 0] for key, value in zip(kernel.output_names, results, strict=True)}
    expected = fields(numpy_ref.run(model, data))
    _testing.assert_kernel_fields(SEGMENT, '*', actual, expected)
