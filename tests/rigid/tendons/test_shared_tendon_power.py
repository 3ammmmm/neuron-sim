"""Passive and motor power on the same changing spatial path."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.rigid.tendons.tendon.static import PATH_WRITES
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.core.passive import reference as passive
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from tests.rigid.tendons.test_tendon import check_sphere


@pytest.fixture(scope='module')
def comparison():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import runner

        yield runner, runner.metrics.CaseTolerances(runner.metrics.Tolerances.load(), {})


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _source(comparison, dtype, side=None, off=None, shape='cylinder'):
    selector = f'sidesite="{side}"' if side else ''
    enabled = 'disable' if off == 'motor' else 'enable'
    source = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option gravity="0 0 0" jacobian="sparse"><flag constraint="disable" actuation="{enabled}"/></option>
      <worldbody>
        <geom name="wrap" type="{shape}" size=".5 1"/>
        <site name="up" pos="0 1 0"/><site name="down" pos="0 -1 0"/>
        <body pos="-1 0 0"><joint type="slide" axis="1 0 0" range="-.25 .25"/>
          <joint type="slide" axis="0 1 0"/><geom size=".0625" mass="1"/><site name="a"/></body>
        <body pos="1 0 0"><joint type="slide" axis="0 1 0"/>
          <geom size=".0625" mass="2"/><site name="b"/></body>
      </worldbody>
      <tendon><spatial name="shared" springlength="1.25" stiffness="{0 if off == 'spring' else 1.3}"
                       damping="{0 if off == 'damper' else .7}">
        <site site="a"/><geom geom="wrap" {selector}/><site site="b"/>
      </spatial></tendon>
      <actuator><motor tendon="shared" gear="-1.5"/></actuator>
    </mujoco>''')
    return comparison[0].mjref.round_model_f32(source) if dtype == np.float32 else source


def _reference(source, inputs):
    states = []
    for pos, vel, ctrl in zip(inputs.qpos, inputs.qvel, inputs.ctrl, strict=True):
        state = mujoco.MjData(source)
        state.qpos[:], state.qvel[:], state.ctrl[:] = pos, vel, ctrl
        mujoco.mj_forward(source, state)
        assert not state.warning.number.any() and state.nefc == state.ncon == 0
        states.append(state)
    return states


def _segments(comparison, source, states, data):
    runner, table = comparison
    for name in ('tendon', 'transmission', 'velocity', 'passive', 'actuation', 'acceleration'):
        segment = runner.seglib.get(name)
        got = {field: getattr(data, field) for field in segment.writes}
        if name == 'tendon' and source.geom_type[0] == mujoco.mjtGeom.mjGEOM_SPHERE:
            path = {field: got[field][0] for field in PATH_WRITES}
            mechanics = {field: got[field][0] for field in ('ten_length', 'ten_J')}
            check_sphere(source, states[0], path, mechanics, data.dtype)
            continue
        expected = [runner.snapshot(segment, source, state, None) for state in states]
        case = runner.Case(seg=segment, key=name, model='shared', xml='inline', variant=None,
                           nenv=len(states), seed=0, group=0, nstep=1, mjm_e=source, mjm_r=source,
                           inputs=states, expected=expected, extras={})
        results = runner.compare(case, got, table, data.dtype.name, data.dtype)
        assert {item.field for item in results} == set(got)
        failures = [item.line() for item in results if not item.ok]
        assert not failures, '\n'.join(failures)


def _balance(comparison, source, states, data):
    gradient = np.stack([comparison[0].mjref.dense(source, state, 'ten_J')[0] for state in states])
    speed = np.stack([state.qvel for state in states])
    rate = (gradient * speed).sum(axis=1)
    length = np.array([state.ten_length[0] for state in states])
    spring = -source.tendon_stiffness[0] * (length - source.tendon_lengthspring[0, 0])
    damper = -source.tendon_damping[0] * rate
    motor = source.actuator_gear[0, 0] * np.array([state.ctrl[0] for state in states])
    if source.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION:
        motor.fill(0)
    errors = {}

    def check(name, actual, terms):
        bound = 16 * np.finfo(data.dtype).eps * (1 + np.abs(terms).sum(axis=0))
        errors[name] = float(np.max(np.abs(actual - terms.sum(axis=0)) / bound))

    check('motor_power', (data.actuator_force * data.actuator_velocity)[:, 0], (motor * rate)[None])
    for name, forces in (('spring', [spring]), ('damper', [damper]), ('passive', [spring, damper]),
                         ('actuator', [motor]), ('smooth', [spring, damper, motor])):
        actual = getattr(data, f'qfrc_{name}')
        terms = np.stack(forces)
        check(name, actual, terms[:, :, None] * gradient)
        check(name + '_power', (actual * data.qvel).sum(axis=1), terms * rate)
    failed = {name: ratio for name, ratio in errors.items() if not ratio <= 1}
    if failed:
        raise AssertionError(f'error / bound: {failed}')
    return errors


def _forward(model, inputs):
    data = launcher.run_plan(model, inputs, device='reference', nstep=0)
    assert data.dtype == model.dtype == data.ten_J.dtype == data.qfrc_smooth.dtype
    return data


@pytest.mark.parametrize('side', ['up', 'down'])
@pytest.mark.parametrize('off', [None, 'spring', 'damper', 'motor'])
def test_shared_rerouting(comparison, dtype, side, off):
    source = _source(comparison, dtype, side, off)
    model = loader.put_model(source).cast(dtype)
    data = loader.make_data(model, 3, dtype)
    sign = 1 if side == 'up' else -1
    clear, crossed = (.25, sign * .75, sign * .625), (.09, -sign * .125, sign * .0625)
    motion = np.array([[.31, -.45, .17], [-.24, .19, .36], [0, 0, 0]], dtype=dtype)
    ctrl = np.array([[.83], [-.61], [.47]], dtype=dtype)
    for wrapped, direction in ((False, 1), (True, 1), (True, -1), (False, -1)):
        positions = [crossed, clear] if wrapped else [clear, crossed]
        inputs = data.replace(qpos=np.array([*positions, crossed], dtype=dtype), qvel=direction * motion, ctrl=ctrl)
        states = _reference(source, inputs)
        data = _forward(model, inputs)
        _segments(comparison, source, states, data)
        _balance(comparison, source, states, data)
        np.testing.assert_array_equal(data.ten_wrapnum[:, 0], [4, 2, 4] if wrapped else [2, 4, 4])
        points = data.wrap_xpos.reshape(3, -1, 3)
        assert np.all(sign * points[data.ten_wrapnum[:, 0] == 4, 1:3, 1] > 0)
        assert np.all(data.ten_velocity[:2] != 0) and data.ten_velocity[2, 0] == 0
        if off:
            field = 'actuator' if off == 'motor' else off
            np.testing.assert_array_equal(getattr(data, f'qfrc_{field}'), 0)


@pytest.mark.parametrize('shape', ['sphere', 'cylinder'])
def test_tangent_or_equal_routes(comparison, dtype, shape):
    source = _source(comparison, dtype, shape=shape)
    model = loader.put_model(source).cast(dtype)
    inputs = loader.make_data(model, 1, dtype)
    inputs.qpos[0, 1:] = .5 if shape == 'sphere' else 0
    inputs.qvel[0], inputs.ctrl[0] = (.27, -.31, .42), -.73
    states = _reference(source, inputs)
    data = _forward(model, inputs)
    if shape == 'cylinder' and dtype == np.float32:
        candidates = {}
        for side, sign in (('up', 1), ('down', -1)):
            candidate = _source(comparison, dtype, side)
            refs = _reference(candidate, inputs)
            np.testing.assert_array_equal(refs[0].ten_length, states[0].ten_length)
            assert np.all(sign * refs[0].wrap_xpos.reshape(-1, 3)[1:3, 1] > 0)
            candidates[sign] = candidate, refs
        source, states = candidates[np.sign(data.wrap_xpos.reshape(-1, 3)[1, 1])]
    _segments(comparison, source, states, data)
    _balance(comparison, source, states, data)


@pytest.mark.parametrize('fault', ['stale_passive', 'missing_jacobian', 'double_force'])
def test_reject_shared_fault(comparison, dtype, fault):
    source = _source(comparison, dtype, 'up')
    model = loader.put_model(source).cast(dtype)
    inputs = loader.make_data(model, 1, dtype)
    inputs.qpos[0], inputs.qvel[0], inputs.ctrl[0] = (.125, .75, .625), (.3, -.2, .4), .67
    old = _forward(model, inputs)
    inputs = old.replace(qpos=np.array([[.125, .125, .0625]], dtype=dtype))
    states = _reference(source, inputs)
    data = _forward(model, inputs)
    assert old.ten_wrapnum.item() == 2 and data.ten_wrapnum.item() == 4
    _segments(comparison, source, states, data)
    _balance(comparison, source, states, data)
    if fault == 'stale_passive':
        stale = passive.run(model, data.replace(ten_length=old.ten_length, ten_J=old.ten_J,
                                                ten_velocity=old.ten_velocity))
        broken = data.replace(**{name: getattr(stale, name) for name in passive.BINDING.writes})
        field = 'qfrc_passive'
    elif fault == 'missing_jacobian':
        missing = transmission.run(model, data.replace(ten_J=np.zeros_like(data.ten_J)))
        broken = data.replace(actuator_moment=missing.actuator_moment)
        broken = actuation.run(model, velocity.run(model, broken))
        field = 'actuator_moment'
    else:
        broken = data.replace(qfrc_applied=data.qfrc_passive + data.qfrc_actuator)
        field = 'qfrc_smooth'
    broken = acceleration.run(model, broken)
    # The planted fault must be reported as a FAIL on that field itself. The message is
    # one string, so pytest shows it whole instead of cutting a long list short.
    with pytest.raises(AssertionError, match=rf'{field}\s+FAIL'):
        _segments(comparison, source, states, broken)
    with pytest.raises(AssertionError, match='smooth_power'):
        _balance(comparison, source, states, broken)
