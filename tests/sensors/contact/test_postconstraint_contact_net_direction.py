"""Compare both outputs with C, then check the contact wrench sensor direction identity."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.postconstraint.test_contact_wrench_sensor import XML, _solve

BALL = '''<mujoco><option cone="{cone}" gravity="0 0 0"/><worldbody>
  <geom name="floor" type="plane" size="2 2 .125"/>
  <geom type="plane" size="2 2 .125" pos="0 0 -4"/>
  <geom name="box" type="box" size="1 1 .0625" pos="0 0 {height}" condim="{dim}"/>
  <body pos="0 0 .125"><freejoint/><geom name="ball" size=".15625"/></body>
</worldbody><sensor>
  <contact geom2="ball" reduce="netforce" data="force"/>
  <contact geom1="ball" reduce="netforce" data="force"/>
  <contact geom1="floor" geom2="ball" reduce="netforce" data="force"/>
  <contact geom1="box" geom2="ball" reduce="netforce" data="force"/>
  <clock/>
</sensor></mujoco>'''


def _states(cone, case, dtype, nenv):
    if case in ('single', 'full'):
        mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone))
        return mjm, [_solve(mjm, dtype, 1 if case == 'single' else 2)]
    cancel = case == 'cancel'
    xml = BALL.format(cone=cone, height=.3125 if cancel else -.0625, dim=3 if cancel else 4)
    mjm = mujoco.MjModel.from_xml_string(xml)
    solved = mujoco.MjData(mjm)
    if not cancel:
        solved.qvel[:3] = np.asarray([.31, -.19, -.23], dtype=dtype)
    mujoco.mj_forwardSkip(mjm, solved, mujoco.mjtStage.mjSTAGE_NONE, 1)
    np.testing.assert_array_equal(solved.contact.geom, [[0, 3], [3, 2]])
    for field in (solved.contact.frame, solved.contact.pos, solved.contact.dist, solved.contact.friction,
                  solved.efc_force, solved.xipos, solved.subtree_com):
        field[:] = field.astype(dtype)
    loaded = copy.copy(solved)
    loaded.xfrc_applied[1] = (7, -11, 13, -2, 3, 5)
    empty = mujoco.MjData(mjm)
    empty.qpos[2] = 2
    mujoco.mj_forwardSkip(mjm, empty, mujoco.mjtStage.mjSTAGE_NONE, 1)
    assert empty.ncon == 0
    cases = (solved, loaded, empty)
    states = [cases[index % len(cases)] for index in range(nenv)]
    states[-1] = copy.copy(loaded)
    states[-1].xfrc_applied[1] *= -2
    return mjm, states


def _references(monkeypatch, cone, case, dtype, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, states = _states(cone, case, dtype, nenv)
    model = loader.put_model(mjm).cast(dtype)
    for state in states:
        mujoco.mj_rnePostConstraint(mjm, state)
        mujoco.mj_sensorAcc(mjm, state)
    frame = loader.put_data(mjm, states, model, dtype)
    contacts = [mjref.contacts(mjm, state) for state in states]
    match = metrics.match_contacts(
        mjm, contacts, loader.get_data(model, frame), 'contact_assemble', metrics.Tolerances.load(),
        np.dtype(dtype).name, dtype, replay=[metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, records)
                                           for state, records in zip(states, contacts, strict=True)])
    for result in match.results:
        assert result.ok, result.line()
    for mapping, state in zip(match.slot_to_mj, states, strict=True):
        assert sorted(mapping.values()) == list(range(state.ncon))
    if case == 'add':
        assert set(match.slot_to_mj[0]) == {0, 2}
    if case == 'full':
        assert np.all(frame.contact_cand >= 0)
    expected = (np.stack([state.cfrc_ext for state in states]), np.stack([state.sensordata for state in states]))
    sensor = expected[1]
    if nenv > 1:
        assert np.any(sensor[0, 6:9]) and np.any(sensor[0, 9:12])
        np.testing.assert_array_equal(sensor[0], sensor[1])
        np.testing.assert_array_equal(sensor[2], 0)
    if case == 'cancel':
        np.testing.assert_array_equal(sensor[0, :6], 0)
    else:
        assert np.any(sensor[0, :3]) and np.any(expected[0][0, 1, :3])
    initial = np.full_like(frame.sensordata, np.nan)
    if nenv > 1:
        initial[:, -1] = 37
    frame = frame.replace(sensordata=initial, cfrc_ext=np.full_like(frame.cfrc_ext, np.nan))
    contact = postconstraint_contact_wrench(model, frame, contact_force(model, frame))
    user = np.zeros_like(contact)
    user[:, 1, :3] = frame.xfrc_applied[:, 1, 3:]
    user[:, 1, 3:] = frame.xfrc_applied[:, 1, :3]
    numpy_ref = (contact + user, contact_netforce_writeback.run(model, frame).sensordata)
    _check(numpy_ref, expected, frame)
    return model, frame, expected, numpy_ref


def _check(outputs, reference, frame):
    body, sensor = outputs
    testing.assert_fields({'cfrc_ext': body}, {'cfrc_ext': reference[0]}, 'rne_postconstraint', dtype=frame.dtype)
    written = slice(None, -1 if frame.nenv > 1 else None)
    testing.assert_fields({'sensordata': sensor[:, written]}, {'sensordata': reference[1][:, written]},
                          'sensor_acc', dtype=frame.dtype)
    contact = body[:, 1, 3:] - frame.xfrc_applied[:, 1, :3]
    testing.assert_fields({'sensordata': np.concatenate((contact, -contact), axis=1)},
                          {'sensordata': reference[1][:, :6]}, 'sensor_acc', dtype=frame.dtype)
    if frame.nenv > 1:
        np.testing.assert_array_equal(sensor[0], sensor[1])
        np.testing.assert_array_equal(sensor[:, -1], frame.sensordata[:, -1])
        assert np.all(body[0, 1] != body[1, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('case,nenv', [('single', 1), ('full', 1), ('add', 129), ('cancel', 7)])
@pytest.mark.parametrize('backend', ['float64', pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_direction(monkeypatch, tmp_path, backend, case, nenv, cone):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.contact import postconstraint_contact_net_direction as device

    dtype = np.float64 if backend == 'float64' else np.float32
    model, frame, expected, numpy_ref = _references(monkeypatch, cone, case, dtype, nenv)
    if backend == 'float64':
        return
    kernel = device.build(model, (nenv + 127) // 128)
    args, = kernel.batches(frame)
    if backend == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, seconds, opcodes = compile_program(kernel, args, tmp_path)
    actual = tuple(value.reshape(-1, *ref.shape[1:])[:nenv] for value, ref in zip(result, expected, strict=True))
    for reference in (expected, numpy_ref):
        _check(actual, reference, frame)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['ignore_flip', 'include_user'])
def test_reject_wrong_direction(monkeypatch, fault):
    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.contact import postconstraint_contact_net_direction as device

    model, frame, expected, _ = _references(monkeypatch, 'elliptic', 'add', np.float32, 7)
    if fault == 'ignore_flip':
        def forward_only(cx, sensors, geom, selected, geom_source=None):
            mask = cx.temp(*selected.shape)
            cx.issue('fill', mask, mask, 0.)
            return mask

        monkeypatch.setattr(_contact_sensor_flip, 'emit', forward_only)
    else:
        original = device.emit

        def include_user(cx, model):
            contact = original(cx, model)
            for axis in range(3):
                dest = cx.fields['sensordata'].rows(axis, 1)
                cx.issue('add', dest, dest, cx.fields['xfrc_applied'].rows(1, 1).cols(axis))
            return contact

        monkeypatch.setattr(device, 'emit', include_user)
    with _testing.simulator_only():
        result = device.build(model).simulate(frame)
    with pytest.raises(AssertionError, match='sensordata:'):
        _check((result.cfrc_ext, result.sensordata), expected, frame)


@pytest.mark.simulator
def test_postconstraint_segment_keeps_cfrc_ext():
    """A frame acceleration sensor puts rne_postconstraint in the step; the kernel then writes only sensordata."""
    from neuron_sim.sensors.contact import postconstraint_contact_net_direction as device

    plain = BALL.format(cone='elliptic', height=-.0625, dim=4)
    force = plain.replace('<geom name="ball" size=".15625"/>', '<geom name="ball" size=".15625"/><site name="s"/>')
    force = force.replace('<clock/>', '<clock/><force site="s"/>')
    contact_only = device.build(loader.put_model(mujoco.MjModel.from_xml_string(plain)))
    assert contact_only.output_names == ('cfrc_ext', 'sensordata')
    sensors_only = device.build(loader.put_model(mujoco.MjModel.from_xml_string(force)))
    assert sensors_only.output_names == ('sensordata',)
    assert not {'xfrc_applied', 'xipos', 'subtree_com', 'contact_pos'} & set(sensors_only.input_names)
