# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched torque-only records.
"""Trace single-pair CONTACT readings back to solved elliptic rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor import reference as _sensor
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType


def _scene(dim, loss):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="elliptic" jacobian="dense"/>
      <default><geom condim="{dim}" friction="1 .25 .125" contype="1" conaffinity="2"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" contype="2" conaffinity="1"/>
        <body pos="-.5 0 .25"><freejoint/><geom name="left" size=".25" mass="1"/></body>
        <body pos=".5 0 .25"><freejoint/><geom name="right" size=".25" mass="1"/></body>
        <body><joint type="slide" frictionloss="{loss}"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
      </worldbody>
      <sensor>
        <clock/>
        <contact geom1="floor" geom2="right" data="torque" reduce="none"/>
        <contact geom1="left" geom2="floor" data="torque" reduce="none"/>
        <clock/>
        <contact geom1="floor" geom2="left" data="torque" reduce="none"/>
        <contact geom1="right" geom2="floor" data="torque" reduce="none"/>
      </sensor>
    </mujoco>''')


def _write_torque(model, data, wrench):
    sensors = table(model, (SensorType.CONTACT,))
    selected = match(sensors, data.contact_geom, data.contact_cand >= 0)
    assert np.all(selected.sum(axis=2) <= 1)
    reverse = flip(sensors, data.contact_geom, selected)
    env, sensor, slot = np.nonzero(selected)
    torque = np.zeros((*selected.shape[:2], 3), dtype=data.dtype)
    torque[env, sensor] = wrench[env, slot, 3:]
    torque[reverse.any(axis=2), 2] *= -1
    return _sensor.put(data, sensors, torque.reshape(data.nenv, -1))


def _rows(model, data, solved, mappings, dim, prefix):
    addresses = make_constraint_layout(model).contact_efc_address
    forces = np.full_like(data.efc_force, np.nan)
    for env, source in enumerate(solved):
        mapping = mappings[env]
        assert set(mapping) == set(np.flatnonzero(data.contact_cand[env] >= 0))
        assert sorted(mapping.values()) == list(range(source.ncon))
        assert source.nf == prefix and source.nefc == prefix + dim * source.ncon
        np.testing.assert_array_equal(source.efc_type[:prefix], int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))
        active = np.flatnonzero(data.efc_active[env])
        np.testing.assert_array_equal(data.efc_type[env, active], source.efc_type)
        np.testing.assert_array_equal(data.efc_id[env, active[:prefix]], source.efc_id[:prefix])
        for slot, index in mapping.items():
            contact = source.contact[index]
            assert data.contact_dim[env, slot] == contact.dim == dim
            assert contact.efc_address == prefix + index * dim
            rows = contact.efc_address + np.arange(dim)
            fixed = addresses[slot] + np.arange(dim)
            np.testing.assert_array_equal(active[rows], fixed)
            np.testing.assert_array_equal(data.efc_id[env, fixed], slot)
            np.testing.assert_array_equal(source.efc_id[rows], index)
            np.testing.assert_array_equal(source.efc_type[rows], int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC))
        source.efc_force[:] = source.efc_force.astype(data.dtype)
        forces[env, active] = source.efc_force
    return data.replace(efc_force=forces)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('loss', [0, .25])
@pytest.mark.parametrize('nenv', [1, 3])
def test_torque_rows(monkeypatch, dtype, dim, loss, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, loss)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for heights in [(.213, .213), (.4, .213), (.4, .4)][:nenv]:
        state = mujoco.MjData(mjm)
        state.qpos[[2, 9]] = np.array(heights, dtype=dtype)
        if heights[1] < .25:
            state.qvel[:] = np.array([.17, -.23, -.12, .31, -.53, .67,
                                      .17, -.23, -.12, .31, -.53, -.67, .27], dtype=dtype)
        sources.append(state)
    inputs = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_fwdKinematics'), model, dtype)
    data = constraint_assemble.run(model, contact_assemble.run(model, inputs))
    solved = testing.staged(mjm, sources, 'mj_forward')
    assert [state.ncon for state in solved] == [2, 1, 0][:nenv]
    refs = [mjref.contacts(mjm, state) for state in solved]
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)
                  for state, ref in zip(solved, refs, strict=True)]
    paired = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                    metrics.Tolerances.load(), np.dtype(dtype).name, dtype, replay=replay)
    for result in paired.results:
        assert result.ok, result.line()

    data = _rows(model, data, solved, paired.slot_to_mj, dim, int(loss > 0))
    wrench = contact_force(model, data)
    np.testing.assert_array_equal(wrench[data.contact_cand < 0], 0)
    for env, source in enumerate(solved):
        source.sensordata[:] = 17
        mujoco.mj_sensorAcc(mjm, source)
        for slot, index in paired.slot_to_mj[env].items():
            expected = np.empty(6)
            mujoco.mj_contactForce(mjm, source, index, expected)
            np.testing.assert_array_equal(wrench[env, slot], expected)
            assert np.all(expected[3:dim] != 0)
            np.testing.assert_array_equal(expected[dim:], 0)
    first, second = wrench[0, list(paired.slot_to_mj[0])]
    testing.assert_fields({'efc_force': first[:3]}, {'efc_force': second[:3]}, 'forward', dtype=dtype)
    if dim > 3:
        assert first[3] * second[3] < 0

    seeded = data.replace(sensordata=np.full_like(data.sensordata, 17))
    actual = _write_torque(model, seeded, wrench).sensordata
    expected = np.stack([source.sensordata for source in solved])
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
