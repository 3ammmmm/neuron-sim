# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: selected-slot force and frame only.
"""Single-slot contact force witness, independent of contact matching."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.contact.core.contact_force import contact_force

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body><freejoint/><geom name="ball" size=".1"/></body>
  </worldbody>
  <sensor>
    <contact geom1="floor" geom2="ball" data="force normal tangent"/>
    <contact geom1="ball" geom2="floor" data="force normal tangent"/>
  </sensor>
</mujoco>
"""


def contact_force_witness(dtype, *, separated=False):
    """Return the C model, solved C snapshots and corresponding fixed-slot inputs."""
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = []
    for load in ((11.111,) if separated else (11.111, 47.777)):
        source = mujoco.MjData(mjm)
        source.qpos[2] = dtype(.251 if separated else .099)
        source.qfrc_applied[:3] = np.array([2.123, 3.456, -load], dtype=dtype)
        sources.append(source)
    solved = testing.staged(mjm, sources, 'mj_forward')
    model = put_model(mjm)
    return mjm, solved, model, put_data(mjm, solved, model, dtype)


def selected_readings(mjm, model, data):
    """Reconstruct this fixture's two sensor records from its sole possible slot."""
    wrench = contact_force(model, data)
    assert wrench.shape == (data.nenv, 1, 6)
    result = np.zeros((data.nenv, mjm.nsensordata), dtype=wrench.dtype)
    for env in range(data.nenv):
        if data.contact_cand[env, 0] < 0:
            continue
        for sensor, address in enumerate(mjm.sensor_adr):
            force = wrench[env, 0, :3].copy()
            axes = data.contact_frame[env, 0, :2].copy()
            if mjm.sensor_objid[sensor] != data.contact_geom[env, 0, 0]:
                force[2] *= -1
                axes *= -1
            result[env, address:address + 9] = np.concatenate((force, axes.ravel()))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_loaded_contact(dtype):
    mjm, solved, model, data = contact_force_witness(dtype)
    normal = []
    for source in solved:
        assert source.ncon == 1 and source.contact[0].efc_address >= 0
        np.testing.assert_array_equal(source.contact[0].geom, mjm.sensor_objid)
        force = source.sensordata[:3]
        assert force[0] > 0 and np.all(force[1:] != 0)
        normal.append(force[0])
    assert normal[1] > normal[0]
    expected = np.stack([source.sensordata for source in solved])
    testing.assert_fields({'sensordata': selected_readings(mjm, model, data)},
                          {'sensordata': expected}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_separated_contact(dtype):
    mjm, (source,), model, data = contact_force_witness(dtype, separated=True)
    assert source.ncon == source.nefc == 0
    assert data.contact_cand[0, 0] < 0
    np.testing.assert_array_equal(source.sensordata, 0)
    testing.assert_fields({'sensordata': selected_readings(mjm, model, data)},
                          {'sensordata': source.sensordata[None]}, 'sensor_acc', dtype=dtype)
