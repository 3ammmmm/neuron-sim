"""Check position fields against the addressed row of a single C contact."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.constraint.contact_rows.frictionless_position import frictionless_position


def _contact(height, margin, dtype):
    gap = .03125
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 .125"/><body>
      <joint type="slide" axis="0 0 1" frictionloss="1"/>
      <geom name="ball" type="sphere" size=".25"/></body></worldbody>
      <contact><pair geom1="floor" geom2="ball" condim="1" margin="{float(dtype(margin))}" gap="{gap}"/>
      </contact></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[0] = dtype(height)
    mujoco.mj_fwdPosition(model, data)
    assert data.ncon == 1
    contact = data.contact[0]
    address = contact.efc_address
    assert contact.dim == 1 and 0 < address < data.nefc
    assert data.efc_type[address] == mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
    assert data.efc_id[address] == 0
    assert contact.dist < contact.includemargin < model.pair_margin[0] + model.pair_gap[0]
    return contact.dist, contact.includemargin, data.efc_pos[address], data.efc_margin[address]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('states,changed', [
    (((.237, .04), (.263, .04)), 'distance'),
    (((.263, .04), (.263, .075)), 'margin'),
    (((.237, 0),), None),
], ids=['vary-distance', 'vary-margin', 'zero-margin'])
def test_position_fields(states, changed, dtype):
    dist, margin, efc_pos, efc_margin = np.array([_contact(*state, dtype) for state in states]).T
    if changed == 'distance':
        assert dist[0] < 0 < dist[1] and margin[0] == margin[1]
    elif changed == 'margin':
        assert dist[0] == dist[1] and 0 < margin[0] < margin[1]
    pos, row_margin = frictionless_position(dist.astype(dtype), margin.astype(dtype))
    assert_fields({'efc_pos': pos, 'efc_margin': row_margin}, {'efc_pos': efc_pos, 'efc_margin': efc_margin},
                  'constraint_assemble', dtype=dtype)
