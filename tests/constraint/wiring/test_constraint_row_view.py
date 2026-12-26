"""constraint_row_view as a query: rows and forces of chosen sources in the stepped state, without changing it."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_constraint_row_view import _reference_check

XML = '''<mujoco><option timestep=".00390625" cone="pyramidal"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="0 0 .12"><joint type="slide" axis="1 0 0" range="-.001 .001"/>
      <joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
      <geom type="box" size=".125 .125 .125" mass="1"/></body>
  </worldbody></mujoco>'''
FIELDS = ('efc_type', 'efc_id', 'efc_force', 'efc_J', 'efc_active')


def stepped(nenv, device='reference'):
    """A box pressed into the floor and pushed against a joint limit, after four steps."""
    sim = Sim(XML, nenv, device)
    sim.write(qvel=np.tile(np.float32([.5, 0, 0]), (nenv, 1)))
    sim.step(4)
    return sim


def row_keys(sim, nenv):
    """``efc_type`` and ``efc_id`` of every row slot from the model's fixed row layout, ``(nenv, nefc)``.

    The keys are a property of the model; a Sim does not write the keys of its contact slots.
    """
    layout = make_constraint_layout(sim._model)
    return {name: np.ascontiguousarray(np.broadcast_to(getattr(layout, name), (nenv, layout.nefc_max)))
            for name in ('efc_type', 'efc_id')}


def sources(state):
    """Every (type, id) pair with an active row in environment zero."""
    active = state['efc_active'][0]
    pairs = np.stack((state['efc_type'][0][active], state['efc_id'][0][active]), axis=-1)
    return np.unique(pairs, axis=0).astype(np.int32)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_constraint_row_view_query(device):
    nenv, capacity = 3, 4
    sim = stepped(nenv, device)
    before = sim.read(*FIELDS)
    state = {**before, **row_keys(sim, nenv)}
    pairs = sources(state)
    assert len(pairs)
    result = sim.query('constraint_row_view', sources=pairs, capacity=capacity)
    contact = pairs[:, 0] == ConstraintType.CONTACT_PYRAMIDAL
    assert contact.any()
    assert np.all(result.count[0, contact] > 0)      # the floor contacts are found under their own slots
    width = state['efc_J'].shape[1]
    direct = ops.reference('constraint_row_view')(state['efc_type'], state['efc_id'], np.full(nenv, width, np.int32),
                                                   state['efc_force'], state['efc_J'], pairs, capacity,
                                                   efc_active=state['efc_active'])
    for name in ('row', 'count', 'overflow', 'efc_force'):
        np.testing.assert_array_equal(getattr(result, name), getattr(direct, name), err_msg=name)
    for name in ('contribution', 'qfrc_constraint'):
        expected = getattr(direct, name)
        if device == 'reference':
            np.testing.assert_array_equal(getattr(result, name), expected, err_msg=name)
        else:
            _reference_check(getattr(result, name), expected, np.abs(expected.astype(np.float64)))
    for name, value in sim.read(*FIELDS).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_constraint_row_view_is_not_a_term():
    from neuron_sim import constraint

    sim = stepped(1)
    with pytest.raises(ValueError, match='sim.query'):
        sim.attach(constraint.Options(terms=('constraint_row_view',)))
