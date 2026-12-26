"""equality_violation as a query: per-equality errors of the solved rows, by name or id, without changing the Sim."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import OutOfRangeError, UnknownNameError
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_equality_violation import GLUE, LOCK, OFF, PIN, ROWS, XML

FIELDS = ('efc_pos', 'efc_type', 'efc_id', 'efc_active')
NEQ = 4


def stepped(nenv=2, device='cpu', steps=20):
    """The equality model after ``steps`` steps from rest, with its rows brought up to date."""
    sim = ns.Sim(XML, nenv, device)
    sim.step(steps)
    sim.forward()
    return sim


def qpos_address(joint):
    model = mujoco.MjModel.from_xml_string(XML)
    return int(model.jnt_qposadr[model.joint(joint).id])


@pytest.mark.parametrize('device', ['cpu', pytest.param('simulator', marks=pytest.mark.simulator)])
def test_query_matches_the_reference_on_the_read_rows(device):
    sim = stepped(2, device)
    state = sim.read(*FIELDS)
    result = sim.query('equality_violation')
    assert set(result) == {'position', 'rotation', 'rows'}
    for name in ('position', 'rotation', 'rows'):
        assert result[name].shape == (2, NEQ), name
    assert result['position'].dtype == result['rotation'].dtype == np.float32
    assert result['rows'].dtype == np.int32
    np.testing.assert_array_equal(result['rows'], np.tile(ROWS, (2, 1)))
    eq_type = mujoco.MjModel.from_xml_string(XML).eq_type.astype(np.int32)
    direct = ops.reference('equality_violation')(*(state[name] for name in FIELDS), eq_type)
    for name in ('position', 'rotation', 'rows'):
        np.testing.assert_array_equal(result[name], direct[name], err_msg=name)
    assert np.all(result['rotation'][:, [PIN, LOCK, OFF]] == 0)
    for name, value in sim.read(*FIELDS).items():
        np.testing.assert_array_equal(value, state[name], err_msg=name)


def test_names_and_ids_in_eq_ids():
    sim = stepped()
    full = sim.query('equality_violation')
    cases = {
        ('lock', 'pin'): [LOCK, PIN],
        ('glue', PIN, np.int64(LOCK)): [GLUE, PIN, LOCK],
        'glue': [GLUE],
        LOCK: [LOCK],
        (): [],
    }
    for eq_ids, columns in cases.items():
        result = sim.query('equality_violation', eq_ids=eq_ids)
        for name in ('position', 'rotation', 'rows'):
            assert result[name].shape == (2, len(columns)), (eq_ids, name)
            np.testing.assert_array_equal(result[name], full[name][:, columns], err_msg=f'{eq_ids} {name}')
    with pytest.raises(UnknownNameError):
        sim.query('equality_violation', eq_ids=['nope'])
    with pytest.raises(OutOfRangeError):
        sim.query('equality_violation', eq_ids=[NEQ])


def test_inactive_equality_has_no_rows():
    sim = stepped()
    active = sim.read('eq_active')['eq_active']
    assert not active[:, OFF].any()
    assert sim._adapter is None          # eq_active is not writable: set the cpu batch
    sim._data.eq_active[1, PIN] = False
    sim.forward()
    assert not sim.read('eq_active')['eq_active'][1, PIN]
    result = sim.query('equality_violation')
    np.testing.assert_array_equal(result['rows'][0], ROWS)
    np.testing.assert_array_equal(result['rows'][1], (0, 6, 1, 0))
    assert result['position'][1, PIN] == 0
    assert result['position'][0, OFF] == result['position'][1, OFF] == 0


# Two boxes resting on a floor and pinned together: equality 0 shares the batch with active contact rows.
FLOOR = '''<mujoco><option timestep=".002" cone="pyramidal"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body name="a" pos="0 0 .049"><freejoint/><geom type="box" size=".1 .05 .05" mass="1"/></body>
    <body name="b" pos=".3 0 .049"><freejoint/><geom type="box" size=".1 .05 .05" mass="1"/></body>
  </worldbody>
  <equality><connect name="pin" body1="a" body2="b" anchor=".15 0 0"/></equality>
</mujoco>'''


def test_contact_rows_are_not_equality_rows():
    sim = ns.Sim(FLOOR, 2, 'cpu')
    sim.step(20)
    assert sim._adapter is None          # eq_active is not writable: set the cpu batch
    sim._data.eq_active[1, 0] = False
    sim.forward()
    layout = make_constraint_layout(sim._model)
    state = sim.read('efc_pos', 'efc_active')
    contact = layout.efc_type >= ConstraintType.CONTACT_FRICTIONLESS
    assert state['efc_active'][:, contact].any(axis=1).all()          # both environments touch the floor
    pin = (layout.efc_type == ConstraintType.EQUALITY) & (layout.efc_id == 0)
    assert pin.sum() == 3
    result = sim.query('equality_violation')
    np.testing.assert_array_equal(result['rows'], [[3], [0]])
    expected = np.sqrt(np.square(state['efc_pos'][0, pin].astype(np.float64)).sum())
    np.testing.assert_allclose(result['position'][0, 0], expected, rtol=1e-6)
    assert result['position'][1, 0] == 0
    assert np.all(result['rotation'] == 0)


def test_perturbed_state_has_a_larger_error():
    sim = stepped(1, steps=50)
    solved = sim.query('equality_violation')
    qpos = sim.read('qpos')['qpos']
    b, c, hinge = qpos_address('b_free'), qpos_address('c_free'), qpos_address('hinge')
    qpos[0, b] += .2                                                  # move box b away from the pin
    qpos[0, c + 3:c + 7] = (np.cos(.25), 0, 0, np.sin(.25))           # turn the welded ball by 0.5 rad
    qpos[0, hinge] += .5                                              # turn the locked hinge
    sim.write(qpos=qpos)
    sim.forward()
    perturbed = sim.query('equality_violation')
    assert perturbed['position'][0, PIN] > solved['position'][0, PIN] + .1
    assert perturbed['rotation'][0, GLUE] > solved['rotation'][0, GLUE] + .1
    assert perturbed['position'][0, LOCK] > solved['position'][0, LOCK] + .1
    np.testing.assert_array_equal(perturbed['rows'], solved['rows'])


def test_equality_violation_is_not_a_term():
    from neuron_sim import constraint

    sim = ns.Sim(XML)
    with pytest.raises(ValueError, match='sim.query'):
        sim.attach(constraint.Options(terms=('equality_violation',)))
