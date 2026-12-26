"""Body records against the mass-matrix layout.

A compiled model gives simple bodies diagonal rows; a Sim that declares the centre-of-mass pass has the full
layout, so any body record gives the mass matrix of the model compiled with that record.
"""

import re

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidArgumentError
from neuron_sim.rigid.core.body_override_com_pos import reference
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES, check_records, diagonal_bodies
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.runtime import layout, loader

# ball: a lone free body with its centre of mass at its origin, compiled as simple.
# planar: two slides and a hinge, simple. cart: slides only. wheel: one hinge.
# tagged: like ball but marked simple="false". offset: a free body with an inertial offset.
BODIES = """
<mujoco><worldbody>
  <body name="ball" pos="1 0 .5"><freejoint/><geom size=".1" mass="1"/></body>
  <body name="planar" pos="2 0 .5"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
    <joint type="hinge" axis="0 0 1"/><inertial mass="2" pos="0 0 0" diaginertia=".01 .02 .03"/></body>
  <body name="cart" pos="3 0 .5"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
    <inertial mass="1" pos="0 0 0" diaginertia=".01 .02 .03"/></body>
  <body name="wheel" pos="4 0 .5"><joint type="hinge" axis="0 1 0"/>
    <inertial mass="1" pos="0 0 0" diaginertia=".01 .02 .03"/></body>
  <body name="tagged" pos="5 0 .5" simple="false"><freejoint/>
    <inertial mass="1" pos="0 0 0" diaginertia=".01 .02 .03"/></body>
  <body name="offset" pos="6 0 .5"><freejoint/>
    <inertial mass="1" pos=".1 0 0" diaginertia=".01 .02 .03"/></body>
</worldbody></mujoco>
"""

LONE = """
<mujoco><option gravity="0 0 0"/><worldbody>
  <body name="ball" pos="0 0 1" {simple}><freejoint/>
    <inertial mass="1.5" pos="{pos}" diaginertia=".004 .005 .006"/>
  </body>
</worldbody></mujoco>
"""

REFUSED = re.escape('simple="false"')


@pytest.fixture(scope='module')
def bodies():
    base = mujoco.MjModel.from_xml_string(BODIES)
    return base, loader.put_model(base)


def _id(base, name):
    return mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, name)


def test_diagonal_bodies_are_the_simple_rotating_ones(bodies):
    base, model = bodies
    for name in ('ball', 'planar', 'cart', 'wheel'):
        assert base.dof_simplenum[base.body_dofadr[_id(base, name)]] > 0, name
    assert base.dof_simplenum[base.body_dofadr[_id(base, 'tagged')]] == 0
    found = diagonal_bodies(model)
    assert found.tolist() == sorted([_id(base, 'ball'), _id(base, 'planar')])
    assert found.dtype == np.int32 and not found.flags.writeable
    assert diagonal_bodies(model) is found


def test_model_values_pass(bodies):
    _, model = bodies
    values = model_overrides(model, 2, np.float64)
    check_records(model, values['body_ipos'], values['body_inertia'])


@pytest.mark.parametrize('name', ['ball', 'planar'])
def test_offset_centre_of_mass_is_refused(bodies, name):
    base, model = bodies
    ipos = model_overrides(model, 2, np.float64)['body_ipos']
    ipos[1, _id(base, name), 2] = .1
    with pytest.raises(InvalidArgumentError, match=REFUSED) as error:
        check_records(model, ipos, None)
    assert name in str(error.value)


def test_off_diagonal_inertia_is_refused(bodies):
    base, model = bodies
    inertia = model_overrides(model, 2, np.float64)['body_inertia']
    ball = _id(base, 'ball')
    inertia[0, ball, 0, 1] = inertia[0, ball, 1, 0] = .1 * inertia[0, ball, 0, 0]
    with pytest.raises(InvalidArgumentError, match=REFUSED):
        check_records(model, None, inertia)


def test_other_bodies_and_small_changes_pass(bodies):
    base, model = bodies
    values = model_overrides(model, 2, np.float64)
    for name in ('cart', 'wheel', 'tagged', 'offset'):
        values['body_ipos'][:, _id(base, name)] = (.05, -.02, .1)
        values['body_inertia'][:, _id(base, name), 0, 2] = values['body_inertia'][:, _id(base, name), 2, 0] = .001
    ball = _id(base, 'ball')
    values['body_ipos'][:, ball, 0] = 1e-8
    values['body_inertia'][:, ball] *= 1.7
    values['body_mass'][:, ball] *= 3
    check_records(model, values['body_ipos'], values['body_inertia'])


def test_wrong_shapes_are_left_to_the_caller(bodies):
    _, model = bodies
    check_records(model, np.ones((2, model.nbody + 1, 3)), np.ones((2, model.nbody, 3)))


def test_reference_refuses_an_offset_record(bodies):
    base, model = bodies
    source = mujoco.MjData(base)
    mujoco.mj_kinematics(base, source)
    data = loader.put_data(base, [source], model, dtype=np.float64)
    records = model_overrides(model, 1, np.float64)
    assert set(records) == set(OVERRIDES)
    reference.run(model, data, records)
    records['body_ipos'][0, _id(base, 'ball')] = (0, 0, .1)
    with pytest.raises(InvalidArgumentError, match=REFUSED):
        reference.run(model, data, records)


def _lone(simple, pos=(0, 0, 0), nenv=2, body_override=True):
    xml = LONE.format(simple='simple="false"' if not simple else '', pos=' '.join(map(str, pos)))
    return ns.Sim(xml, nenv, 'cpu', np.float64, options=[ns.rigid.Options(body_override=body_override)])


def _expected_mass(centre, qpos):
    """Dense M of the lone body compiled with its centre of mass at ``centre`` (not simple), at ``qpos``."""
    expected_model = mujoco.MjModel.from_xml_string(LONE.format(simple='', pos=' '.join(map(str, centre))))
    assert not expected_model.dof_simplenum.any()
    expected_data = mujoco.MjData(expected_model)
    expected_data.qpos[:] = qpos
    mujoco.mj_forward(expected_model, expected_data)
    expected = np.zeros((expected_model.nv, expected_model.nv))
    mujoco.mj_fullM(expected_model, expected_data, expected)
    assert np.abs(expected[:3, 3:]).max() > 1e-2
    return expected


def _pose(sim):
    quat = np.array([.9, .2, -.3, .25])
    qpos = np.tile(np.concatenate(([.3, -.2, 1.1], quat / np.linalg.norm(quat))), (sim.nenv, 1)).astype(sim.dtype)
    sim.write(qpos=qpos)
    sim.forward()
    return qpos[0], layout.table(None)['M'].get(sim._model, sim.read('M')['M'])


def test_attach_gives_the_full_layout(bodies):
    """The layout of a Sim with the pass declared is the one of the model with every body simple="false"."""
    base, _ = bodies
    sim = ns.Sim(BODIES, 2, 'cpu', np.float64, options=[ns.rigid.Options(body_override=True)])
    full = mujoco.MjModel.from_xml_string(
        BODIES.replace(' simple="false"', '').replace('<body name=', '<body simple="false" name='))
    assert base.nC < full.nC and not full.dof_simplenum.any()
    model = sim._model
    assert model.nC == full.nC and not model.dof_simplenum.any()
    for name in ('M_rownnz', 'M_rowadr', 'M_colind', 'mapM2D', 'mapD2M', 'mapM2M'):
        np.testing.assert_array_equal(getattr(model, name), getattr(full, name), err_msg=name)
    assert diagonal_bodies(model).size == 0
    assert sim.read('M', 'qLD')['M'].shape == (2, full.nC)
    sim.reset()
    sim.step()
    assert sim.read('qLD')['qLD'].shape == (2, full.nC)


def test_a_forward_before_attach_keeps_its_mass_matrix():
    """M placed before the pass is declared moves to the new layout with its values; the new entries are zero."""
    sim = ns.Sim(LONE.format(simple='', pos='0 0 0'), 2, 'cpu', np.float64)
    sim.forward()
    before = layout.table(None)['M'].get(sim._model, sim.read('M')['M'])
    compiled = sim._model.nC
    sim.attach(ns.rigid.Options(body_override=True))
    assert sim._model.nC > compiled
    after = layout.table(None)['M'].get(sim._model, sim.read('M')['M'])
    np.testing.assert_array_equal(after, before)


def test_write_moves_a_simple_body_centre_of_mass():
    """A simple body's centre of mass written through the override couples translation and rotation."""
    centre = (.02, -.01, .1)
    sim = _lone(simple=True)
    solver = sim.solver('rigid')
    tables = solver.read(*OVERRIDES)
    tables['body_ipos'][:, 1] = centre
    solver.write(**tables)
    np.testing.assert_array_equal(solver.read('body_ipos')['body_ipos'], tables['body_ipos'])
    qpos, mass = _pose(sim)
    expected = _expected_mass(centre, qpos)
    for row in mass:
        np.testing.assert_allclose(row, expected, rtol=1e-10, atol=1e-12)


def test_attach_takes_an_offset_initial_array():
    """An initial body_ipos that moves a simple body's centre of mass is used as given."""
    centre = (0, .03, .1)
    offset = np.zeros((2, 2, 3))
    offset[:, 1] = centre
    sim = _lone(simple=True, body_override={'body_ipos': offset})
    qpos, mass = _pose(sim)
    expected = _expected_mass(centre, qpos)
    for row in mass:
        np.testing.assert_allclose(row, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('simple', [True, False])
def test_full_layout_mass_matches_the_recompiled_model(simple):
    """With or without simple="false" the moved centre of mass gives the mass matrix of the compiled model."""
    centre = (.02, -.01, .1)
    sim = _lone(simple=simple)
    solver = sim.solver('rigid')
    tables = solver.read(*OVERRIDES)
    tables['body_ipos'][:, 1] = centre
    solver.write(**tables)
    qpos, mass = _pose(sim)
    expected = _expected_mass(centre, qpos)
    for row in mass:
        np.testing.assert_allclose(row, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.simulator
def test_simulator_moves_a_simple_body_centre_of_mass():
    """The simulator kernels read the full layout of the attached model."""
    centre = (.02, -.01, .1)
    xml = LONE.format(simple='', pos='0 0 0')
    sim = ns.Sim(xml, 2, 'simulator', np.float32, options=[ns.rigid.Options(body_override=True)])
    solver = sim.solver('rigid')
    tables = solver.read(*OVERRIDES)
    tables['body_ipos'][:, 1] = centre
    solver.write(**tables)
    qpos, mass = _pose(sim)
    expected = _expected_mass(centre, qpos)
    for row in mass:
        np.testing.assert_allclose(row, expected, rtol=1e-4, atol=1e-5)
