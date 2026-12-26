"""A cable tied to a rigid body keeps its tie point when the body's centre of mass is drawn per environment.

The mount anchors are measured from the model's centre of mass and the step places them from ``xipos``. Under
a centre-of-mass pass (``ns.randomize.Options(com=...)``) ``xipos`` follows the drawn record, so the host step
shifts each anchor by the drawn offset: the tie point stays where the cable was attached. Without that shift a
free box would settle with the cable end held 0.02 m off the tie point. On device "trainium" the link is
refused next to a centre-of-mass pass. The slider table of the link (``Options(link, slider=...)``) follows the
records the same way, and its inverse masses and inertias are carried to the record ones.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.io.randomization.randomize_com_entry.static import BINDING as RANDOMIZE_COM
from neuron_sim.runtime import plan

OFFSET = 0.02
COM = ((OFFSET, OFFSET), (0.0, 0.0), (0.0, 0.0))


def _gaps(options=()):
    """Attachment gaps after 50 steps of a pinned cable tied to a free box, without gravity."""
    scene = ns.Scene(dt=1e-3, gravity=(0.0, 0.0, 0.0), options=list(options))
    scene.add_box((0.05, 0.05, 0.05), name='crate', pos=(0.5, 0.0, 1.0), mass=0.5)
    rope = scene.add_deformable('cable', nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name='rope',
                                material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4,
                                                  linear_density=0.1),
                                resolution=0.1, pin=[0], attach=[([5], 'crate')])
    scene.build(nenv=2, device='simulator')
    scene.step(50)
    gaps, = rope.attachment_gaps()
    return gaps


@pytest.mark.simulator
def test_drawn_centre_of_mass_keeps_the_tie_point():
    plain = _gaps()
    drawn = _gaps([ns.randomize.Options(com=COM)])
    assert np.isfinite(drawn).all()
    assert plain.max() < 0.25 * OFFSET
    assert drawn.max() < 0.25 * OFFSET, 'the tie point moved with the drawn centre of mass'
    np.testing.assert_allclose(drawn, plain, atol=0.1 * OFFSET)


def _model(declared):
    items = (plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos'),) if declared else ()
    return SimpleNamespace(stat={plan.EXTENSION_KEY: items})


@pytest.mark.simulator
def test_trainium_refuses_a_centre_of_mass_pass():
    from neuron_sim.coupling.cable_rigid import cable_rigid_resident as resident

    with pytest.raises(UnsupportedSettingError, match='cable-rigid'):
        resident._refuse_com_pass(_model(True))
    resident._refuse_com_pass(_model(False))


def _turn(axis, angle):
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def _slider_case(declared):
    """One environment, the world and one body, and a slider table with one slot on the body and one on none.

    The body's record has another mass, centre of mass and a full central inertia; ``cinert`` is built from it
    about a subtree centre of mass away from the body, as the centre-of-mass pass builds it.
    """
    from neuron_sim.primitives.vector_math.reference import quat_to_mat

    model = _model(declared)
    model.nbody = 2
    model.body_mass = np.array([0.0, 1.5])
    model.body_ipos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    model.body_iquat = np.array([[1.0, 0.0, 0.0, 0.0], _turn((0, 0, 1), 0.3)])
    model.body_inertia = np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 0.4]])
    quat = np.array([[1.0, 0.0, 0.0, 0.0], _turn((1, 2, 3), 0.7)])
    turn = quat_to_mat(quat[1])
    mass, ipos = 3.0, np.array([0.13, -0.02, 0.01])
    central = np.array([[0.5, 0.05, 0.0], [0.05, 0.6, 0.02], [0.0, 0.02, 0.7]])
    xpos = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    xipos = xpos.copy()
    xipos[1] += turn @ ipos
    offset = xipos[1] - np.array([0.4, 1.5, 2.0])
    world = turn @ central @ turn.T
    about = world + mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    cinert = np.zeros((1, 2, 10))
    cinert[0, 1] = [*about[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)], *(mass * offset), mass]
    data = SimpleNamespace(xpos=xpos[None], xipos=xipos[None], xquat=quat[None], cinert=cinert)
    frame = quat_to_mat(model.body_iquat[1])
    model_world = turn @ (frame * model.body_inertia[1]) @ frame.T @ turn.T
    inverse = np.zeros((1, 2, 3, 3))
    inverse[0, 1] = np.linalg.inv(model_world)
    table = dict(body_id=np.array([[1, -1]]), anchor=np.array([[[0.02, 0.03, -0.01], [0.5, 0.5, 0.5]]]),
                 body_inv_mass=np.array([[0.0, 1 / 1.5]]), inv_inertia=inverse)
    expected = dict(ipos=ipos, mass=mass, inertia=np.linalg.inv(world), turn=turn)
    return model, data, table, expected


def test_slider_table_follows_the_records():
    """Under a centre-of-mass pass the slider anchors keep their tie points on the bodies and a table that holds
    the model's inverse mass and inertia holds the record's; a slot on no body keeps its anchor."""
    model, data, table, expected = _slider_case(True)
    result = cable_rigid_step._record_slider(model, data, table)
    anchor = result['anchor'][0, 0]
    np.testing.assert_allclose(anchor, table['anchor'][0, 0] + model.body_ipos[1] - expected['ipos'], atol=1e-12)
    np.testing.assert_allclose(data.xipos[0, 1] + expected['turn'] @ anchor,
                               data.xpos[0, 1] + expected['turn'] @ (model.body_ipos[1] + table['anchor'][0, 0]),
                               atol=1e-12)
    np.testing.assert_array_equal(result['anchor'][0, 1], table['anchor'][0, 1])
    np.testing.assert_allclose(result['body_inv_mass'], [[0.0, 1 / expected['mass']]], rtol=1e-12)
    np.testing.assert_allclose(result['inv_inertia'][0, 1], expected['inertia'], rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(result['inv_inertia'][0, 0], 0)
    assert result['body_id'] is table['body_id']


def test_slider_table_keeps_an_immovable_body():
    """Zero inverse mass and inertia (an immovable body) stay zero under the records."""
    model, data, table, _ = _slider_case(True)
    table = dict(table, body_inv_mass=np.zeros((1, 2)), inv_inertia=np.zeros((1, 2, 3, 3)))
    result = cable_rigid_step._record_slider(model, data, table)
    np.testing.assert_array_equal(result['body_inv_mass'], 0)
    np.testing.assert_array_equal(result['inv_inertia'], 0)


def test_slider_table_without_a_centre_of_mass_pass_is_the_table():
    model, data, table, _ = _slider_case(False)
    assert cable_rigid_step._record_slider(model, data, table) is table
