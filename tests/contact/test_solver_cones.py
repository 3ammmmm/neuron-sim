"""contact.Options(cones=...): cones attach before the step, and are refused when they change the contact slots."""

import numpy as np
import pytest

from neuron_sim import contact
from neuron_sim.sim import Sim
from tests.contact.hfield.test_hfield_convex_window import _CONE_XML, _FIELD_POSE

PLANE = '''<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
  <body name="cone" pos="0 0 .3"><freejoint/><geom name="cone" type="box" size=".1 .1 .2"/></body>
</worldbody></mujoco>'''


def field(declared=False):
    """Boxes "cone" (geom 1) and "plain" over a 9 x 11 height field "ground"; the cone declared in MJCF or not."""
    custom = '<custom><numeric name="neuron_sim_cones" data="1 3"/></custom>' if declared else ''
    return _CONE_XML.replace('CUSTOM', custom).replace('FIELD', _FIELD_POSE)


def test_cone_on_a_plane_attaches_and_steps():
    sim = Sim(PLANE, 2, 'reference', np.float64)
    built = sim._model
    sim.attach(contact.Options(cones=(contact.Cone(1, .1, .4, 3),)))
    assert sim._model is not built and sim._model.cone_axis[1] == 3
    sim.step()


def test_cone_over_a_large_height_field_is_refused():
    sim = Sim(field(), 2, 'reference', np.float64)
    built = sim._model
    with pytest.raises(ValueError, match="box 'cone' over height field 'ground'.*neuron_sim_cones"):
        sim.attach(contact.Options(cones=(contact.Cone(1, .1, .4, 3),)))
    assert sim._model is built
    sim.step()


def test_cone_declared_in_the_model_steps_over_a_large_height_field():
    sim = Sim(field(declared=True), 2, 'reference', np.float64)
    sim.attach(contact.Options())
    sim.step()
