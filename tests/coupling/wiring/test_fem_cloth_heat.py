"""fem_cloth_heat switched on in the fem-cloth link, against the reference on the same state."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.solver import Link, Options
from neuron_sim.sim import Sim
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case as cloth_case
from tests.coupling.wiring.test_cable_rigid_heat import temperatures
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.support.cases.cloth_attachment_reference import DT

XML = f'<mujoco><option timestep="{DT}" gravity="0 0 0"/><worldbody/></mujoco>'
PARAMETERS = dict(seam=dict(stiffness=1.5, rate=0., strength=1.), lame_lambda=0., lame_mu=0., bending_stiffness=0.)


def link_sim(count, **options):
    """A Sim with the fem-cloth link of the FEM and cloth unit cases, attached with ``options``."""
    mesh, data = fem_case(count)
    data.temperature[:] = temperatures(count, data.temperature.shape[1], 290)
    panel, frames = cloth_case(count, True)
    snapshot = frames[0][0]
    sim = Sim(XML, count, 'reference')
    sim.attach(Options(Link('fem', 'cloth', mesh=mesh, data=data, panel=panel, snapshot=snapshot, **PARAMETERS),
                       **options))
    return sim, snapshot


@pytest.mark.simulator
def test_fem_cloth_heat():
    _, snapshot = link_sim(3)
    nodes = snapshot.position.shape[1]
    constants = dict(fem_nodes=np.array([[3, 1, 5]]), fem_weights=np.array([.25, .25, .5], np.float32),
                     cloth_nodes=snapshot.faces[0, :1], cloth_weights=np.array([.5, .25, .25], np.float32),
                     fem_capacity=2., cloth_capacity=1., conductance=.5)
    temperature = dict(cloth=temperatures(3, nodes, 310))
    plain, _ = link_sim(3, temperature=temperature)
    heated, _ = link_sim(3, temperature=temperature, terms=(ops.Use('fem_cloth_heat', **constants),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('fem_position', 'fem_temperature', 'cloth_position', 'temperature_cloth')
    expected = ops.reference('fem_cloth_heat')(
        fem_position=before['fem_position'], fem_temperature=before['fem_temperature'],
        cloth_position=before['cloth_position'], cloth_temperature=before['temperature_cloth'], dt=np.float32(DT),
        **constants)
    actual = heated.solver('coupling').read('fem_temperature', 'temperature_cloth')
    assert_array_equal(actual['fem_temperature'], expected.fem.temperature)
    assert_array_equal(actual['temperature_cloth'], expected.cloth.temperature)
