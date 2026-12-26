import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_chamber_heat_term():
    mesh, data = _case()
    # one chamber per tetrahedron: the two tets of the mesh share only the edge (1, 3), so their boundary is no
    # single shell (a cavity must be one closed shell; edge contact is a non-manifold edge, only vertex contact is
    # allowed), as in test_fem_cavity_pressure
    surface = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None])
    faces, cavity = surface.faces, surface.owner.astype(np.int32)
    constants = dict(faces=faces, cavity=cavity, capacity=np.float32(2), gas_capacity=np.float32(10),
                     gamma=np.float32(1.4), external_pressure=np.float32(1), coefficient=np.float32(.5),
                     insulated=False, active=True, internal_energy=np.float32(100), previous_volume=np.float32(.3))
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_chamber_heat', **constants),)))
    solver = sim.solver('fem')
    entry = solver.read()
    assert_array_equal(entry['gas_energy'], np.full((data.nenv, 2), 100, np.float32))
    assert_array_equal(entry['gas_volume'], np.full((data.nenv, 2), .3, np.float32))

    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data))
    plain.step()
    advanced = plain.solver('fem').read()
    chamber = ops.reference('fem_chamber_heat')(
        advanced['position'], faces, cavity, advanced['temperature'], np.float32(2), entry['gas_volume'],
        entry['gas_energy'], np.float32(10), np.float32(1.4), np.float32(1), np.float32(.5),
        advanced['dt'][:, 0], fixed=advanced['fixed'], insulated=False, active=True)
    assert np.any(chamber.node_force) and np.any(chamber.temperature != advanced['temperature'])

    sim.step()
    after = solver.read()
    assert_array_equal(after['position'], advanced['position'])
    assert_array_equal(after['temperature'], chamber.temperature)
    assert_array_equal(after['gas_energy'], chamber.internal_energy)
    assert_array_equal(after['gas_volume'], chamber.volume)
    assert_array_equal(after['external_force'], chamber.node_force)
