"""fem_cavity_pressure as a load term: the gas pressure of each tetrahedron's closed shell."""

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_cavity_pressure_term():
    mesh, data = _case()
    surface = boundary(mesh, data)
    constants = dict(faces=surface.faces, cavity=surface.owner, reference_volume=.2, reference_pressure=1.,
                     external_pressure=.5, gamma=1.4, active=True)

    def force(mesh, entry):
        return ops.reference('fem_cavity_pressure')(entry['position'], surface.faces, surface.owner, .2, 1., .5, 1.4,
                                                    fixed=entry['fixed'], active=True).node_force

    check_load('fem_cavity_pressure', constants, dict(active=False), force)
