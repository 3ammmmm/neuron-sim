"""fem_surface_energy as a load term: surface tension on every boundary face."""

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_surface_energy_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces

    def force(mesh, entry):
        return ops.reference('fem_surface_energy')(mesh.tets, faces, entry['position'], .7, True,
                                                   entry['fixed']).internal_force

    check_load('fem_surface_energy', dict(faces=faces, tension=.7, active=True), dict(tension=0.), force)
