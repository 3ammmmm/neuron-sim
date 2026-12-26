import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_linear_implicit import check_written, stepped
from tests.fem.wiring.test_fem_thermal_strain import per_tet


def test_fem_nonlinear_step_advance():
    mesh, entry, after = stepped(advance=ops.Use('fem_nonlinear_step', iterations=2))
    load = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed'])
    result = ops.reference('fem_nonlinear_step')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'], per_tet(mesh, 'lame_lambda'),
        per_tet(mesh, 'lame_mu'), load.nodal_mass, load.nodal_load, entry['valid'], entry['fixed'],
        entry['dt'][:, 0], 2)
    assert np.any(result.velocity != entry['velocity'])
    check_written(after, dict(position=result.position, velocity=result.velocity, reaction=result.reaction),
                  entry, kept=('internal_force', 'strain'))
