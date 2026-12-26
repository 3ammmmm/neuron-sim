"""fem_linear_implicit as the advance option, and the helpers the advance and nodal option tests of this folder share."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_thermal_strain import per_tet


def stepped(prepare=None, write=None, **options):
    """Attach ``fem.Options(mesh, data, **options)``, step once and return ``(mesh, entry, after)``.

    ``prepare(data)`` edits the case before the attach; ``write`` is written through the solver before
    the step, so ``entry`` holds it.
    """
    mesh, data = _case()
    if prepare is not None:
        prepare(data)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, **options))
    solver = sim.solver('fem')
    if write:
        solver.write(**write)
    entry = solver.read()
    sim.step()
    return mesh, entry, solver.read()


def all_valid(data):
    data.valid[:] = True


def explicit(mesh, entry):
    """``fem_elastic_step`` on the entry state: the explicit advance the options replace a part of."""
    return ops.reference('fem_elastic_step')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'],
        *(per_tet(mesh, name) for name in ('lame_lambda', 'lame_mu', 'bulk', 'shear')), entry['density'],
        entry['acceleration'], entry['valid'], entry['fixed'], entry['dt'])


def check_written(after, expected, entry, kept=()):
    """``after`` equals ``expected`` by field, keeps the entry value of ``kept``, and the load is consumed."""
    for name, value in expected.items():
        assert_array_equal(after[name], value, err_msg=name)
    for name in kept:
        assert_array_equal(after[name], entry[name], err_msg=name)
    assert not np.any(after['external_force'])


def test_fem_linear_implicit_advance():
    force = np.zeros((7, 6, 3), np.float32)
    force[:, 1, 1] = .5
    mesh, entry, after = stepped(write={'external_force': force},
                                 advance=ops.Use('fem_linear_implicit', iterations=3))
    assert_array_equal(entry['external_force'], force)
    load = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed'])
    result = ops.reference('fem_linear_implicit')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'], load.nodal_load + force,
        per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'), load.nodal_mass, entry['dt'][:, 0], 3,
        entry['valid'], entry['fixed'][..., None])
    assert np.any(result.position != entry['position'])
    check_written(after, dict(position=result.position, velocity=result.velocity), entry,
                  kept=('reaction', 'strain', 'temperature'))
