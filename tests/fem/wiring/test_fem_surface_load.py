"""fem_surface_load as a load term, and the checks every FEM load term of this folder shares."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.fem.solver import OPERATORS
from neuron_sim.runtime import attach
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def boundary(mesh, data):
    """Outward boundary faces of the test mesh, with the tetrahedron that owns each face."""
    return ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, data.position)


def term_sim(mesh, data, name, constants):
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use(name, **constants),)))
    return sim


def check_load(name, constants, zero, force_of):
    """Check one load term against its operator on the entry state and against the same load written by hand.

    ``force_of(mesh, entry)`` calls the operator on the entry state and returns its nodal force; ``zero``
    replaces constants so that the term adds no force.
    """
    mesh, data = _case()
    sim = term_sim(mesh, data, name, constants)
    solver = sim.solver('fem')
    entry = solver.read()
    force = force_of(mesh, entry)
    assert force.shape == entry['position'].shape and force.dtype == entry['position'].dtype
    assert np.any(force != 0)
    seed = np.zeros_like(force)
    seed[:, 2, 1] = .5
    solver.write(external_force=seed)
    attach.call(sim, 'fem', name, OPERATORS[name], constants)
    assert_array_equal(solver.read('external_force')['external_force'], seed + force)

    loaded = term_sim(mesh, data, name, constants)
    loaded.solver('fem').write(external_force=seed)
    loaded.step()
    written = term_sim(mesh, data, name, {**constants, **zero})
    written.solver('fem').write(external_force=seed + force)
    written.step()
    unloaded = term_sim(mesh, data, name, {**constants, **zero})
    unloaded.solver('fem').write(external_force=seed)
    unloaded.step()
    actual, expected, other = (item.solver('fem').read() for item in (loaded, written, unloaded))
    for field in ('position', 'velocity', 'reaction'):
        assert_array_equal(actual[field], expected[field], err_msg=field)
    assert not np.any(actual['external_force'])
    assert any(not np.array_equal(actual[field], other[field]) for field in ('position', 'velocity', 'reaction'))


def test_fem_surface_load_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces
    constants = dict(faces=faces, pressure=2., traction=np.array([0, .5, 0], np.float32))

    def force(mesh, entry):
        return ops.reference('fem_surface_load')(mesh.tets, faces, entry['position'], 2.,
                                                 constants['traction']).external_force

    check_load('fem_surface_load', constants, dict(pressure=0., traction=np.zeros(3, np.float32)), force)
