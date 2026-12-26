"""fem_volume_heat after the step: volume sources in the valid elements, then conduction and surface convection."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped
from tests.fem.wiring.test_fem_surface_load import boundary


def test_fem_volume_heat_after_step():
    mesh, data = _case()
    faces = boundary(mesh, data).faces
    constants = dict(heat_capacity=np.float32(4), source=np.float32(2),
                     corner_source=np.array([[1, 0, 0, 0], [0, .5, 0, 0]], np.float32),
                     conductivity=np.float32(1.5), faces=faces, ambient=np.float32(280),
                     coefficient=np.float32(.5), insulated=False)
    entry = _stepped()
    state = _stepped(ops.Use('fem_volume_heat', **constants))
    valid = entry['valid']
    heated = ops.reference('fem_volume_heat')(
        mesh.reference, mesh.tets, entry['position'], constants['heat_capacity'], entry['temperature'],
        entry['dt'][:, 0], source=np.where(valid, constants['source'], 0),
        corner_source=np.where(valid[..., None], constants['corner_source'], 0), fixed=entry['fixed'])
    expected = ops.reference('fem_volume_heat', 'fem_volume_conduction')(
        mesh.reference, mesh.tets, faces, entry['position'], heated.temperature, heated.nodal_capacity,
        constants['conductivity'], entry['dt'][:, 0], active=valid, fixed=entry['fixed'],
        ambient=constants['ambient'], coefficient=constants['coefficient'], insulated=False)
    assert_array_equal(state['temperature'], expected.temperature)
    assert np.any(expected.conducted_heat != 0) and np.any(expected.surface_heat != 0)
    assert not np.array_equal(expected.temperature, heated.temperature)
    assert_array_equal(state['temperature'][2::3], entry['temperature'][2::3])
