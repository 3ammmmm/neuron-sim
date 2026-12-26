import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_thermal_boundary_after_step():
    mesh, _ = _case()
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    constants = dict(faces=faces, heat_flux=np.float32(.5), conduction_power=np.float32(0),
                     nodal_capacity=np.float32(2), target_temperature=np.float32(290))
    entry = _stepped()
    state = _stepped(ops.Use('fem_thermal_boundary', **constants))
    expected = ops.reference('fem_thermal_boundary')(
        mesh.tets, faces, entry['position'], constants['heat_flux'], constants['conduction_power'],
        constants['nodal_capacity'], entry['temperature'], entry['fixed'], constants['target_temperature'],
        entry['dt'][:, 0])
    assert_array_equal(state['temperature'], expected.temperature)
