import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_thermoelastic_work_after_step():
    mesh, _ = _case()
    constants = dict(reference_temperature=np.float32(272), alpha=np.float32(1e-3), heat_capacity=np.float32(4))
    entry = _stepped()
    state = _stepped(ops.Use('fem_thermoelastic_work', **constants))
    expected = ops.reference('fem_thermoelastic_work')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'], entry['temperature'],
        constants['reference_temperature'], constants['alpha'], mesh.lame_lambda[mesh.material_index],
        mesh.lame_mu[mesh.material_index], constants['heat_capacity'], entry['dt'][:, 0])
    element = ops.reference('fem_element_force')(mesh.reference, mesh.tets, expected.thermal_stress, entry['valid'])
    force = np.zeros_like(entry['position'])
    np.add.at(force, (slice(None), mesh.tets), element)
    assert_array_equal(state['temperature'], expected.temperature)
    assert_array_equal(state['external_force'], force)
    assert np.any(force != 0)
