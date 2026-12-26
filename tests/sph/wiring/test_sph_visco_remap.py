"""``sim.tool('sph_visco_remap', ...)`` against ``sph_cloud_remap`` and ``sph_visco_remap`` on the same state."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import one, simulation, state


def test_visco_remap_tool_writes_nothing():
    sim = simulation(state())
    solver = sim.solver('sph')
    before = solver.read('pos', 'vel', 'mass', 'valid', 'material_id', 'support', 'dt')
    target_pos = np.array([[[.0625, 0., 0.], [.125, .125, .0625], [.1875, .0625, .125]]] * 2, before['pos'].dtype)
    target_valid = np.array([[True, True, False], [True, True, True]])
    material = np.zeros((2, 3), np.int64)
    conformation = np.broadcast_to(np.diag([1., 1.25, .75]), (2, 4, 3, 3)).astype(before['pos'].dtype)
    result = sim.tool('sph_visco_remap', target_pos=target_pos, target_valid=target_valid, material=material,
                      modulus=2., relaxation_time=.5, conformation=conformation)
    remap, transport = ops.reference('sph_cloud_remap'), ops.reference('sph_visco_remap')
    dtype = before['pos'].dtype
    for env in range(2):
        row, radius = one(before, env), before['support'][env]
        rows = slice(env, env + 1)
        source = row['valid'] & np.isfinite(row['mass']) & (row['mass'] > 0)
        weights = remap(row['pos'], row['vel'], row['mass'], np.zeros_like(row['mass']), np.ones_like(row['mass']),
                        np.zeros((1, 4, 1), dtype), source, target_pos[rows], target_valid[rows],
                        radius)['source_weight']
        expected = transport(weights, row['mass'], row['vel'], source, conformation[rows], row['material_id'],
                             target_pos[rows], target_valid[rows], material[rows], radius,
                             np.full((1, 3), 2., dtype), np.full((1, 3), .5, dtype), row['dt'])
        assert result.keys() == expected.keys()
        for name, value in expected.items():
            assert_array_equal(result[name][env], value[0], err_msg=name)
    assert result['valid'].any()
    after = solver.read(*before)
    for name, value in before.items():
        assert_array_equal(after[name], value, err_msg=name)
