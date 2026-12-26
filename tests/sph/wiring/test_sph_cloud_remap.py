"""``sim.tool('sph_cloud_remap', ...)`` against ``sph_cloud_remap`` called per environment on the same state."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_split_merge import attached, cloud


def test_remap_per_support_group():
    sim = attached()
    state = cloud(sim)
    solver = sim.solver('sph')
    solver.write(support=np.array([1., .5]))
    target_pos = np.array([[.1, 0., 0.], [.5, 0., 0.], [3., 0., 0.]])
    target_valid = np.array([True, True, False])
    capacity = np.full((2, 4), 2.)
    concentration = np.zeros((2, 4, 1))
    concentration[..., 0] = [.5, .25, 0., 0.]
    result = sim.tool('sph_cloud_remap', target_pos=target_pos, target_valid=target_valid,
                      heat_capacity=capacity, concentration=concentration)
    remap = ops.reference('sph_cloud_remap')
    for env, radius in enumerate((1., .5)):
        rows = slice(env, env + 1)
        expected = remap(state['pos'][rows], state['vel'][rows], state['mass'][rows], state['temperature'][rows],
                         capacity[rows], concentration[rows], state['valid'][rows], target_pos[None],
                         target_valid[None], np.float64(radius))
        assert result.keys() == expected.keys()
        for name, value in expected.items():
            assert_array_equal(result[name][env], value[0])
    assert_array_equal(solver.read('pos')['pos'], state['pos'])


def test_remap_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 is no source; the remap of environment 1 is the clean one."""
    from tests.sph.wiring.test_sph_open_boundary import with_stray

    target = dict(target_pos=np.array([[.1, 0., 0.], [.5, 0., 0.]]), target_valid=np.array([True, True]),
                  heat_capacity=2.)
    clean = attached()
    cloud(clean)
    sim = attached()
    cloud(sim)
    with_stray(sim)
    expected = clean.tool('sph_cloud_remap', **target)
    actual = sim.tool('sph_cloud_remap', **target)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert_array_equal(actual[name][1], value[1], err_msg=name)
    assert_array_equal(actual['source_weight'][0, 1], 0)
