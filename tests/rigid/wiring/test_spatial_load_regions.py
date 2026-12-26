"""spatial_load_regions as a load term of the rigid step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.wiring.spatial_load_regions import entry
from tests.rigid.wiring.test_disturbance_event import check_load_term, entry_state, rows, term_sim

CONSTANTS = dict(start=np.array([0, 0]), stop=np.array([10, 10]),
                 region_pos=np.array([[0, 0, 0], [.5, 0, 0]], np.float32),
                 region_quat=np.array([[1, 0, 0, 0], [.70710677, 0, 0, .70710677]], np.float32),
                 inner=np.array([[.1, .1, .1], [.05, .05, .05]], np.float32),
                 outer=np.array([[1, 1, 1], [.5, .5, .5]], np.float32),
                 local_force=np.array([[0, 0, 2], [1, 0, 0]], np.float32),
                 body_id=np.array([1, 2]), local_pos=np.array([[0, 0, 0], [0, .1, 0]], np.float32))


def test_spatial_load_regions_term():
    expected = {}

    def load_of(state, dt):
        step = np.rint(state['time'] / np.float32(dt)).astype(np.int64)
        result = ops.reference('spatial_load_regions')(
            step, *(rows(CONSTANTS[name]) for name in ('start', 'stop', 'region_pos', 'region_quat', 'inner',
                                                         'outer', 'local_force', 'body_id', 'local_pos')),
            state['xpos'], state['xquat'], state['xipos'])
        assert np.all(result.active)
        expected['load'] = result.xfrc_applied
        return result.xfrc_applied

    sim = check_load_term('spatial_load_regions', CONSTANTS, load_of)
    solver = sim.solver('rigid')
    assert_array_equal(solver.read('spatial_load_regions_load')['spatial_load_regions_load'], expected['load'])
    sim.solver('rigid').reset([1])
    assert not np.any(solver.read('spatial_load_regions_load', env_ids=[1])['spatial_load_regions_load'])


def _entry_on(device, state):
    nenv = state['xfrc_applied'].shape[0]
    return entry(step=np.zeros(nenv, np.uint64), xpos=state['xpos'], xquat=state['xquat'], xipos=state['xipos'],
                 xfrc_applied=state['xfrc_applied'], load=np.zeros_like(state['xfrc_applied']), device=device,
                 **CONSTANTS)


@pytest.mark.parametrize('device', ['cpu', pytest.param('simulator', marks=pytest.mark.simulator)])
def test_spatial_load_regions_one_diverged_environment(device):
    """Non-finite poses in one environment give that environment no load; the others match the clean run."""
    state = entry_state(term_sim('spatial_load_regions', CONSTANTS))
    clean = _entry_on(device, state)
    broken = {name: np.array(value, copy=True) for name, value in state.items()}
    for name in ('xpos', 'xquat', 'xipos'):
        broken[name][0] = np.nan
    result = _entry_on(device, broken)
    for name in ('xfrc_applied', 'load', 'active', 'weight', 'point_force'):
        assert_allclose(result[name][1:], clean[name][1:], rtol=1e-6, atol=1e-6, err_msg=name)
    assert np.any(clean['load'][1] != 0)
    assert not np.any(result['active'][0])
    for name in ('load', 'weight', 'point_force'):
        assert not np.any(result[name][0]), name
    assert_array_equal(result['xfrc_applied'][0], state['xfrc_applied'][0])
