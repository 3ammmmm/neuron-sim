"""Per-plane boundary reactions of the last MPM step through ``sim.query``."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import mpm_boundary_reactions as glue
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

TOLERANCE = dict(rtol=16 * np.finfo(np.float32).eps, atol=16 * np.finfo(np.float32).eps)


def _two_planes():
    sim, state = scene_sim(nplane=2)
    normal = state['normal'].copy()
    normal[:, 1] = (0, -1, 0)
    point = state['point'].copy()
    point[:, 1] = (0, .5, 0)
    sim.solver('mpm').write(normal=normal, point=point)
    return sim


def test_query_matches_operator():
    sim = _two_planes()
    sim.step()
    frame = sim.solver('mpm').read()
    result = sim.query('mpm_boundary_reactions')
    before, after = glue.snapshots(
        frame['grid_position'], frame['grid_mass'], frame['free_velocity'], frame['point'], frame['normal'],
        frame['wall_velocity'], frame['distance'], frame['friction'], frame['enabled'])
    expected = ops.reference('mpm_boundary_reactions')(
        frame['grid_position'], frame['grid_mass'], before, after, frame['wall_velocity'][:, :, None],
        np.zeros(3, np.float32), np.float32(.0625), frame['particle_mass'],
        np.zeros(frame['particle_valid'].shape, np.int32), frame['node_index'], frame['weight'],
        frame['particle_valid'], frame['neighbor_valid'], 1)
    for actual, target in zip(result, expected, strict=True):
        assert_array_equal(actual, target)


def test_planes_reproduce_the_step():
    """The plane-by-plane snapshots end on the step's grid velocity and give its per-plane reactions."""
    sim = _two_planes()
    sim.step()
    frame = sim.solver('mpm').read()
    result = sim.query('mpm_boundary_reactions')
    _, after = glue.snapshots(
        frame['grid_position'], frame['grid_mass'], frame['free_velocity'], frame['point'], frame['normal'],
        frame['wall_velocity'], frame['distance'], frame['friction'], frame['enabled'])
    assert np.abs(frame['reaction']).max() > 0
    assert_allclose(after[:, -1], frame['grid_velocity'], **TOLERANCE)
    assert_allclose(result.reaction_impulse, frame['reaction'], **TOLERANCE)
    assert_allclose(result.particle_impulse.sum(axis=2) + result.unassigned_impulse.sum(axis=2),
                    result.node_impulse.sum(axis=2), **TOLERANCE)


@pytest.mark.parametrize('options', [
    dict(grid_solve=ops.Use('mpm_multimaterial', normal=np.zeros((12, 3), np.float32), friction=0),
         added={'material_id': np.array([[0, 1, 0]] * 2, np.int32)}),
    dict(velocity_terms=('mpm_viscous_stress',)),
])
def test_boundary_applied_otherwise_refused(options):
    sim, _ = scene_sim(nplane=1, **options)
    sim.step()
    with pytest.raises(NotImplementedError, match='mpm_boundary_reactions'):
        sim.query('mpm_boundary_reactions')
