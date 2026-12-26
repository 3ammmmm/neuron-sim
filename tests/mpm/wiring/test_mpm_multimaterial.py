"""``Options(grid_solve=ops.Use('mpm_multimaterial', ...))``: two velocity fields with Coulomb contact.

``phase_free``, ``phase_mean`` and ``phase_gather`` are also used by ``test_mpm_phase_exchange``.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _elastic_force, _run, _sim, _values

MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
NORMAL = np.zeros((12, 3), np.float32)
NORMAL[:, 0] = 1
GRAVITY = np.array([0, 0, -1], np.float32)


def phase_free(values, result, mass, momentum):
    """Free velocity of each phase: the node's force shared by mass, gravity for every phase."""
    total = _elastic_force(values, result) + values['external_force']
    whole = mass.sum(axis=-1)
    share = np.zeros_like(mass)
    np.divide(mass, whole[..., None], out=share, where=whole[..., None] > 0)
    velocity = np.zeros_like(momentum)
    for phase in range(mass.shape[-1]):
        velocity[..., phase, :] = ops.reference('mpm_grid_update')(
            np.ascontiguousarray(mass[..., phase]), np.ascontiguousarray(momentum[..., phase, :]),
            share[..., phase, None] * total, GRAVITY, DT)
    return velocity


def phase_mean(mass, velocity):
    total = mass.sum(axis=-1)
    momentum = (mass[..., None] * velocity).sum(axis=-2)
    mean = np.zeros_like(momentum)
    mean[total > 0] = momentum[total > 0] / total[total > 0, None]
    return mean


def phase_gather(result, velocity, material):
    active = _active(result)
    gathered = np.zeros((*material.shape, 3), velocity.dtype)
    for phase in range(velocity.shape[-2]):
        gathered += ops.reference('mpm_grid_to_particle')(
            np.ascontiguousarray(velocity[..., phase, :]), result['node_index'], result['weight'],
            active & (material == phase), result['neighbor_valid'])
    return gathered


def test_mpm_multimaterial_grid_solve():
    values = _values()
    plain = _run(values)
    result = _run(values, grid_solve=ops.Use('mpm_multimaterial', normal=NORMAL, friction=.5),
                  added={'material_id': MATERIAL.copy()})
    mass, momentum, impulse, _, _ = ops.reference('mpm_multimaterial')(
        values['particle_mass'], values['particle_velocity'], MATERIAL, result['node_index'], result['weight'],
        np.broadcast_to(NORMAL, (2, 12, 3)), np.float32(.5), _active(result), result['neighbor_valid'])
    assert np.any(impulse != 0)
    velocity = phase_free(values, result, mass, momentum + impulse)
    assert_array_equal(result['grid_velocity'], phase_mean(mass, velocity))
    assert_array_equal(result['particle_velocity_new'], phase_gather(result, velocity, MATERIAL))
    assert_array_equal(result['free_velocity'], plain['free_velocity'])


@pytest.mark.parametrize('fields', [dict(transfer=ops.Use('mpm_flip_transfer', flip_ratio=.5)),
                                    dict(gradient='mpm_gradient_fit')])
def test_mpm_multimaterial_refused_with(fields):
    sim = _sim()
    with pytest.raises(ValueError, match='grid_solve'):
        sim.attach(ns.mpm.Options(state=_values(), grid_solve=ops.Use('mpm_multimaterial', normal=NORMAL, friction=0),
                                  **fields))
