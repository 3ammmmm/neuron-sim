"""The mpm-rigid link holds a diverged environment: a row whose particle velocity or body velocity is not finite does
not stop the batch. The row keeps its particles, material history and versions, shows the ports the step only writes
(contact points and their velocities) as zero, puts no load on its bodies (which take the free Euler step),
``diverged()`` names a row whose particles diverged, the other rows step as they would without it, and Sim.reset
recovers the row."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
from neuron_sim.runtime import attach
from neuron_sim.runtime.step_extension import read_state
from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import _sim
from tests.coupling.wiring.test_cable_rigid_heat import build

NENV = 3
GOOD, BAD = [0, 2], 1
DT = .0625
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]
# the MPM state a held row keeps
KEPT = ('particle_position', 'particle_velocity', 'particle_version', 'grid_version', 'response_version',
        'contact_version', 'deformation_gradient', 'affine')
# the load outputs, and the ports the step only writes and rebuilds every step, a held row shows as zero
ZERO = ('qfrc_coupling', 'merged_impulse', 'merged_moment', 'point', 'point_velocity')


def _attached(device):
    """An mpm-rigid link attached through ns.coupling.Options, and its solver handle."""
    sim = build(mpm_rigid_step, ('mpm', 'rigid'), partial(_sim, device, 'moving', NENV))
    return sim, sim.solver('coupling')


def _poison(sim, how, rows):
    if how == 'particle':
        velocity = read_state(sim, 'coupling')['particle_velocity']
        velocity[rows, 0, 1] = np.nan
        attach.write_state(sim, **attach.qualified(sim, 'coupling', {'particle_velocity': velocity}))
    else:
        speed = sim.read('qvel')['qvel']
        speed[rows] = np.nan
        sim.write(qvel=speed)


@pytest.mark.parametrize('how', ['particle', 'body'])
@pytest.mark.parametrize('device', DEVICES)
def test_diverged_row_is_held(device, how):
    sim, handle = _attached(device)
    clean, _ = _attached(device)
    _poison(sim, how, BAD)
    named = [False, how == 'particle', False]
    equal(handle.diverged(), named)
    held = read_state(sim, 'coupling')
    before = sim.read('qvel')['qvel']
    sim.step()
    clean.step()
    state, expected = read_state(sim, 'coupling'), read_state(clean, 'coupling')
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[GOOD], expected[name][GOOD], err_msg=name)
    for name in ('qpos', 'qvel', 'time'):
        assert_allclose(sim.read(name)[name][GOOD], clean.read(name)[name][GOOD], rtol=1e-6, atol=1e-7)
    for name in KEPT:
        equal(state[name][BAD], held[name][BAD], err_msg=name)
    for name in ZERO:
        equal(state[name][BAD], 0, err_msg=name)
    # the clean link loads the body, so the zero load of the held row is a real difference
    assert np.abs(expected['qfrc_coupling'][BAD]).max() > 0
    if how == 'particle':
        # the free Euler step: the applied force alone (0.5 on a mass of 4)
        assert_allclose(sim.read('qvel')['qvel'][BAD], before[BAD] + .5 * DT / 4, rtol=1e-6)
    assert_allclose(sim.read('time')['time'][BAD], clean.read('time')['time'][BAD])
    equal(handle.diverged(), named)
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert np.isfinite(read_state(sim, 'coupling')['particle_velocity']).all()


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    _poison(sim, 'particle', slice(None))
    held = read_state(sim, 'coupling')
    before = sim.read('qvel')['qvel']
    sim.step()
    state = read_state(sim, 'coupling')
    for name in KEPT:
        equal(state[name], held[name], err_msg=name)
    for name in ZERO:
        equal(state[name], 0, err_msg=name)
    assert_allclose(sim.read('qvel')['qvel'], before + .5 * DT / 4, rtol=1e-6)
    assert handle.diverged().all()


def test_padding_and_massless_particles_do_not_count():
    """A NaN on a particle whose ``valid`` is False, or whose mass is not positive, is not divergence."""
    state = dict(particle_position=np.zeros((2, 3, 3), np.float32),
                 particle_velocity=np.zeros((2, 3, 3), np.float32),
                 particle_valid=np.array([[True, False, True], [True, True, True]]),
                 particle_mass=np.array([[1, 1, 0], [1, 1, 1]], np.float32))
    state['particle_position'][0, 1] = np.nan
    state['particle_velocity'][0, 2] = np.inf
    equal(mpm_rigid_step.diverged(state), [False, False])
    state['particle_velocity'][1, 0, 2] = np.nan
    equal(mpm_rigid_step.diverged(state), [False, True])
