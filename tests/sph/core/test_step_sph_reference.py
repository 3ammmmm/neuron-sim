"""The reference SPH step: the rest density of the balance variants, environments with no active particle,
particles with a non-finite position and the checks of the time step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance
from neuron_sim.sph.core.step_sph.reference import _rest_per_environment
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML

CONFIG = ns.sph.Config(4, 6)
DEVICES = ['reference', pytest.param('sim', marks=pytest.mark.simulator)]


def test_rest_per_environment_with_empty_environment():
    rest = np.array([[2., 2., 0.], [0., 0., 0.], [0., 3., 3.]], np.float32)
    active = np.array([[True, True, False], [False, False, False], [False, True, True]])
    value = _rest_per_environment(rest, active)
    assert_array_equal(value, [2., 1., 3.])
    assert value.dtype == np.float32


def test_rest_per_environment_needs_one_rest_density():
    rest = np.array([[2., 3.]], np.float32)
    with pytest.raises(ValueError, match='one rest density'):
        _rest_per_environment(rest, np.ones((1, 2), bool))


def test_empty_environment_passes_balance():
    pos = np.zeros((2, 2, 3), np.float32)
    pos[0, 1, 0] = .25
    valid = np.array([[True, True], [False, False]])
    mass = np.where(valid, 1., 0.).astype(np.float32)
    density = np.where(valid, 1000., 0.).astype(np.float32)
    rest = np.where(valid, 1000., 0.).astype(np.float32)
    pressure = np.zeros((2, 2), np.float32)
    rho0 = _rest_per_environment(rest, valid)
    balance = sph_hydrostatic_balance(
        pos, np.zeros_like(pos), mass, valid, density, pressure, rho0, (0., 0., -9.8125), (0., 0., .5),
        np.float32(.5), np.float32(.01))
    assert not balance['acceleration'][1].any()
    assert_array_equal(balance['pos'][1], pos[1])


def _cloud(device, nenv=2, stray=None):
    """Three particles on a line moving along +x, the last slot vacant; ``stray`` gets a NaN position."""
    sim = ns.Sim(XML, nenv, device=device, dtype=np.float32)
    state = ns.sph.state(CONFIG, nenv, np.float32)
    state.pos[..., 0] = [0., .3, .6, 2.5]
    state.pos[1:, :, 1] = .1
    state.vel[..., 0] = .5
    state.valid[:, 3] = False
    sim.attach(ns.sph.Options(CONFIG, state))
    if stray is not None:
        pos = sim.solver('sph').read('pos')['pos']
        pos[stray] = np.nan
        sim.solver('sph').write(pos=pos)
    return sim


@pytest.mark.parametrize('device', DEVICES)
def test_nonfinite_position_leaves_other_environments_stepping(device):
    clean = _cloud(device)
    clean.step()
    expected = clean.solver('sph').read()
    sim = _cloud(device, stray=(0, 1))
    sim.step()
    actual = sim.solver('sph').read()
    for name in ('pos', 'vel', 'density', 'pressure', 'count', 'pair', 'pair_valid', 'bad_mass'):
        assert_array_equal(actual[name][1], expected[name][1], err_msg=name)
    assert not np.isfinite(actual['pos'][0, 1]).any()
    assert 1 not in actual['pair'][0][actual['pair_valid'][0]]
    assert not actual['bad_mass'][0].any()
    sim.step()
    assert np.isfinite(sim.solver('sph').read('pos')['pos'][1]).all()


def test_nonfinite_position_is_carried_unchanged_on_reference():
    sim = _cloud('reference', stray=(0, 1))
    before = sim.solver('sph').read('pos', 'vel')
    sim.step()
    after = sim.solver('sph').read('pos', 'vel', 'density')
    assert_array_equal(after['pos'][0, 1], before['pos'][0, 1])
    assert_array_equal(after['vel'][0, 1], before['vel'][0, 1])
    assert after['density'][0, 1] == 0
    assert np.isfinite(after['pos'][0, [0, 2]]).all() and (after['density'][0, [0, 2]] > 0).all()


def test_frame_leaves_out_nonfinite_position():
    expected = frame(_cloud('reference'))
    actual = frame(_cloud('reference', stray=(0, 1)))
    assert not actual['active'][0, 1] and actual['active'][0, [0, 2]].all()
    assert 1 not in actual['pair'][0][actual['pair_valid'][0]]
    assert not actual['bad_mass'][0].any()
    for name in ('density', 'pressure', 'pair', 'pair_valid', 'active'):
        assert_array_equal(actual[name][1], expected[name][1], err_msg=name)


@pytest.mark.parametrize('value', [-1., np.nan, np.inf])
def test_write_refuses_invalid_dt(value):
    sim = _cloud('reference')
    solver = sim.solver('sph')
    dt = solver.read('dt')['dt']
    with pytest.raises(ValueError, match=r'SPH dt in environments \[1\]'):
        solver.write(dt=np.array([.5, value], np.float32))
    assert_array_equal(solver.read('dt')['dt'], dt)


@pytest.mark.parametrize('value', [-1., np.nan])
def test_attach_refuses_invalid_dt(value):
    state = ns.sph.state(CONFIG, 2, np.float32)
    state.dt[0] = value
    with pytest.raises(ValueError, match=r'SPH dt in environments \[0\]'):
        ns.Sim(XML, 2, device='reference', dtype=np.float32).attach(ns.sph.Options(CONFIG, state))


def test_zero_dt_holds_environment_still():
    """dt = 0 holds every particle of the environment. The vacant slot is no particle: the step resets the state
    of every invalid slot to zero (``step_sph.reference.run``), whatever dt is."""
    sim = _cloud('reference')
    solver = sim.solver('sph')
    solver.write(dt=np.array([0., 1.], np.float32))
    before = solver.read('pos', 'vel', 'valid')
    sim.step()
    after = solver.read('pos', 'vel')
    particles = before['valid'][0]
    assert particles.any() and not particles.all()
    assert_array_equal(after['pos'][0, particles], before['pos'][0, particles])
    assert_array_equal(after['vel'][0, particles], before['vel'][0, particles])
    assert not after['pos'][0, ~particles].any() and not after['vel'][0, ~particles].any()
    assert not np.array_equal(after['pos'][1, particles], before['pos'][1, particles])
