"""The sph-rigid link holds a diverged environment: a row whose particle velocity or body velocity is not finite does
not stop the batch. The row keeps its SPH state, puts no load on its bodies, ``diverged()`` names a row whose
particles diverged, the other rows step as they would without it, and Sim.reset recovers the row. A Sim with no
environment is refused by name."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.runtime import attach
from neuron_sim.runtime.step_extension import read_state
from tests.sph.core.test_sph_step_state import initial

XML = '''<mujoco><option gravity="0 0 0" timestep="0.015625"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
</body></worldbody></mujoco>'''
CONFIG = coupled.Config(2, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.125)
NENV = 3
GOOD, BAD = [1, 2], 0
DEVICES = ['cpu', pytest.param('simulator', marks=pytest.mark.simulator)]
# the SPH state a held row keeps
KEPT = ('sph_pos', 'sph_vel', 'sph_mass', 'sph_valid', 'sph_boundary_pos', 'sph_wall_center')
# the sample and impulse outputs a held row shows as zero
ZERO = ('sph_sample_velocity', 'sph_sample_reaction', 'sph_impulse', 'sph_angular_impulse')


def _arrays(nenv):
    data = initial(CONFIG, nenv)
    data.dt[:] = .015625
    data.pos[..., 0] = [.25, .75]
    data.pos[..., 1] = np.arange(nenv)[:, None] / 1024
    data.material_params[..., 1] = .5
    data.boundary_valid[:] = data.boundary_pair_valid[:] = True
    data.boundary_pair[:] = [[0, 0], [1, 0]]
    data.boundary_mass[:] = .5
    data.wall_id[:] = 0
    local = np.zeros_like(data.boundary_pos)
    local[..., 1] = .25
    return data, local, np.ones_like(data.wall_id)


def _attached(device):
    """An sph-rigid link attached through ns.coupling.Options, and its solver handle."""
    sim = ns.Sim(XML, NENV, device)
    speed = np.zeros((NENV, 6), np.float32)
    speed[:, 0] = .125 + np.arange(NENV) / 512
    speed[:, 5] = -.375
    sim.write(qvel=speed)
    data, local, owner = _arrays(NENV)
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'rigid', config=CONFIG, initial=data,
                                                    boundary_local=local, wall_body_id=owner)))
    return sim, sim.solver('coupling')


def _poison(sim, how, rows):
    if how == 'particle':
        velocity = read_state(sim, 'coupling')['sph_vel']
        velocity[rows, 0, 1] = np.nan
        attach.write_state(sim, **attach.qualified(sim, 'coupling', {'sph_vel': velocity}))
    else:
        speed = sim.read('qvel')['qvel']
        speed[rows, 3] = np.nan
        sim.write(qvel=speed)


def _same(state, expected, rows):
    for name, value in state.items():
        if value.dtype.kind == 'f':
            assert_allclose(value[rows], expected[name][rows], rtol=1e-6, atol=1e-7, err_msg=name)
        else:
            equal(value[rows], expected[name][rows], err_msg=name)


@pytest.mark.parametrize('how', ['particle', 'body'])
@pytest.mark.parametrize('device', DEVICES)
def test_diverged_row_is_held(device, how):
    sim, handle = _attached(device)
    clean, _ = _attached(device)
    _poison(sim, how, BAD)
    named = [how == 'particle', False, False]
    equal(handle.diverged(), named)
    held = read_state(sim, 'coupling')
    sim.step()
    clean.step()
    state, expected = read_state(sim, 'coupling'), read_state(clean, 'coupling')
    _same(state, expected, GOOD)
    for name in ('qpos', 'qvel'):
        assert_allclose(sim.read(name)[name][GOOD], clean.read(name)[name][GOOD], rtol=1e-6, atol=1e-7)
    for name in KEPT:
        equal(state[name][BAD], held[name][BAD], err_msg=name)
    for name in ZERO:
        equal(state[name][BAD], 0, err_msg=name)
    # the clean link loads the bodies, so the zero impulse of the held row is a real difference
    assert np.abs(expected['sph_impulse'][BAD]).max() > 0
    equal(handle.diverged(), named)
    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert np.isfinite(read_state(sim, 'coupling')['sph_vel']).all()


@pytest.mark.parametrize('device', DEVICES)
def test_every_row_diverged(device):
    sim, handle = _attached(device)
    _poison(sim, 'particle', slice(None))
    held = read_state(sim, 'coupling')
    sim.step()
    state = read_state(sim, 'coupling')
    for name in KEPT:
        equal(state[name], held[name], err_msg=name)
    for name in ZERO:
        equal(state[name], 0, err_msg=name)
    # the bodies take the step without the liquid
    assert np.isfinite(sim.read('qvel')['qvel']).all()
    assert handle.diverged().all()


def test_padding_particle_does_not_count():
    """A NaN on a particle whose ``valid`` is False is padding, not divergence; the read names work too."""
    state = dict(pos=np.zeros((2, 3, 3), np.float32), vel=np.zeros((2, 3, 3), np.float32),
                 valid=np.array([[True, True, False], [True, True, True]]))
    state['pos'][0, 2] = np.nan
    equal(coupled.diverged(state), [False, False])
    state['vel'][1, 2, 1] = np.inf
    equal(coupled.diverged(state), [False, True])
    prefixed = {'sph_' + name: value for name, value in state.items()}
    equal(coupled.diverged(prefixed), [False, True])
    # the snapshot read_state returns names the SPH state without the prefix, as attributes
    equal(coupled.diverged(SimpleNamespace(**state)), [False, True])


@pytest.mark.parametrize('device', DEVICES)
def test_read_state_snapshot_names_the_row(device):
    """``diverged`` reads the snapshot the link's ``read_state`` returns (``valid``, ``pos``, ``vel``)."""
    sim, handle = _attached(device)
    _poison(sim, 'particle', BAD)
    equal(coupled.diverged(coupled.read_state(sim)), [True, False, False])
    equal(coupled.diverged(coupled.read_state(sim)), handle.diverged())


def test_no_environment_is_refused():
    sim = ns.Sim(XML, 0, 'cpu')
    data, local, owner = _arrays(0)
    with pytest.raises(ValueError, match='nenv=0'):
        coupled.enable(sim, CONFIG, data, boundary_local=local, wall_body_id=owner)
