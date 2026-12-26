"""``sim.tool('sph_flux_control', ...)`` against ``sph_flux_control`` on the frames before and after one step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_split_merge import attached, cloud


def test_flux_through_one_disk_over_one_step():
    sim = attached()
    cloud(sim)
    solver = sim.solver('sph')
    start = solver.read('pos', 'valid', 'particle_id')
    sim.step()
    end = solver.read('pos', 'mass', 'valid', 'dt')
    controls = dict(center=np.array([[.5, 0., 0.]]), normal=np.array([[1., 0., 0.]]), radius=np.array([4.]),
                    target=.25, frame=np.array([1, 1]), applied_mass=0., lower=-1., upper=1., kp=.5, ki=.1)
    result = sim.tool('sph_flux_control', start=start, **controls)
    tracks = end['valid'] & start['valid'] & (end['mass'] > 0)
    expected = ops.reference('sph_flux_control')(
        start['pos'], end['pos'], end['mass'], tracks, controls['center'], controls['normal'], controls['radius'],
        controls['target'], end['dt'], controls['frame'], controls['applied_mass'], controls['lower'],
        controls['upper'], controls['kp'], controls['ki'])
    assert (result['net_mass'] != 0).any()
    for name in ('requested_mass', 'net_mass', 'flux', 'owner', 'direction', 'updated'):
        assert_array_equal(result[name], expected[name])
    for name, value in expected['history'].items():
        assert_array_equal(result['history'][name], value)


def test_flux_control_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 is no track; the flux of environment 1 is the clean one."""
    from tests.sph.wiring.test_sph_open_boundary import with_stray

    controls = dict(center=np.array([[.5, 0., 0.]]), normal=np.array([[1., 0., 0.]]), radius=np.array([4.]),
                    target=.25, frame=np.array([1, 1]), applied_mass=0., lower=-1., upper=1., kp=.5, ki=.1)
    results = []
    for stray in (False, True):
        sim = attached()
        cloud(sim)
        start = sim.solver('sph').read('pos', 'valid', 'particle_id')
        sim.step()
        if stray:
            with_stray(sim, (0, 0))
        results.append(sim.tool('sph_flux_control', start=start, **controls))
    clean, actual = results
    for name in ('requested_mass', 'net_mass', 'flux', 'owner', 'direction'):
        assert_array_equal(actual[name][1], clean[name][1], err_msg=name)
    assert actual['owner'][0, 0] < 0
