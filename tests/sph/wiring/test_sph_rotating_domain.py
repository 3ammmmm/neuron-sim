"""The step variant ``advance='rotating'`` against ``sph_rotating_domain`` on the state the step starts from.

Also defines ``FRAME``, ``MOVED`` and ``framed``, which the test of ``pressure='rotating'`` imports.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups

INVISCID = ns.sph.Config(4, 6, origin=(-.5,) * 3, cell_size=.5)
FRAME = dict(frame_pos=(1., 0., .5), frame_quat=(.96592583, 0., 0., .25881905), frame_vel=(0., .5, 0.),
             frame_acc=(0., 0., -1.), omega=(0., 0., 2.), alpha=(0., 0., .5))
MOVED = ('frame_pos', 'frame_quat', 'frame_vel', 'frame_omega')


def framed(data, config, **options):
    """One step from ``data`` with ``Options(frame=FRAME, **options)``.

    Returns the simulation and the frame the step started from, with ``dt``.
    """
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(config, data, frame=FRAME, **options))
    fields = frame(sim)
    fields['dt'] = sim.solver('sph').read('dt')['dt']
    sim.step()
    return sim, fields


def test_rotating_domain_variant():
    sim, fields = framed(state(INVISCID), INVISCID, advance='rotating')

    def expected(group, radius):
        params = group['material_params']
        result = ops.reference('sph_rotating_domain')(
            group['pos'], group['vel'], group['mass'], group['valid'], FRAME['frame_pos'], FRAME['frame_quat'],
            FRAME['frame_vel'], FRAME['frame_acc'], FRAME['omega'], FRAME['alpha'], radius, params[..., 0],
            params[..., 1], group['external_force'], group['dt'], eos='linear')
        return {'pos': result['pos'], 'vel': result['vel'], 'frame_pos': result['frame_pos'],
                'frame_quat': result['frame_quat'], 'frame_vel': result['frame_vel'], 'frame_omega': result['omega']}

    want = groups(fields, expected)
    assert not np.allclose(want['frame_omega'], FRAME['omega'])
    solver = sim.solver('sph')
    close(solver.read('pos', 'vel', *MOVED), want)
    solver.reset()
    assert_array_equal(solver.read('frame_pos')['frame_pos'], np.broadcast_to(np.float32(FRAME['frame_pos']), (2, 3)))


def test_rotating_domain_needs_an_inviscid_fluid():
    with pytest.raises(ValueError, match='viscosity'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), frame=FRAME, advance='rotating'))


def test_rotating_variants_need_a_frame():
    with pytest.raises(ValueError, match='frame'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(INVISCID, state(INVISCID), advance='rotating'))
