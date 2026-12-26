"""The ``before`` term ``sph_adaptive_support`` against the operator on the state the step starts from."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_adaptive_support.reference import _adaptive_support
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, simulation, state
from tests.sph.wiring.test_sph_periodic_step import BOX, box_state

CONSTANTS = dict(h_min=.25, h_max=.5, eta=1.25, iterations=3)


def test_adaptive_support_before_step():
    data = state()
    fields = frame(simulation(data))
    expected = ops.reference('sph_adaptive_support')(fields['pos'], fields['mass'], fields['valid'],
                                                     fields['smoothing_length'], .25, .5, 1.25, 3)['smoothing_length']
    assert not np.array_equal(expected, fields['smoothing_length'])

    hand = ns.Sim(XML, data.nenv, device='reference')
    hand.attach(ns.sph.Options(CONFIG, data, support='particle'))
    hand.solver('sph').write(smoothing_length=expected.astype(np.float32))
    hand.step()

    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=(ns.ops.Use('sph_adaptive_support', **CONSTANTS),),
                              support='particle'))
    sim.step()
    actual = sim.solver('sph').read('smoothing_length', 'pos', 'vel')
    reference = hand.solver('sph').read('smoothing_length', 'pos', 'vel')
    for name, value in reference.items():
        assert_array_equal(actual[name], value, err_msg=name)


def test_adaptive_support_needs_particle_support():
    with pytest.raises(ValueError, match="support='particle'"):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), terms=(
            ns.ops.Use('sph_adaptive_support', **CONSTANTS),)))


def test_adaptive_support_takes_minimum_images_in_the_periodic_box():
    """Under advance='periodic' the neighbours across the periodic face count, as the periodic step pairs them."""
    data = box_state()
    data.smoothing_length[:] = .25
    constants = dict(CONSTANTS, h_max=.4375)
    start = {'pos': data.pos, 'mass': data.mass, 'valid': data.valid, 'smoothing_length': data.smoothing_length}
    box = (BOX.box_size, BOX.periodic)
    expected = _adaptive_support(start['pos'], start['mass'], start['valid'], start['smoothing_length'], .25, .4375,
                                 1.25, 3, box=box)
    plain = ops.reference('sph_adaptive_support')(start['pos'], start['mass'], start['valid'],
                                                  start['smoothing_length'], .25, .4375, 1.25, 3)
    # Particles 1 and 3 sit at opposite faces of the periodic x axis.
    assert expected['candidate_valid'][:, 1, 3].all() and not plain['candidate_valid'][:, 1, 3].any()
    assert not np.array_equal(expected['smoothing_length'], plain['smoothing_length'])

    hand = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    hand.attach(ns.sph.Options(BOX, data, advance='periodic', support='particle'))
    hand.solver('sph').write(smoothing_length=expected['smoothing_length'].astype(data.dtype))
    hand.step()

    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(BOX, data, advance='periodic', support='particle',
                              terms=(ns.ops.Use('sph_adaptive_support', **constants),)))
    sim.step()
    actual = sim.solver('sph').read('smoothing_length', 'pos', 'vel')
    reference = hand.solver('sph').read('smoothing_length', 'pos', 'vel')
    for name, value in reference.items():
        assert_array_equal(actual[name], value, err_msg=name)


def test_adaptive_support_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 keeps its smoothing length; environment 1 updates as without it."""
    from tests.sph.wiring.test_sph_open_boundary import with_stray

    runs = []
    for stray in (False, True):
        sim = ns.Sim(XML, 2, device='reference')
        sim.attach(ns.sph.Options(CONFIG, state(), terms=(ns.ops.Use('sph_adaptive_support', **CONSTANTS),),
                                  support='particle'))
        runs.append(with_stray(sim) if stray else sim)
    clean, sim = runs
    before = sim.solver('sph').read('smoothing_length')['smoothing_length']
    clean.step()
    sim.step()
    actual = sim.solver('sph').read('smoothing_length', 'pos', 'vel')
    expected = clean.solver('sph').read('smoothing_length', 'pos', 'vel')
    for name, value in expected.items():
        assert_array_equal(actual[name][1], value[1], err_msg=name)
    assert actual['smoothing_length'][0, 1] == before[0, 1]
