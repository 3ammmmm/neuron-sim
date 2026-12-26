"""The ``after`` term ``sph_periodic_transport`` against the operator on the state the periodic step left."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups
from tests.sph.wiring.test_sph_periodic_step import BOX, STATE, box_state

FRACTIONS = np.array([[.75, .25], [.125, .5], [.5, 0.], [0., 1.]], np.float32)
TERM = ns.ops.Use('sph_periodic_transport', conductivity=.5, heat_capacity=2., diffusivity=.25)


def test_periodic_transport_after_step():
    data = box_state()
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    sims = []
    for terms in ((TERM,), ()):
        sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
        sim.attach(ns.sph.Options(BOX, data, terms=terms, advance='periodic', concentration=start))
        sim.step()
        sims.append(sim)
    sim, plain = sims
    fields = plain.solver('sph').read(*STATE)
    fields['concentration'] = start

    def expected(group, radius):
        params = group['material_params']
        shape = group['mass'].shape
        density = ops.reference('sph_periodic_step')(
            group['pos'], group['vel'], group['mass'], group['valid'], BOX.origin, BOX.box_size, BOX.periodic, radius,
            params[..., 0], params[..., 1], 0, np.zeros(shape[0], np.float32),
            eos='linear')['density']
        result = ops.reference('sph_periodic_transport')(
            group['pos'], group['mass'], density, group['temperature'], np.full(shape, .5, np.float32),
            np.full(shape, 2., np.float32), group['concentration'], group['valid'], BOX.origin, BOX.box_size,
            BOX.periodic, radius, .25, group['dt'], cumulative_exchange=np.zeros_like(group['concentration']))
        return {name: result[name] for name in ('temperature', 'concentration', 'cumulative_exchange')}

    want = groups(fields, expected)
    assert not np.array_equal(want['concentration'], start)
    assert not np.array_equal(want['temperature'], fields['temperature'])
    close(sim.solver('sph').read(*want), want)


def test_periodic_transport_needs_the_periodic_advance():
    with pytest.raises(ValueError, match="advance='periodic'"):
        ns.Sim(XML, 2, device='reference').attach(
            ns.sph.Options(CONFIG, state(), terms=(TERM,), concentration=np.zeros((2, 4), np.float32)))
