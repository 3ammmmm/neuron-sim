"""The step variant ``viscosity_model='implicit'`` against ``sph_implicit_viscosity`` on the frame the step starts from.

Also defines ``variant``, ``groups`` and ``kicked``, which the other step-variant tests of this folder import.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_support
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, simulation, state

INPUTS = ('dt', 'boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id', 'wall_center', 'wall_vel', 'wall_omega',
          'boundary_pair', 'boundary_pair_valid')


def variant(data, config=CONFIG, **options):
    """One step from ``data`` under the step variant ``options`` and one plain step.

    Returns the variant's ``pos``, ``vel``, ``density`` and ``reaction``, the frame the steps start
    from (with ``dt`` and the wall inputs) and the plain step's ``pos`` and ``vel``.
    """
    plain = simulation(data, config)
    fields = frame(plain)
    fields.update(plain.solver('sph').read(*(INPUTS if config.nboundary else INPUTS[:1])))
    plain.step()
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(config, data, **options))
    sim.step()
    return (sim.solver('sph').read('pos', 'vel', 'density', 'reaction'), fields,
            plain.solver('sph').read('pos', 'vel'))


def groups(fields, call):
    """``call(group_fields, radius)`` once per support group of the frame, joined over the batch."""
    return by_support(fields['support'],
                      lambda rows, radius: call({name: value[rows] for name, value in fields.items()}, radius))


def kicked(fields, force, acceleration=0):
    """``sph_particle_step`` from the frame with ``force`` plus the external force on active particles."""
    applied = force + np.where(fields['active'][..., None], fields['external_force'], 0)
    return ops.reference('sph_particle_step')(fields['pos'], fields['vel'], fields['mass'], applied, acceleration,
                                              fields['dt'], fields['valid'])


def close(actual, expected):
    for name, value in expected.items():
        assert_allclose(actual[name], value, rtol=1e-6, atol=1e-7, err_msg=name)


def test_implicit_viscosity_variant():
    actual, fields, plain = variant(state(), viscosity_model='implicit', viscosity_iterations=4)

    def expected(group, radius):
        active = group['active']
        _, vel, _ = kicked(group, group['pressure_force'])
        volume = np.where(active, group['mass'] / np.where(active, group['density'], 1), 0)
        ends = np.where(group['pair_valid'][..., None], group['pair'], 0)
        pair_volume = np.take_along_axis(volume, ends[..., 0], 1) * np.take_along_axis(volume, ends[..., 1], 1)
        weight = CONFIG.viscosity * pair_volume * group['viscosity_weight'] * group['pair_valid']
        solved = ops.reference('sph_implicit_viscosity')(
            vel, group['mass'], active, group['pair'], group['pair_valid'], weight,
            np.full(active.shape, -1, np.int32), 0, group['dt'], 4)
        return {'pos': group['pos'] + group['dt'][:, None, None] * solved['vel'], 'vel': solved['vel']}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)


def test_variant_values_are_checked():
    with pytest.raises(ValueError, match='viscosity_model'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), viscosity_model='backward'))
