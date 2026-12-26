"""``sim.tool('sph_restart')`` against ``sph_restart.save`` / ``restore`` on the same SPH state.

The declared term state is saved with it and restored through the same slot permutation.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.sph.core import sph_restart
from neuron_sim.sph.core.step_sph import host as step_sph
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring import test_sph_scalar_transport as transport
from tests.sph.wiring.test_sph_split_merge import CONFIG, attached, cloud


def test_save_then_restore_one_environment():
    sim = attached()
    cloud(sim)
    solver = sim.solver('sph')
    archive = sim.tool('sph_restart')
    expected = sph_restart.save(CONFIG, step_sph._SPECS, step_sph.read_state(sim))
    assert set(archive) == set(sph_restart.PERSISTENT)
    for name in sph_restart.PERSISTENT:
        assert_array_equal(archive[name], expected[name])
    sim.step()
    moved = solver.read('pos')['pos']
    data = step_sph.read_state(sim)
    restored = sph_restart.restore(CONFIG, step_sph._SPECS, data, archive, [1])
    returned = sim.tool('sph_restart', snapshot=archive, env_ids=[1])
    after = solver.read(*sph_restart.PERSISTENT, 'boundary_pair_valid', 'cache_smoothing_length')
    for name in sph_restart.PERSISTENT:
        assert_array_equal(after[name], getattr(restored, name))
        assert_array_equal(returned[name], getattr(restored, name))
    assert_array_equal(after['pos'][1], archive['pos'][1])
    assert_array_equal(after['pos'][0], moved[0])
    assert after['cache_smoothing_length'][1] == 0
    assert after['cache_smoothing_length'][0] == data.cache_smoothing_length[0]
    assert not after['boundary_pair_valid'][1].any()
    sim.step()
    assert np.isfinite(solver.read('pos')['pos']).all()


def test_term_state_is_saved_and_restored_with_slots():
    start = np.broadcast_to(transport.FRACTIONS, (2, 4, 2)).copy()
    sim = ns.Sim(XML, 2, device='reference')
    sim.attach(ns.sph.Options(transport.CONFIG, transport.cloud(), concentration=start,
                              terms=(ns.ops.Use('sph_scalar_transport', diffusivity=.5, fixed=False),)))
    solver = sim.solver('sph')
    archive = sim.tool('sph_restart')
    terms = ('concentration', 'cumulative_heat', 'cumulative_exchange')
    assert set(archive) == {*sph_restart.PERSISTENT, *terms}
    assert_array_equal(archive['concentration'], start)
    sim.step()
    assert not np.array_equal(solver.read('concentration')['concentration'], start)
    order = np.array([3, 2, 1, 0])
    returned = sim.tool('sph_restart', snapshot=archive, env_ids=[1], slots=order)
    after = solver.read('particle_id', *terms)
    assert_array_equal(after['particle_id'][1], archive['particle_id'][1, order])
    for name in terms:
        assert_array_equal(after[name][1], archive[name][1, order])
        assert_array_equal(returned[name], after[name])
    with pytest.raises(ValueError, match='concentration'):
        sim.tool('sph_restart', snapshot={name: archive[name] for name in sph_restart.PERSISTENT})
