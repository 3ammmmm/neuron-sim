"""Checkpoint and restore of the MPM frame through ``sim.tool``: a restored frame steps like the original."""

import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.core import mpm_base_restart
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim


def test_restore_then_step_repeats_the_first_step():
    sim, _ = scene_sim()
    initial = sim.solver('mpm').read()
    saved = sim.tool('mpm_base_restart', action='checkpoint')
    assert tuple(saved.fields) == mpm_base_restart.PERSIST
    sim.step()
    first = sim.solver('mpm').read()
    sim.step()
    restored = sim.tool('mpm_base_restart', action='restore', saved=saved)
    frame = sim.solver('mpm').read()
    active = initial['particle_valid']
    for name in batch.STATE:
        assert_array_equal(frame[name][active], initial[name][active])
        assert_array_equal(restored[name], frame[name])
    for name in mpm_base_restart.CLEAR:
        assert not frame[name].any()
    sim.step()
    again = sim.solver('mpm').read()
    for name in batch.STATE:
        assert_array_equal(again[name][active], first[name][active])


def test_restore_selected_environment():
    sim, _ = scene_sim()
    initial = sim.solver('mpm').read()
    label = int(initial['env_id'][1])
    saved = sim.tool('mpm_base_restart', action='checkpoint', env_ids=[label])
    sim.step()
    stepped = sim.solver('mpm').read()
    sim.tool('mpm_base_restart', action='restore', saved=saved)
    frame = sim.solver('mpm').read()
    active = initial['particle_valid']
    for name in batch.STATE:
        assert_array_equal(frame[name][1][active[1]], initial[name][1][active[1]])
        assert_array_equal(frame[name][0], stepped[name][0])


def test_unknown_action():
    sim, _ = scene_sim()
    with pytest.raises(ValueError, match='action'):
        sim.tool('mpm_base_restart', action='rewind')
    with pytest.raises(ValueError, match='saved'):
        sim.tool('mpm_base_restart', action='restore')


@pytest.mark.parametrize('action', ['checkpoint', 'restore'])
def test_added_state_refused(action):
    # The checkpoint holds the base frame only; a restore would mix old base history with current added state.
    plain, _ = scene_sim()
    saved = plain.tool('mpm_base_restart', action='checkpoint')
    sim, _ = scene_sim(stress=ops.Use('mpm_deviatoric_plasticity', yield_stress=.01, hardening_modulus=.5))
    before = sim.solver('mpm').read()
    with pytest.raises(ValueError, match='added fields.*plastic_strain'):
        if action == 'checkpoint':
            sim.tool('mpm_base_restart', action='checkpoint')
        else:
            sim.tool('mpm_base_restart', action='restore', saved=saved)
    after = sim.solver('mpm').read()
    for name, value in before.items():
        assert_array_equal(after[name], value, err_msg=name)
