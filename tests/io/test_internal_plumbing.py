"""The io plumbing units are building blocks: callable by name, left out of the public listings.

These units carry state views, indexed resets, archive shards and the randomization step adapter
between the public io entries (``Sim.save``, ``Sim.reset``, ``ns.randomize`` and the rest) and the
step. A user reaches them through those entries, so each declares ``internal=True``. ``ops.get``
still finds every one, and ``ops.names``, ``ops.list`` and ``ops.find`` show them only when
``internal=True`` is passed.

The listing checks read the generated manifest (``neuron_sim/ops/_manifest.py``); the declaration
check reads each unit's own ``OPERATOR``, so a stale manifest shows up as a failure of the first
kind only.
"""

import importlib

import pytest

from neuron_sim import ops

UNITS = {
    'batch_state_view': 'neuron_sim.io.state.batch_state_view',
    'batch_view_step': 'neuron_sim.io.state.batch_view_step',
    'batch_views_resident': 'neuron_sim.io.state.batch_views_resident',
    'step_batch_views': 'neuron_sim.io.state.step_batch_views',
    'view_snapshot_publish': 'neuron_sim.io.state.view_snapshot_publish',
    'joint_ragged_view': 'neuron_sim.io.state.joint_ragged_view',
    'indexed_reset_step': 'neuron_sim.io.reset.indexed_reset_step',
    'indexed_reset_resident': 'neuron_sim.io.reset.indexed_reset_resident',
    'step_index_reset': 'neuron_sim.io.reset.step_index_reset',
    'reset_pose_publication': 'neuron_sim.io.reset.reset_pose_publication',
    'archive_shards': 'neuron_sim.io.archive.archive_shards',
    'archive_episode_boundary': 'neuron_sim.io.archive.archive_episode_boundary',
    'randomize_step_adapter': 'neuron_sim.io.randomization.randomize_step_adapter',
}


# Units whose module is an NKI kernel builder: importing it, to read its OPERATOR, needs the nki package.
KERNEL_MODULES = frozenset({'batch_views_resident', 'indexed_reset_resident'})


@pytest.mark.parametrize('name', [pytest.param(name, marks=pytest.mark.simulator) if name in KERNEL_MODULES
                                  else name for name in sorted(UNITS)])
def test_unit_declares_internal(name):
    operator = importlib.import_module(UNITS[name]).OPERATOR
    assert operator.name == name
    assert operator.internal is True


@pytest.mark.parametrize('name', sorted(UNITS))
def test_manifest_hides_unit_from_public_listings(name):
    operator = ops.get(name)
    assert operator.internal is True
    assert operator.topic == 'io'
    assert name not in ops.names()
    assert name not in ops.names('io')
    assert name not in ops.list()
    assert name in ops.names(internal=True)
    assert name in ops.names('io', internal=True)
    assert name in ops.list(internal=True)


@pytest.mark.parametrize('name', sorted(UNITS))
def test_find_shows_unit_only_when_asked(name):
    assert name not in ops.find(name)
    assert name in ops.find(name, internal=True)


def test_topic_qualified_name_still_resolves():
    for name in UNITS:
        assert ops.get(f'io.{name}').name == name
