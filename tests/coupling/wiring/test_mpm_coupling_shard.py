"""``sim.tool('mpm_coupling_shard', ...)`` against ``migrate_coupling`` on the same link states, into a
destination Sim that has already stepped with contacts."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.coupling.mpm_rigid import mpm_coupling_shard as shard
from neuron_sim.mpm.core.mpm_batch_state import static as mpm_batch
from neuron_sim.runtime import launcher
from neuron_sim.types import Data
from tests.coupling.wiring.test_mpm_rigid_restore import attached, batch


def _labels(count):
    return dict(material_id=np.full((count, 2), 5, np.int32), boundary_material_id=np.full((count, 2), 1, np.int32),
                source_id=np.tile(np.array([40, 41], np.int32), (count, 1)))


def _reorder(data):
    data.env_id[:] = data.env_id[::-1].copy()


def _template(data):
    """The destination as migrate_coupling takes it: unbound grid addresses, no contact, zero scratch."""
    scratch = {name: np.zeros_like(getattr(data, name)) for name in mpm_batch.SCRATCH}
    return data.replace(boundary_node=np.full_like(data.boundary_node, -1), enabled=np.zeros_like(data.enabled),
                        **scratch)


def test_recover_the_stepped_link():
    source = attached(3)
    source.step()
    target = attached(3, _reorder)
    target.step()
    model, before, names = batch(source)
    stepped = launcher.bind_batch(model, Data(3, np.float32), **target.solver('coupling').read(*names))
    assert (stepped.boundary_node != -1).any() or stepped.enabled.any()  # not a template as it stands
    current = _template(stepped)
    # the Sim's step leaves contact_version naming the next interval; a completed exchange carries the version
    # its contacts were consumed at, one lower
    assert_array_equal(before.contact_version, before.particle_version + 1)
    origin = shard.Shard(before.replace(contact_version=before.contact_version - 1), *_labels(3).values())
    commit = shard.Commit(origin, before.particle_version.copy(),
                          np.where(before.enabled, origin.source_id, -1).astype(np.int32))
    expected, = shard.migrate_coupling(model, (commit,), (shard.Shard(current, *_labels(3).values()),))
    recovered, = target.tool('mpm_coupling_shard', labels=_labels(3), sources=[(source, _labels(3))])
    state = target.solver('coupling').read(*names)
    for name in names:
        assert_array_equal(getattr(recovered.shard.data, name), getattr(expected.shard.data, name), err_msg=name)
        assert_array_equal(state[name], getattr(expected.shard.data, name), err_msg=name)
    for name in ('consumed_version', 'consumed_source_id', 'consumed_reaction'):
        assert_array_equal(getattr(recovered, name), getattr(expected, name), err_msg=name)
    assert_array_equal(state['particle_position'], before.particle_position[::-1])
