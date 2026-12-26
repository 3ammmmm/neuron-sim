"""sph_coupling_shard as a tool of the sph-rigid link: the settled link gathered into a reordered shard."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.coupling.sph_rigid.sph_coupling_shard import migrate_sph_coupling
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
from neuron_sim.sph.core import sph_step_state as sph
from tests.coupling.wiring.test_sph_wall_binding import bodies, sph_link

ROUTING = ('boundary_id', 'body_id', 'boundary_valid', 'wall_id', 'wall_body_id')
TOPOLOGY = (*ROUTING, 'env_id', 'attachment_id', 'boundary_local', 'boundary_mass')


def test_sph_coupling_shard_tool():
    count = 3
    sim, local, owner = sph_link(count)
    sim.step()
    entry = coupled.read_state(sim)
    rigid = sim.read('xipos', 'xquat', 'cvel')
    source = {name: getattr(entry, name) for name in sph.STATE}
    source.update(boundary_id=np.zeros((count, 1), np.int32), body_id=bodies(sim, count),
                  boundary_valid=entry.boundary_valid, wall_id=entry.wall_id, wall_body_id=owner,
                  env_id=np.arange(count, dtype=np.int64), attachment_id=np.zeros((count, 1), np.int64),
                  boundary_local=local, boundary_mass=entry.boundary_mass, xpos=rigid['xipos'], xquat=rigid['xquat'],
                  velocity=rigid['cvel'][..., 3:], omega=rigid['cvel'][..., :3],
                  committed_step=np.zeros(count, np.int64))
    target = {name: np.asarray(source[name])[::-1].copy() for name in TOPOLOGY}
    shard = sim.tool('sph_coupling_shard', target=target)
    expected = migrate_sph_coupling(source, target, bind_sph_rigid_ports(0, **{name: source[name] for name in ROUTING}))
    assert shard.ports == expected.ports
    assert shard.boundary_to_point == expected.boundary_to_point
    assert shard.point_to_boundary == expected.point_to_boundary
    assert shard.state.keys() == expected.state.keys()
    for name, value in expected.state.items():
        assert_array_equal(shard.state[name], value)
    assert_array_equal(shard.state['pos'], entry.pos[::-1])
