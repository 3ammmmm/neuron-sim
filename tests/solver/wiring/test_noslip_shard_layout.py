"""noslip_shard_layout as a tool: NoSlip contact history routes between shard snapshots."""

import numpy as np
import pytest

from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.sim import Sim
from neuron_sim.solver.noslip.noslip_shard_layout import plan_noslip_migration
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_restart import XML, groove

BEFORE = (Shard(0, 2, ((0, 0), (1, 1))),)
AFTER = (Shard(0, 1, ((1, 0),)), Shard(1, 1, ((0, 0),)))


def _sim():
    sim = Sim(XML, 2, 'reference', options=(Options(method='newton', noslip_iterations=2),))
    sim.step()
    return sim


def test_noslip_shard_layout_snapshot_and_routes():
    sim = _sim()
    before = sim.tool('noslip_shard_layout', shards=BEFORE)
    (shard, rows), = before
    assert shard == BEFORE[0]
    assert (rows.contact_cand == sim._data.contact_cand).all()
    sim.step()
    routes = sim.tool('noslip_shard_layout', shards=AFTER, before=before)
    after = sim.tool('noslip_shard_layout', shards=AFTER)
    assert routes == plan_noslip_migration(sim._model, before, after)
    assert routes and {route.action for route in routes} <= {'migrate', 'initialize', 'release'}
    moved = {route.identity.env_id for route in routes if route.action == 'migrate'}
    assert moved <= {0, 1}


def test_noslip_shard_layout_checks_contact_keys_once_set():
    """Blank contact keys (a Sim leaves them at 0) stand for the layout keys; keys that are set must match."""
    from neuron_sim.runtime.layout_constraint import make_constraint_layout

    sim = _sim()
    rows = make_constraint_layout(sim._model)
    start = rows.nefc_max - rows.nc
    before = sim.tool('noslip_shard_layout', shards=BEFORE)
    (shard, data), = before
    assert data.efc_active[:, start:].any()
    data.efc_type[:] = rows.efc_type
    data.efc_id[:] = rows.efc_id
    assert plan_noslip_migration(sim._model, before, before)
    env, local = np.argwhere(data.efc_active[:, start:])[0]
    data.efc_id[env, start + local] += 1
    with pytest.raises(ValueError, match='inconsistent active constraint block'):
        plan_noslip_migration(sim._model, before, before)


def test_noslip_shard_layout_refuses_unknown_environments():
    sim = _sim()
    with pytest.raises(ValueError, match='env_id 2'):
        sim.tool('noslip_shard_layout', shards=(Shard(0, 1, ((2, 0),)),))


def test_noslip_shard_layout_on_decomposed_meshes():
    """Snapshots hold contact_geom in model (piece) geom ids, which the routes check against the candidates."""
    sim = groove(Options(method='newton', noslip_iterations=2))
    before = sim.tool('noslip_shard_layout', shards=BEFORE)
    (_, rows), = before
    assert (rows.contact_geom == sim._data.contact_geom).all()
    sim.step()
    routes = sim.tool('noslip_shard_layout', shards=AFTER, before=before)
    after = sim.tool('noslip_shard_layout', shards=AFTER)
    assert routes == plan_noslip_migration(sim._model, before, after)
    assert routes
