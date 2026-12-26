from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.noslip.noslip_shard_layout import ContactIdentity, HistorySlot, plan_noslip_migration
from neuron_sim.runtime.shard.shard_state_migration import Shard, Slot
from neuron_sim.types import ConstraintType as CT

GEOM = {0: (0, 1), 1: (0, 2), 3: (0, 3), 4: (0, 3)}


def _model(cone='elliptic', dim=3, dtype=np.float64):
    source = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option cone="{cone}"><flag island="disable"/></option>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <default><geom condim="{dim}"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .1" condim="1"/>
        <body>
          <joint type="slide" range="-1 1" frictionloss="1"/>
          <geom size=".1"/><geom size=".1"/><geom type="capsule" size=".1 .2"/>
          <geom size=".1" condim="1"/>
        </body>
      </worldbody>
    </mujoco>''')
    return step_noslip.with_noslip(loader.put_model(source).cast(dtype))


def _frame(model, layout, dim=3, cone='elliptic'):
    shards, owners = [], {}
    elliptic = cone == 'elliptic'
    kind = CT.CONTACT_ELLIPTIC if elliptic else CT.CONTACT_PYRAMIDAL
    width = dim if elliptic else 2 * (dim - 1)
    for core, environments in layout.items():
        data = loader.make_data(model, len(environments), model.dtype)
        data.efc_type[:, :4] = [CT.FRICTION_DOF, CT.LIMIT_JOINT, CT.LIMIT_JOINT, CT.CONTACT_FRICTIONLESS]
        data.efc_active[:, :4] = [True, True, False, True]
        data.contact_cand[:, 0] = 2
        data.contact_geom[:, 0] = (0, 4)
        data.contact_dim[:] = [1, dim, dim]
        data.efc_type[:, 4:] = kind
        data.efc_id[:, 4:] = np.repeat([1, 2], width)
        rows = []
        for local, (env_id, candidates) in enumerate(environments.items()):
            rows.append((env_id, local))
            data.ncon[local] = 1
            for slot, candidate in enumerate(candidates, 1):
                if candidate is None:
                    continue
                start = 4 + (slot - 1) * width
                data.ncon[local] += 1
                data.contact_cand[local, slot] = candidate
                data.contact_geom[local, slot] = GEOM[candidate]
                data.efc_active[local, start:start + width] = True
                tangent = tuple(range(start + int(elliptic), start + width))
                owners[env_id, candidate] = HistorySlot(Slot(core, local), slot, tangent)
        shards.append((Shard(core, len(rows), reversed(rows)), data))
    return shards, owners


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('dim', [3, 4, 6])
def test_reshard_and_reorder(dtype, cone, dim):
    model = _model(cone, dim, dtype)
    before, old = _frame(model, {7: {31: [3, 4], 10: [0, 1]}, 2: {9: [0], 17: [None, 1]}}, dim, cone)
    after, new = _frame(model, {2: {31: [4, 3], 9: [1]}, 7: {17: [None, 1], 10: [1, 0]}}, dim, cone)
    routes = plan_noslip_migration(model, before, after)
    actual = {(route.identity.env_id, route.identity.contact_cand): route for route in routes}
    assert len(actual) == len(routes)
    assert actual.keys() == old.keys() | new.keys()
    history = {location: np.arange(len(location.rows), dtype=dtype) + 100 * env_id + 10 * candidate
               for (env_id, candidate), location in old.items()}
    for key, route in actual.items():
        env_id, candidate = key
        assert route.identity.contact_geom == GEOM[candidate]
        assert route.identity.contact_dim == dim
        assert route.identity.efc_type == (CT.CONTACT_ELLIPTIC if cone == 'elliptic' else CT.CONTACT_PYRAMIDAL)
        assert (route.source, route.target) == (old.get(key), new.get(key))
        if key not in new:
            assert route.action == 'release'
        elif key not in old:
            assert route.action == 'initialize'
        else:
            assert route.action == 'migrate'
            expected = [100 * env_id + 10 * candidate + offset for offset in range(len(new[key].rows))]
            np.testing.assert_array_equal(history[route.source], expected)


def test_same_slot_replacement_release_and_return():
    model = _model()
    before, old = _frame(model, {0: {8: [0, 3]}})
    after, new = _frame(model, {0: {8: [1, 4]}})
    routes = plan_noslip_migration(model, before, after)
    assert {(route.identity.contact_cand, route.action, route.source, route.target) for route in routes} == {
        (0, 'release', old[8, 0], None), (3, 'release', old[8, 3], None),
        (1, 'initialize', None, new[8, 1]), (4, 'initialize', None, new[8, 4])}
    inactive, _ = _frame(model, {0: {8: [0]}})
    inactive[0][1].efc_active[:, 4:] = False
    live, _ = _frame(model, {0: {8: [0]}})
    released, = plan_noslip_migration(model, live, inactive)
    assert released.action == 'release' and released.target is None
    inactive, _ = _frame(model, {0: {8: []}})
    live, _ = _frame(model, {0: {8: [0]}})
    returned, = plan_noslip_migration(model, inactive, live)
    assert returned.action == 'initialize' and returned.source is None


def test_reset_and_reused_local_row():
    model = _model()
    before, _ = _frame(model, {5: {10: [0], 20: [0], 30: [0]}})
    after, _ = _frame(model, {5: {40: [0], 20: [0], 30: [0]}})
    routes = plan_noslip_migration(model, before, after, new_ids=[40], reset_ids=[20])
    assert sorted((route.identity.env_id, route.action) for route in routes) == [
        (10, 'release'), (20, 'initialize'), (20, 'release'), (30, 'keep'), (40, 'initialize')]
    for route in routes:
        assert (route.source is None) == (route.action == 'initialize')
        assert (route.target is None) == (route.action == 'release')


@pytest.mark.parametrize('corruption', ['env', 'candidate', 'row', 'missing', None])
def test_history_ownership(corruption):
    model = _model()
    before, old = _frame(model, {0: {11: [3, 4]}, 1: {12: [3]}})
    after, _ = _frame(model, {1: {11: [4, 3]}, 0: {12: [3]}})
    tags = {slot: ContactIdentity(env, cand, GEOM[cand], 3, CT.CONTACT_ELLIPTIC)
            for (env, cand), slot in old.items()}
    if corruption is None:
        assert len(plan_noslip_migration(model, before, after, history=tags)) == 3
        return
    first = old[11, 3]
    if corruption in ('env', 'candidate'):
        second = old[12, 3] if corruption == 'env' else old[11, 4]
        tags[first], tags[second] = tags[second], tags[first]
    elif corruption == 'row':
        tags[replace(first, rows=(4, 5))] = tags.pop(first)
    else:
        del tags[first]
    with pytest.raises(ValueError, match='history'):
        plan_noslip_migration(model, before, after, history=tags)


@pytest.mark.parametrize(('field', 'column', 'value'), [
    ('efc_type', 5, CT.CONTACT_PYRAMIDAL), ('efc_id', 6, 2), ('efc_active', 4, False),
    ('contact_cand', 1, -1), ('contact_cand', 1, 4), ('contact_geom', 1, (0, 2)), ('contact_dim', 2, 4),
])
def test_invalid_ownership(field, column, value):
    model = _model()
    before, _ = _frame(model, {1: {7: [3, 4]}})
    getattr(before[0][1], field)[0, column] = value
    with pytest.raises(ValueError, match='constraint|identity|duplicate'):
        plan_noslip_migration(model, before, [])


def test_same_candidate_across_batch_boundary():
    model = _model(dtype=np.float32)
    before, old = _frame(model, {4: {env: [None, 0] for env in range(129)}})
    after, new = _frame(model, {core: {env: [0] for env in range(128 - core, -1, -2)} for core in (0, 1)})
    routes = plan_noslip_migration(model, before, after)
    assert len(routes) == 129
    assert {(route.identity.env_id, route.source, route.target) for route in routes} == {
        (env, old[env, 0], new[env, 0]) for env in range(129)}


def test_zero_contact_capacity():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 129, np.float32)
    before = [(Shard(3, 129, enumerate(range(129))), data)]
    after = [(Shard(5, 129, enumerate(reversed(range(129)))), data)]
    assert plan_noslip_migration(model, before, after) == ()
    assert plan_noslip_migration(model, [], []) == ()
