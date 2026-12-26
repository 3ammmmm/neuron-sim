import numpy as np
import pytest

from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports
from neuron_sim.coupling.cloth_rigid.cloth_coupling_shard import Location, map_cloth_coupling
from neuron_sim.runtime.shard.shard_state_migration import Slot
from neuron_sim.cloth.core import cloth_step_state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state


def batch(envs, *, reverse=False):
    size = len(envs)

    def rows(values, dtype=np.int32):
        array = np.array(values, dtype)
        if reverse:
            array = array[::-1]
        return np.broadcast_to(array, (size, *array.shape)).copy()

    data = dict(
        cloth_env_id=np.array(envs, np.int32), cloth_count=np.full(size, 5, np.int32),
        cloth_position=np.zeros((size, 6, 3), np.float32), exchange_xpos=np.zeros((size, 2, 3), np.float32),
        cloth_seam_id=rows([7, 8]), cloth_seam_active=rows([True, True], bool),
        cloth_seam_damage=rows([.25, .5], np.float32),
        cloth_seam_edges=rows([[[0, 1], [3, 4]], [[1, 2], [2, 3]]]),
        cloth_face_id=rows([20, 21]), cloth_faces=rows([[0, 1, 2], [2, 3, 4]]),
        exchange_face_active=rows([True, True], bool), exchange_attachment_id=rows([7, 8, 9]),
        exchange_attachment_face=rows([20, 21, 20]), exchange_attachment_seam=rows([-1, -1, 7]),
        exchange_body=rows([1, 1, 0]), exchange_active=rows([True, True, True], bool),
    )
    data['cloth_seam_damage'] += (data['cloth_env_id'][:, None] % 8) / 32
    return data


@pytest.mark.parametrize('size', [1, 7, 129])
def test_connection_table(size):
    ids = list(range(100, 100 + size))
    before = {3: batch(ids[::2]), 5: batch(ids[1::2])}
    after = {core: batch(ids[::-1][core::3], reverse=True) for core in range(3)}
    for data in after.values():
        env = data['cloth_env_id']
        data['cloth_seam_active'][:, 1] = env % 2 == 0
        data['exchange_active'][:, 2] = env % 4 < 2
        data['exchange_active_id'] = np.full((len(env), 3), -1, np.int32)
        data['cloth_faces'][:, 1] = [4, 1, 2]
        data['cloth_seam_edges'][:, 1, 0] = [4, 1]
    original = map_cloth_coupling(before)
    result = map_cloth_coupling(after, original)
    assert len(result.rows) == size
    assert len(result.seams) == 2 * size
    assert len(result.attachments) == 3 * size
    assert result.released_attachments == {(env, 7) for env in ids if env % 4 >= 2}
    for offset, env in enumerate(ids):
        source = Slot(3 + 2 * (offset % 2), offset // 2)
        target = Slot((size - 1 - offset) % 3, (size - 1 - offset) // 3)
        assert result.rows[env] == target
        seam_on, link_on = ((True, True), (False, True), (True, False), (False, False))[offset % 4]
        for column, (identity, active, damage, edges) in enumerate((
            (7, seam_on, .25, ((4, 1), (3, 4))), (8, True, .5, ((1, 2), (2, 3))),
        )):
            seam = result.seams[env, identity]
            assert seam.source == Location(source, column)
            assert seam.target == Location(target, 1 - column)
            assert (seam.active, seam.damage, seam.edges) == (active, damage + env % 8 / 32, edges)
        for column, (identity, body, nodes, active, effective) in enumerate((
            (7, 1, (4, 1, 2), link_on, link_on), (8, 1, (2, 3, 4), True, True),
            (9, 0, (4, 1, 2), True, seam_on),
        )):
            link = result.attachments[env, identity]
            assert link.source == Location(source, column)
            assert link.target == Location(target, 2 - column)
            assert (link.body, link.nodes, link.active, link.effective) == (body, nodes, active, effective)


@pytest.mark.parametrize('field,other,error', [
    ('cloth_seam_active', 'exchange_active', 'seam history'),
    ('exchange_active', 'cloth_seam_active', 'released attachment'),
])
def test_release_survives_multiple_moves(field, other, error):
    first = batch([12, 11])
    first[field][1, 0] = False
    history = map_cloth_coupling({0: first})
    first[field][:] = True
    moved = batch([11], reverse=True)
    moved[field][0, -1] = False
    history = map_cloth_coupling({4: moved, 6: batch([12])}, history)
    assert history.seams[11, 7].active != history.attachments[11, 7].active
    assert history.seams[12, 7].active and history.attachments[12, 7].active
    for swap in (False, True):
        current = batch([12, 11])
        current[other][1, 0] = not swap
        with pytest.raises(ValueError, match=error):
            map_cloth_coupling({1: current}, history)


def test_new_identity_not_old_slot_and_no_resurrection_after_removal():
    first = batch([1])
    first['exchange_active'][0, 0] = False
    history = map_cloth_coupling({0: first})
    replacement = batch([1])
    replacement['exchange_attachment_id'][0, 0] = 2**24 + 1
    replacement['exchange_body'][0, 0] = 0
    current = map_cloth_coupling({1: replacement}, history)
    new = current.attachments[1, 2**24 + 1]
    assert new.source is None and new.effective
    assert current.released_attachments == {(1, 7)}
    with pytest.raises(ValueError, match='released attachment'):
        map_cloth_coupling({0: batch([1])}, current)


def test_face_mask_is_not_a_release():
    data = batch([0])
    data['exchange_face_active'][0, 0] = False
    masked = map_cloth_coupling({0: data})
    assert not masked.released_attachments
    assert [link.effective for link in masked.attachments.values()] == [False, True, False]
    restored = map_cloth_coupling({1: batch([0])}, masked)
    assert all(link.effective for link in restored.attachments.values())


def test_removed_links_cannot_return_through_padding():
    history = map_cloth_coupling({0: batch([2])})
    data = batch([2])
    data['exchange_active'][:] = False
    data['exchange_attachment_id'][:] = -1
    data['exchange_body'][:] = -1
    empty = map_cloth_coupling({1: data}, history)
    assert not empty.attachments
    assert empty.released_attachments == {(2, 7), (2, 8), (2, 9)}
    with pytest.raises(ValueError, match='released attachment'):
        map_cloth_coupling({2: batch([2])}, empty)
    data['exchange_active'][0, 0] = True
    with pytest.raises(ValueError, match='invalid attachment_id'):
        map_cloth_coupling({1: data}, history)


@pytest.mark.parametrize('field,value,error', [
    ('cloth_seam_id', 8, 'duplicate seam_id'), ('exchange_attachment_id', 8, 'duplicate attachment_id'),
    ('cloth_face_id', 21, 'duplicate face_id'), ('cloth_seam_edges', 5, 'node slot'),
    ('cloth_faces', -1, 'node slot'), ('exchange_body', 2, 'attachment reference'),
    ('exchange_body', 0, 'rebound'), ('exchange_attachment_face', 21, 'rebound'),
    ('cloth_seam_damage', .125, 'rollback'), ('cloth_seam_damage', np.nan, 'invalid seam damage'),
    ('cloth_seam_damage', 1, 'invalid seam damage'), ('cloth_seam_id', 3, 'changed environment or seam'),
])
def test_invalid_migration(field, value, error):
    history = map_cloth_coupling({0: batch([5])})
    data = batch([5])
    data[field].flat[0] = value
    with pytest.raises(ValueError, match=error):
        map_cloth_coupling({1: data}, history)


def test_environment_coverage():
    history = map_cloth_coupling({1: batch([4, 6])})
    with pytest.raises(ValueError, match='duplicate env_id'):
        map_cloth_coupling({2: batch([4, 6]), 3: batch([4])}, history)
    with pytest.raises(ValueError, match='changed environment'):
        map_cloth_coupling({2: batch([4])}, history)


def test_packed_ports_without_seams():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    mesh = cloth_batch_state.bind(points, points, np.array([[0, 1, 2]]), 1, 2, 3)
    model = cloth_step_state.bind(mesh)
    data = cloth_step_state.pack(model, cloth_batch_state.create(mesh, [9, 2]))
    zeros = np.zeros((2, 1, 3), np.float32)
    rigid = dict(env_id=[2, 9], xpos=zeros, xquat=np.tile(np.array([1, 0, 0, 0], np.float32), (2, 1, 1)),
                 body_velocity=zeros, omega=zeros)
    links = dict(env_id=[2, 9], attachment_id=[[0], [0]], active=[[False], [True]], attachment_face=0,
                 attachment_seam=-1, body=0, weights=[1, 0, 0], local_offset=zeros, stiffness=1, damping=0)
    packed = cloth_rigid_ports.pack(model, data, rigid, links)
    history = map_cloth_coupling({5: packed})
    assert not history.seams
    assert history.released_attachments == {(2, 0)}
    assert history.attachments[9, 0].effective
    assert history.attachments[9, 0].nodes == (0, 1, 2)
