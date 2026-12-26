"""Affine coordinates, serial link sums and world moment balance.

Compare both execution levels with the complete reference exchange.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as schema
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as exchange
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def geometry(dtype):
    return dict(
        reference=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype),
        tets=np.array([[2, 0, 3, 1], [4, 1, 2, 0]]), node_id=np.array([81, 7, 5, 1, 63]),
        element_id=np.array([37, 11]), link_id=np.array([51, 3, 89, 19, 8]),
        points=np.array([[1, 2, 4], [2, 3, -1], [3, 1, 0], [1, 3, 2], [9, 1, 0]], dtype) / 8,
        candidates=np.array([[1, 0], [0, 1], [1, 0], [0, -1], [1, 0]]),
        body_id=np.array([1, 1, 0, 1, 0]), nbody=2,
        local_anchor=np.array([[1, 2, -1], [-3, 2, 0], [0, 0, 0], [2, 2, 3], [-2, 1, 1]], dtype) / 8,
    )


def scene(dtype, count):
    mesh = geometry(dtype)
    model = exchange.bind(**mesh)
    data = schema.make_data(model, count)
    rng = np.random.default_rng(8103)
    for field in (data.position, data.velocity, data.xpos, data.body_velocity, data.omega, data.xquat):
        field[:] = rng.uniform(-0.5, 0.5, field.shape)
    data.position[:] += mesh['reference']
    data.xquat[:] /= np.linalg.norm(data.xquat, axis=-1, keepdims=True)
    env = np.arange(count)[:, None]
    data.fixed[:] = (env + np.arange(5)) % 3 == 0
    data.body_fixed[:] = (env + np.arange(2)) % 3 == 1
    data.active[:] = (env + np.arange(5)) % 7 != 6
    data.stiffness[:] = [1.25, 0.5, 0, 1, 2]
    data.damping[:] = [0.5, 0, 1, 0.75, 1]
    return mesh, model, data


def coordinates(mesh):
    owners = np.array([0, 1, 0, 0, -1])
    weights = np.zeros((len(owners), 4))
    for link, owner in enumerate(owners):
        if owner >= 0:
            vertices = mesh['reference'][mesh['tets'][owner]].astype(float)
            weights[link] = np.linalg.solve(np.c_[vertices, np.ones(4)].T, np.r_[mesh['points'][link], 1.])
    return owners, weights


def reference(mesh, data):
    owners, weights = coordinates(mesh)
    expected = {name: np.zeros(getattr(data, name).shape, float) for name in schema.BINDING.writes}
    expected['active_id'] = np.full(data.active.shape, -1, np.int64)
    for env, link in np.ndindex(data.active.shape):
        body = mesh['body_id'][link]
        arm = np.empty(3)
        mujoco.mju_rotVecQuat(arm, mesh['local_anchor'][link].astype(float), data.xquat[env, body].astype(float))
        anchor = data.xpos[env, body] + arm
        speed = data.body_velocity[env, body] + np.cross(data.omega[env, body], arm)
        expected['anchor_position'][env, link] = anchor
        expected['anchor_velocity'][env, link] = speed
        if owners[link] < 0:
            continue
        nodes = mesh['tets'][owners[link]]
        point = weights[link] @ data.position[env, nodes]
        velocity = weights[link] @ data.velocity[env, nodes]
        expected['point_position'][env, link] = point
        expected['point_velocity'][env, link] = velocity
        if not data.active[env, link]:
            continue
        expected['active_id'][env, link] = mesh['link_id'][link]
        load = data.stiffness[env, link] * (anchor - point) + data.damping[env, link] * (speed - velocity)
        expected['point_force'][env, link] = load
        for node, share in zip(nodes, weights[link], strict=True):
            expected['node_force'][env, node] += share * load
        expected['body_force'][env, body] -= load
        expected['body_torque'][env, body] -= np.cross(anchor - data.xpos[env, body], load)
    for reaction, load, mask in [('node_reaction', 'node_force', data.fixed),
                                 ('body_reaction', 'body_force', data.body_fixed),
                                 ('torque_reaction', 'body_torque', data.body_fixed)]:
        expected[reaction][mask] = -expected[load][mask]
    return expected


def check(actual, expected, dtype):
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert ratio.max(initial=0) <= 1
    return ratio.max(initial=0)


def verify(mesh, model, data):
    saved = {name: getattr(data, name).copy() for name in schema.BINDING.reads + schema.BINDING.writes}
    expected = reference(mesh, data)
    result = exchange.run(model, data)
    for name, original in saved.items():
        np.testing.assert_array_equal(getattr(data, name), original)
    np.testing.assert_array_equal(result.active_id, expected['active_id'], strict=True)
    ratios = []
    for name, target in expected.items():
        if name != 'active_id':
            actual = getattr(result, name)
            assert actual.dtype == data.dtype and actual.shape == target.shape
            ratios.append(check(actual, target, data.dtype))
    np.testing.assert_array_equal(result.point_force[result.active_id < 0], 0)
    for reaction, load, mask in [(result.node_reaction, result.node_force, data.fixed),
                                 (result.body_reaction, result.body_force, data.body_fixed),
                                 (result.torque_reaction, result.body_torque, data.body_fixed)]:
        np.testing.assert_array_equal(reaction[mask], -load[mask])
        np.testing.assert_array_equal(reaction[~mask], 0)
    nodal = result.node_force.astype(float)
    rigid = result.body_force.astype(float)
    ratios.append(check(nodal.sum(1) + rigid.sum(1), np.zeros((data.nenv, 3)), data.dtype))
    moment = np.cross(data.position, nodal).sum(1) + np.cross(data.xpos, rigid).sum(1)
    moment += result.body_torque.sum(1, dtype=float)
    couple = np.cross(expected['point_position'] - expected['anchor_position'], expected['point_force']).sum(1)
    ratios.append(check(moment, couple, data.dtype))
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes_and_bodies(dtype, count):
    mesh, model, data = scene(dtype, count)
    assert exchange.BINDING is schema.BINDING and schema.STAGES == ()
    owners, weights = coordinates(mesh)
    np.testing.assert_array_equal(model.owner, owners)
    np.testing.assert_array_equal(model.weights, weights)
    for name in ('tets', 'node_id', 'element_id', 'link_id', 'body_id', 'local_anchor'):
        np.testing.assert_array_equal(getattr(model, name), mesh[name])
        assert not getattr(model, name).flags.writeable
    verify(mesh, model, data)


def test_next_frame_and_reconnect(dtype):
    mesh, model, data = scene(dtype, 129)
    first = verify(mesh, model, data)
    off = verify(mesh, model, first.replace(active=np.zeros_like(data.active)))
    for name in ('point_force', 'node_force', 'body_force', 'body_torque', 'node_reaction',
                 'body_reaction', 'torque_reaction'):
        np.testing.assert_array_equal(getattr(off, name), 0)
    moved = off.replace(position=data.position + data.velocity / 8, velocity=-data.velocity,
                        xpos=data.xpos + data.body_velocity / 8, xquat=np.roll(data.xquat, 1, axis=-1),
                        omega=-data.omega, active=np.roll(data.active, 1, axis=1))
    second = verify(mesh, model, moved)
    assert not np.array_equal(second.point_position, first.point_position)
    assert not np.array_equal(second.anchor_velocity, first.anchor_velocity)
    repeated = exchange.run(model, second)
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(repeated, name), getattr(second, name))


def test_rigid_following(dtype):
    mesh = geometry(dtype)
    mesh['local_anchor'] = mesh['points'].copy()
    model = exchange.bind(**mesh)
    data = schema.make_data(model, 1)
    data.xquat[:] = [0.5, 0.5, 0.5, 0.5]
    data.xpos[:] = [2, -1, 3]
    data.body_velocity[:] = [0.25, 1, -1]
    data.omega[:] = [1, -0.5, 2]
    rotated = mesh['reference'][:, [2, 0, 1]]
    data.position[:] = rotated + data.xpos[0, 0]
    data.velocity[:] = data.body_velocity[0, 0] + np.cross(data.omega[0, 0], rotated)
    data.active[:] = True
    data.stiffness[:] = 2
    data.damping[:] = 3
    result = verify(mesh, model, data)
    np.testing.assert_array_equal(result.point_force, 0)


def test_reordered_slots(dtype):
    mesh, model, data = scene(dtype, 7)
    baseline = reference(mesh, data)
    owners, _ = coordinates(mesh)
    nodes = np.array([4, 1, 0, 3, 2])
    links = np.array([3, 0, 4, 2, 1])
    for name in ('reference', 'node_id'):
        mesh[name] = mesh[name][nodes]
    mesh['tets'] = np.argsort(nodes)[mesh['tets'][::-1]]
    mesh['element_id'] = mesh['element_id'][::-1]
    mesh['candidates'] = np.array([1, 0, 1, 1, 0])
    for name in ('link_id', 'points', 'candidates', 'body_id', 'local_anchor'):
        mesh[name] = mesh[name][links]
    remapped = exchange.bind(**mesh)
    reordered = data.replace(position=data.position[:, nodes], velocity=data.velocity[:, nodes],
                             fixed=data.fixed[:, nodes], active=data.active[:, links],
                             stiffness=data.stiffness[:, links], damping=data.damping[:, links])
    result = exchange.run(remapped, reordered)
    bound = owners[links] >= 0
    np.testing.assert_array_equal(remapped.owner >= 0, bound)
    np.testing.assert_array_equal(remapped.element_id[remapped.owner[bound]], model.element_id[owners[links[bound]]])
    np.testing.assert_array_equal(result.active_id, baseline['active_id'][:, links])
    ratios = []
    for name, target in baseline.items():
        if name == 'active_id':
            continue
        if name.startswith(('point', 'anchor')):
            target = target[:, links]
        elif name.startswith('node'):
            target = target[:, nodes]
        ratios.append(check(getattr(result, name), target, dtype))


@pytest.mark.parametrize('mode', ['spring', 'damper'])
def test_eccentric_support(dtype, mode):
    mesh, model, data = scene(dtype, 7)
    data.fixed[:] = True
    data.body_fixed[:] = True
    data.active[:] = False
    data.active[:, 0] = True
    if mode == 'spring':
        data.damping[:] = 0
    else:
        data.stiffness[:] = 0
    result = verify(mesh, model, data)
    assert np.all(np.linalg.norm(result.body_torque[:, 1], axis=-1) > 0)
    np.testing.assert_array_equal(result.body_force[:, 0], 0)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)


@pytest.mark.parametrize('count', [0, 129])
def test_empty_links(dtype, count):
    mesh = geometry(dtype)
    for name in ('points', 'candidates', 'local_anchor', 'body_id', 'link_id'):
        mesh[name] = mesh[name][:0]
    model = exchange.bind(**mesh)
    data = schema.make_data(model, count)
    result = exchange.run(model, data)
    assert result.active_id.shape == (count, 0)
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name), getattr(data, name))


@pytest.mark.parametrize('name', ['node_id', 'link_id', 'element_id'])
def test_duplicate_identity(name):
    mesh = geometry(np.float64)
    mesh[name][0] = mesh[name][1]
    with pytest.raises(ValueError, match='identities'):
        exchange.bind(**mesh)


def test_invalid_inputs():
    mesh, model, data = scene(np.float32, 7)
    mesh['body_id'][0] = -1
    with pytest.raises(IndexError, match='body slot'):
        exchange.bind(**mesh)
    with pytest.raises(TypeError, match='active'):
        exchange.run(model, data.replace(active=data.active.astype(int)))
    with pytest.raises(ValueError, match='velocity'):
        exchange.run(model, data.replace(velocity=data.velocity[:, :-1]))
    with pytest.raises(ValueError, match='nonnegative'):
        exchange.run(model, data.replace(damping=-data.damping))


def _scene(mode, count):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
    points = np.array([[2, 2, 0], [1, 3, -2], [3, 1, 1], [0, 0, 8], [9, 0, 0]], np.float32) / 8
    bodies = np.array([1, 1, 0, 1, 2])
    anchors = np.array([[1, 2, 0], [-1, 2, 3], [2, 0, 1], [1, -3, 2], [0, 1, 0]], np.float32) / 8
    identities = np.array([2**24 + 3, 47, 0, 83, 12])
    order = np.arange(5)
    if mode == 'single':
        order = order[:1]
    elif mode == 'empty':
        order = order[:0]
    elif mode == 'unbound':
        tets = tets[:0]
    elif mode == 'no_nodes':
        reference, tets = reference[:0], tets[:0]
    elif mode == 'permuted':
        order = np.array([4, 1, 3, 0, 2])
        tets = tets[::-1, ::-1]
    elif mode == 'shared':
        points[:] = 0
        bodies[:] = 1
        anchors[:] = 0
    model = numpy_ref.bind(reference, tets, points[order], np.tile([1, 0], (len(order), 1)), bodies[order],
                           anchors[order], 3, link_id=identities[order])
    data = schema.make_data(model, count)
    rng = np.random.default_rng(181 + count)
    for name in ('position', 'velocity', 'xpos', 'body_velocity', 'omega', 'xquat'):
        field = getattr(data, name)
        field[:] = rng.uniform(-.5, .5, field.shape)
    data.position[:] += reference
    data.xquat[:] /= np.linalg.norm(data.xquat, axis=-1, keepdims=True)
    data.stiffness[:] = rng.uniform(.25, 2, data.active.shape)
    data.damping[:] = rng.uniform(.25, 1, data.active.shape)
    env = np.arange(count)[:, None]
    data.fixed[:] = (env + np.arange(model.nnode)) % 3 == 0
    data.body_fixed[:] = (env + np.arange(model.nbody)) % 2 == 0
    data.active[:] = (env + order) % 5 != 3
    if mode == 'shared':
        data.position[:] = 0
        data.xpos[:] = [1, -2, 3]
        data.damping[:] = 0
        data.stiffness[:] = [1, 2, 3, 4, 5]
        data.active[:] = True
    elif mode == 'disabled':
        data.active[:] = False
    elif mode == 'fixed':
        data.fixed[:] = True
        data.body_fixed[:] = True
    elif mode == 'free':
        data.fixed[:] = False
        data.body_fixed[:] = False
    elif mode == 'spring':
        data.damping[:] = 0
    elif mode == 'drag':
        data.stiffness[:] = 0
    elif mode == 'spin':
        data.stiffness[:] = 0
        data.body_velocity[:] = 0
        data.velocity[:] = 0
    elif mode == 'zero':
        data.stiffness[:] = 0
        data.damping[:] = 0
    for name in schema.BINDING.writes:
        getattr(data, name).fill(999)
    return model, data


def _check(actual, expected):
    worst = {}
    for name in schema.BINDING.writes:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'active_id':
            np.testing.assert_array_equal(value, target)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all()
        target = target.astype(np.float64)
        ratio = abs(value - target) / ((abs(target) + 1) * (16 * np.finfo(np.float32).eps))
        worst[name] = float(ratio.max(initial=0))
        assert worst[name] <= 1, (name, worst[name], np.unravel_index(ratio.argmax(), ratio.shape))
    np.testing.assert_array_equal(actual.point_force[expected.active_id == -1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('mode', 'count'), [
    ('single', 1), ('shared', 7), ('fixed', 7), ('free', 7), ('disabled', 7), ('unbound', 1), ('empty', 7),
    ('spring', 7), ('drag', 7), ('spin', 7), ('zero', 1), ('permuted', 7), ('wide', 129), ('deform', 7),
    ('reconnect', 7), ('reorder', 129), ('no_nodes', 1),
])
def test_exchange(level, mode, count, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel as device

    model, data = _scene(mode, count)
    group = 2 if mode == 'wide' else 1
    kernel = device.build(model, G=group)
    assert kernel is device.build(model, G=group)
    assert device.BINDING is schema.BINDING
    assert (kernel.reads, kernel.writes) == (schema.BINDING.reads, schema.BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
        if mode == 'shared':
            info = kernel.compile()
            assert Path(info['neff']).stat().st_size and info['compiled_opcodes']
    batches = 0
    simulate = kernel.simulate_batch

    def launch(*args):
        nonlocal batches
        batches += 1
        if level == 'nki':
            with _testing.simulator_only():
                return simulate(*args)
        folder = tmp_path / str(batches)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, results = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
        report = resources(folder)
        assert Path(neff).stat().st_size and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        return results

    monkeypatch.setattr(kernel, 'simulate_batch', launch)
    expected = numpy_ref.run(model, data)
    actual = kernel.simulate(data)
    _check(actual, expected)
    frames = 1
    if mode == 'shared':
        np.testing.assert_array_equal(actual.node_force[:, 0], np.tile([15, -30, 45], (count, 1)))
        np.testing.assert_array_equal(actual.body_force[:, 1], -actual.node_force[:, 0])
    if mode == 'reorder':
        order = np.random.default_rng(19).permutation(count)
        reordered = data.replace(**{name: getattr(data, name)[order] for name in kernel.reads})
        following = kernel.simulate(reordered)
        _check(following, numpy_ref.run(model, reordered))
        for name in kernel.writes:
            np.testing.assert_array_equal(getattr(following, name), getattr(actual, name)[order])
        frames += 1
    if mode in ('deform', 'reconnect'):
        if mode == 'reconnect':
            off = actual.replace(active=np.zeros_like(data.active))
            actual = kernel.simulate(off)
            _check(actual, numpy_ref.run(model, off))
            frames += 1
        updated = actual.replace(active=np.ones_like(data.active), position=data.position * 1.25,
                                 velocity=-data.velocity, xpos=data.xpos + .25, xquat=np.roll(data.xquat, 1, axis=-1),
                                 omega=-data.omega, fixed=~data.fixed, body_fixed=~data.body_fixed)
        following = kernel.simulate(updated)
        _check(following, numpy_ref.run(model, updated))
        assert np.any(following.point_position != actual.point_position)
        assert np.any(following.anchor_position != actual.anchor_position)
        frames += 1
    assert batches == frames * ((count + 128 * group - 1) // (128 * group))
