"""Material identity, snapshot transport and independent wrench balances, then the kernel against the reference.

The kernel cases compare full snapshot writes with the reference and with an independent C-rotation check.
"""

import inspect
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as exchange
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as numpy_ref
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import static as ports
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING
from tests.support import compiled


def _scene(dtype, batch=1):
    rng = np.random.default_rng(8204)

    def vectors(size):
        return rng.uniform(-.5, .5, (batch, size, 3)).astype(dtype)

    def rows(values):
        return np.repeat(np.array(values)[None], batch, axis=0)

    quat = rng.normal(size=(batch, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return dict(
        position=vectors(5), velocity=vectors(5), count=rows(5),
        faces=rows([[0, 1, 2], [2, 1, 3]]), face_id=rows([17, 4]), face_active=rows([True, True]),
        seam_id=rows([8, 3]), seam_active=rows([True, True]), xpos=vectors(2), xquat=quat.astype(dtype),
        body_velocity=vectors(2), omega=vectors(2), attachment_id=rows([31, 8, 55, 0]), active=rows([True] * 4),
        attachment_face=rows([4, 17, 17, 4]), attachment_seam=rows([3, -1, 8, -1]), body=rows([1, 0, 1, 1]),
        weights=rows([[.25, .5, .25], [0, .25, .75], [.5, .125, .375], [1, 0, 0]]).astype(dtype),
        local_offset=vectors(4), stiffness=rows([1.25, .5, 0, 1]).astype(dtype),
        damping=rows([.75, 0, .25, .5]).astype(dtype),
    )


def _reference(data):
    state = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in data.items()}
    ids = np.full_like(state['attachment_id'], -1)
    point, speed, target, motion, pull = (np.zeros_like(state['weights']) for _ in range(5))
    node = np.zeros_like(state['position'])
    reaction, torque = (np.zeros_like(state['xpos']) for _ in range(2))
    moment = np.zeros((len(node), 3))
    for env, link in np.ndindex(ids.shape):
        index = env, link
        if not state['active'][index]:
            continue
        seam = state['attachment_seam'][index]
        if seam != -1 and seam not in state['seam_id'][env, state['seam_active'][env]]:
            continue
        for slot, face in enumerate(state['face_id'][env]):
            if face != state['attachment_face'][index] or not state['face_active'][env, slot]:
                continue
            ids[index] = state['attachment_id'][index]
            corners = state['faces'][env, slot]
            weights = state['weights'][index]
            point[index] = weights @ state['position'][env, corners]
            speed[index] = weights @ state['velocity'][env, corners]
            body = env, state['body'][index]
            offset = np.empty(3)
            mujoco.mju_rotVecQuat(offset, state['local_offset'][index], state['xquat'][body])
            target[index] = state['xpos'][body] + offset
            motion[index] = state['body_velocity'][body] + np.cross(state['omega'][body], offset)
            gap = target[index] - point[index]
            drag = state['damping'][index] * (motion[index] - speed[index])
            pull[index] = state['stiffness'][index] * gap + drag
            moment[env] -= np.cross(gap, drag)
            for corner, weight in zip(corners, weights, strict=True):
                force = weight * pull[index]
                node[env, corner] += force
                reaction[body] -= force
                torque[body] += np.cross(force, target[index] - state['xpos'][body])
    return (ids, point, speed, target, motion, pull, node, reaction, torque), moment


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items()}
    expected, moment = _reference(data)
    actual = exchange.run(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    np.testing.assert_array_equal(actual.active_id, expected[0])
    dtype = data['position'].dtype
    limit = 16 * np.finfo(dtype).eps

    def ratio(value, reference):
        error = abs(value.astype(float) - reference) / (1 + abs(reference)) / limit
        assert np.all(error <= 1), error.max()
        return error.max(initial=0)

    errors = []
    for value, reference in zip(actual[1:], expected[1:], strict=True):
        assert value.dtype == dtype and value.shape == reference.shape
        errors.append(ratio(value, reference))
        np.testing.assert_array_equal(value[reference == 0], 0)
    node, body, torque = (field.astype(float) for field in actual[-3:])
    errors.append(ratio(node.sum(1) + body.sum(1), np.zeros_like(moment)))
    total = np.cross(data['position'], node).sum(1) + (np.cross(data['xpos'], body) + torque).sum(1)
    errors.append(ratio(total, moment))
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('batch', [1, 7, 129])
def test_snapshot_and_shared_nodes(dtype, batch):
    data = _scene(dtype, batch)
    data['face_id'][1::2] = [4, 17]
    data['seam_id'][2::3] = [3, 8]
    data['face_active'][3::5, 1] = False
    data['seam_active'][1::4, 0] = False
    data['active'][2::7, 1] = False
    data['faces'][1::3, 0, 0] = 4
    data['active'][127:128] = False
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_ports_and_repeat_without_integration(dtype):
    assert exchange.BINDING is ports.BINDING
    assert ports.BINDING.segment == 'cloth_rigid_exchange'
    assert tuple(inspect.signature(exchange.run).parameters) == ports.BINDING.reads
    assert exchange.Exchange._fields == ports.BINDING.writes
    assert set(ports.BINDING.reads).isdisjoint(ports.BINDING.writes)
    data = _scene(dtype)
    first = _reference_check(data)
    second = exchange.run(*(data[key] for key in ports.BINDING.reads))
    for original, repeated in zip(first, second, strict=True):
        np.testing.assert_array_equal(original, repeated)
        assert not np.shares_memory(original, repeated)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_rebind_and_current_corners(dtype):
    data = _scene(dtype)
    _reference_check(data)
    data['seam_active'][0, 1] = False
    data['face_active'][0, 0] = False
    data['faces'][0, 0] = -1
    data['local_offset'][0, :3] = np.nan
    np.testing.assert_array_equal(_reference_check(data).active_id, [[-1, -1, -1, 0]])
    data['seam_active'][:] = True
    data['face_active'][:] = True
    data['faces'][0, 0] = [4, 1, 2]
    data['face_id'][0] = [4, 17]
    data['local_offset'][0, :3] = [.25, 0, -.125]
    data['attachment_id'][0, 2] = 81
    data['attachment_face'][0, 1] = 4
    data['xquat'][0, 1] = [.5, .5, -.5, .5]
    data['position'][0, 4] += .5
    result = _reference_check(data)
    np.testing.assert_array_equal(result.active_id, [[31, 8, 81, 0]])
    assert np.any(result.node_force[0, 4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_split_and_same_step_seam_failure(dtype):
    data = _scene(dtype, 2)
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype)
    model = cloth.bind(points, np.zeros_like(points), data['faces'][0], [.5, .5], [1] * 4, 6,
                       seam_sides=[[[0, 1], [1, 0]]])
    snapshot = cloth.create(model, [12, 8], release=[[False], [True]])
    snapshot.position[1, 4:, 2] = .25
    updated, _, _ = cloth.loads(model, snapshot,
                                crease=dict(yield_min=-1, yield_max=1, stiffness=1, damping=0),
                                seam=dict(stiffness=4, damping=0, strength=.5, rate=1, dt=1))
    data['attachment_face'][:] = [1, 0, 0, 1]
    data['attachment_seam'][:] = [0, -1, 0, -1]
    for field in ('position', 'velocity', 'count', 'faces', 'face_id', 'seam_id', 'seam_active'):
        data[field] = getattr(updated, field)
    result = _reference_check(data)
    np.testing.assert_array_equal(result.active_id, [[31, 8, 55, 0], [-1, 8, -1, 0]])
    np.testing.assert_array_equal(result.point_position[:, 3, 2], [0, .25])
    np.testing.assert_array_equal(result.node_force[0, 4:], 0)
    assert np.any(result.node_force[1, 4:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rigid_motion(dtype):
    data = _scene(dtype)
    data['position'][0] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    data['xquat'][:] = [1, 0, 0, 0]
    data['xpos'][:] = [.25, -.5, .125]
    data['omega'][:] = [1, 2, -1]
    data['body_velocity'][:] = [-1, 2, .5]
    data['velocity'][:] = data['body_velocity'][:, :1] + np.cross(
        data['omega'][:, :1], data['position'] - data['xpos'][:, :1])
    data['local_offset'][0] = [[.5, 1, -.125], [0, 1.25, -.125], [-.125, .875, -.125], [-.25, 1.5, -.125]]
    result = _reference_check(data)
    for load in result[5:]:
        np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pure_couple(dtype):
    data = _scene(dtype)
    data['active'][:] = [True, True, False, False]
    data['body'][:] = 0
    data['weights'][:] = [1, 0, 0]
    data['xpos'][:] = 0
    data['xquat'][:] = [.5, .5, .5, .5]
    data['local_offset'][0, :2] = [[1, 0, 0], [-1, 0, 0]]
    data['position'][0, [2, 0]] = [[1, 1, 0], [-1, -1, 0]]
    data['stiffness'][:] = 1
    data['damping'][:] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(result.body_force, 0)
    np.testing.assert_array_equal(result.body_torque[0, 0], [0, 0, -2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_missing_and_disabled(dtype):
    data = _scene(dtype)
    data['attachment_face'][0, 0] = 999
    data['attachment_seam'][0, 1] = 777
    data['active'][0, 2:] = False
    data['attachment_id'][0, 2:] = -1
    data['weights'][:] = np.nan
    data['body'][:] = -1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.active_id, -1)
    for load in result[1:]:
        np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_links(dtype):
    data = _scene(dtype, 7)
    for key in ports.BINDING.reads[12:]:
        data[key] = data[key][:, :0]
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['attachment_id', 'face_id', 'seam_id'])
def test_duplicate_identity(dtype, field):
    data = _scene(dtype, 7)
    data[field][6, 1] = data[field][6, 0]
    with pytest.raises(ValueError, match='duplicate'):
        exchange.run(**data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reject_stale_node_slot(dtype):
    data = _scene(dtype)
    data['count'][0] = 4
    data['faces'][0, 1, 2] = 4
    with pytest.raises(IndexError, match='live node'):
        exchange.run(**data)


CASES = ('eccentric', 'fixed', 'shared', 'couple', 'seam', 'face', 'missing', 'released', 'empty',
         'unsewn', 'split', 'rebind', 'tail', 'wide_ids', 'stationary', 'groups', 'single')


def _snapshot(case):
    batch = {'eccentric': 1, 'couple': 1, 'tail': 129, 'groups': 19}.get(case, 7)
    data = _scene(np.float32, batch)
    if case == 'fixed':
        data['velocity'][:, 1] = 0
        data['body_velocity'][:, 1] = data['omega'][:, 1] = 0
    elif case == 'shared':
        data['body'][:] = 0
        data['attachment_face'][:] = 17
    elif case == 'couple':
        data['active'][:, 2:] = False
        data['body'][:] = 0
        data['weights'][:] = [1, 0, 0]
        data['xpos'][:] = 0
        data['xquat'][:] = [1, 0, 0, 0]
        data['local_offset'][:, :2] = [[0, 1, 0], [0, -1, 0]]
        data['position'][:, [2, 0]] = [[1, 1, 0], [-1, -1, 0]]
        data['stiffness'][:] = 1
        data['damping'][:] = 0
    elif case == 'seam':
        data['seam_active'][::2] = False
        data['seam_id'][1::2, 0] = 99
    elif case == 'face':
        data['face_active'][:, 0] = False
        data['faces'][:, 0] = -1
        data['weights'][:, 1:3] = data['local_offset'][:, 1:3] = np.nan
        data['stiffness'][:, 1:3] = np.nan
    elif case == 'missing':
        data['attachment_face'][:, :2] = 33
        data['attachment_seam'][:, 2:] = 45
        data['body'][:] = -1
    elif case == 'released':
        data['active'][:] = False
        data['attachment_id'][:] = -1
        data['damping'][:] = np.nan
    elif case == 'empty':
        for key in BINDING.reads[12:]:
            data[key] = data[key][:, :0]
    elif case == 'unsewn':
        for key in ('seam_id', 'seam_active'):
            data[key] = data[key][:, :0]
    elif case == 'split':
        data['count'][::2] = 4
        data['position'][::2, 4] = np.nan
        data['faces'][1::2, 1] = [4, 3, 1]
    elif case in ('tail', 'groups'):
        data['faces'][1::3, 0] = [4, 1, 2]
        data['body'][::2] = 1 - data['body'][::2]
        data['face_active'][1::5, 1] = False
        data['seam_active'][::4, 0] = False
        data['active'][-2] = False
        data['attachment_id'][-1] += 1000
    elif case == 'wide_ids':
        data['face_id'][:] = [2**26, 2**26 + 1]
        data['attachment_face'][:] = data['face_id'][:, [0, 1, 0, 1]]
        data['seam_id'][:] = [2**25, 2**25 + 1]
        data['attachment_seam'][:, :2] = data['seam_id']
        data['seam_active'][:, 0] = False
        data['attachment_id'] += 2**28
    elif case == 'stationary':
        for key in ('position', 'velocity', 'xpos', 'body_velocity', 'omega', 'local_offset'):
            data[key][:] = 0
    elif case == 'single':
        for key in BINDING.reads[12:]:
            data[key] = data[key][:, :1]
    return data


def _kernel_check(actual, expected):
    assert actual._fields == BINDING.writes
    np.testing.assert_array_equal(actual.active_id, expected[0])
    worst = (0., '', 0)
    for name, got, want in zip(BINDING.writes[1:], actual[1:], expected[1:], strict=True):
        assert got.dtype == np.float32 and got.shape == want.shape
        ratio = abs(got.astype(float) - want) / ((1 + abs(want)) * (16 * np.finfo(np.float32).eps))
        assert (ratio <= 1).all(), (name, ratio.max())
        np.testing.assert_array_equal(got[want == 0], 0, err_msg=name)
        if ratio.size:
            worst = max(worst, (float(ratio.max()), name, int(ratio.max((1, 2)).argmax())))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_exchange(case, level, tmp_path):
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _snapshot(case)
    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    sizes = tuple(max(1, data[key].shape[1]) for key in ('position', 'face_id', 'seam_id', 'xpos', 'attachment_id'))
    program = kernel.build(sizes, G=2 if case == 'groups' else 1)
    assert program.reads == BINDING.reads and program.writes == BINDING.writes
    assert program.sbuf_peak <= 212984
    launches = 0

    def launch(current, *args):
        nonlocal launches
        assert current is program
        launches += 1
        if level == 'nki':
            return current.simulate_batch(*args)
        compiler = compiled.namespace()
        folder = tmp_path / str(launches)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](current.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        return outputs

    frames = 3 if case == 'rebind' else 1
    for frame in range(frames):
        if frame == 1:
            data['active'][:, 3] = False
            data['seam_active'][:, 1] = False
            data['face_active'][:, 0] = False
        elif frame == 2:
            data['active'][:] = data['seam_active'][:] = data['face_active'][:] = True
            data['body'][:] = 1 - data['body']
            data['face_id'][:] = [4, 17]
            data['faces'][:, 0] = [4, 2, 1]
            data['attachment_face'][:, 1] = 4
            data['attachment_id'][:, 0] = 87
            data['local_offset'] *= -1
        expected = numpy_ref.run(**data)
        independent, _ = _reference(data)
        before = {key: value.copy() for key, value in data.items()}
        with simulator_only() if level == 'nki' else nullcontext():
            actual = kernel.run(**data, program=program, launch=launch)
        _kernel_check(actual, expected)
        _kernel_check(actual, independent)
        for key, value in before.items():
            np.testing.assert_array_equal(data[key], value)
        if case == 'couple':
            np.testing.assert_array_equal(actual.body_torque[0, 0], [0, 0, -2])
        if case == 'fixed':
            assert actual.node_force[:, 1].any() and actual.body_force[:, 1].any()
        if case == 'eccentric':
            assert actual.body_torque.any()
    assert launches == frames * (2 if case == 'tail' else 1)
