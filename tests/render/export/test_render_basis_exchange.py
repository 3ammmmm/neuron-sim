"""Independent frame, triangle and screen-space checks for world exchange.

Run render_basis_exchange frames through NKI and one reusable scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.export.render_instances import reference as render_instances
from neuron_sim.render.export.render_basis_exchange.reference import render_basis_exchange
from neuron_sim.render.export.render_motion.reference import MotionFrame, render_motion
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1)


def scene(dtype, nenv=1, step=0):
    env = np.arange(nenv)
    shift = env.astype(dtype) / 512
    xpos = np.zeros((nenv, 1, 3), dtype)
    xpos[:, 0, 0] = shift + step / 8
    xpos[:, 0, 2] = -3
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype)
    instances = render_instances.run(
        xpos, np.tile(rotation, (nenv, 1, 1, 1)), np.zeros(3, int),
        np.array([[0, .25, .5], [.25, 0, 0], [0, -.5, -.25]], dtype),
        np.tile(np.eye(3, dtype=dtype), (3, 1, 1)), np.array([[2, .5, 1], [-1, 2, .5], [1, 1, 1]], dtype),
        np.array([31, 7, 42]), (env[:, None] + np.arange(3) + step) % 4 != 2)
    instances.instance_id[:] += (env[:, None] % 7) * 100
    view = np.tile(np.eye(4, dtype=dtype), (nenv, 2, 1, 1))
    view[:, 1, :2, :2] = [[0, 1], [-1, 0]]
    view[:, 1, 1, 3] = shift - step / 16
    view[:, 0, 0, 3] = -.25
    axes = np.tile(np.array([[0, .6, -.8], [0, .8, .6], [1, 0, 0]], dtype), (nenv, 1, 1))
    axes[::2, 0] *= -1
    velocity = np.tile(np.array([[1, 2, -3], [-.25, .5, 2], [0, 0, 0]], dtype), (nenv, 1, 1))
    velocity[:, 0, 1] += shift
    return dict(instances=instances, view=view, camera_id=env[:, None] * 10 + [3, 6],
                camera_active=np.column_stack((env >= 0, env % 5 != 3)), linear_velocity=velocity,
                angular_velocity=np.roll(velocity, 1, axis=-1), basis=axes,
                length_scale=np.array([.25, 2, 3], dtype)[env % 3])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_homogeneous_and_projection(dtype, nenv):
    data = scene(dtype, nenv)
    source = data['instances']
    source.instance_id[:] += 2**35
    active = source.visible
    cameras = data['camera_active']
    result = render_basis_exchange(**data)
    np.testing.assert_array_equal(result.instance_id, np.where(active, source.instance_id, -1), strict=True)
    np.testing.assert_array_equal(result.camera_id, np.where(cameras, data['camera_id'], -1), strict=True)
    for field in (result.transform, result.normal, result.linear_velocity, result.angular_velocity,
                  result.reverse_winding):
        assert not field[~active].any()
    assert not result.view[~cameras].any()
    change = np.tile(np.eye(4), (nenv, 1, 1))
    change[:, :3, :3] = data['basis'].astype(float) * data['length_scale'][:, None, None]
    world = change[:, None] @ source.world.astype(float)
    check(result.transform[active], world[active], dtype)
    check(result.normal[active], np.linalg.inv(world[active, :3, :3]).transpose(0, 2, 1), dtype)
    check(result.view[cameras], (data['view'].astype(float) @ np.linalg.inv(change[:, None]))[cameras], dtype)
    projection = np.array([[1.5, 0, .125, 0], [0, 2, 0, 0], [0, 0, -1, -1], [0, 0, -1, 0]], dtype)
    point = np.array([.125, -.25, .0625, 1], dtype)
    valid = cameras[:, :, None] & active[:, None, :]
    expected = (projection.astype(float) @ data['view'][:, :, None] @ source.world[:, None] @ point)[valid]
    actual = (projection @ result.view[:, :, None] @ result.transform[:, None] @ point)[valid]
    check(actual[:, :2] / actual[:, 3:], expected[:, :2] / expected[:, 3:], dtype)


def test_triangle_winding_and_axial_velocity(dtype):
    data = scene(dtype, 129)
    result = render_basis_exchange(**data)
    active = data['instances'].visible
    edges = np.array([[1, 0, 1], [0, 1, -.5]], dtype)
    moved = edges @ result.transform[active, :3, :3].transpose(0, 2, 1)
    face = np.cross(moved[:, 0], moved[:, 1])
    normal = result.normal[active] @ np.cross(*edges)
    wrong = (face * normal).sum(axis=1) < 0
    assert wrong.any() and (~wrong).any()
    np.testing.assert_array_equal(result.reverse_winding[active], wrong, strict=True)
    face[result.reverse_winding[active]] *= -1
    check(face / np.linalg.norm(face, axis=1, keepdims=True),
          normal / np.linalg.norm(normal.astype(float), axis=1, keepdims=True), dtype)
    axes = data['basis'].astype(float)
    units = data['length_scale'][:, None, None]
    velocity = data['linear_velocity'].astype(float)
    spin = data['angular_velocity'].astype(float)
    offset = np.array([.5, -.25, .75])
    check(result.linear_velocity[active], (units * (velocity @ axes.transpose(0, 2, 1)))[active], dtype)
    cofactors = np.cross(axes[:, :, [1, 2, 0]], axes[:, :, [2, 0, 1]], axis=1)
    check(result.angular_velocity[active], (spin @ cofactors.transpose(0, 2, 1))[active], dtype)
    external_offset = units * (axes @ offset)[:, None]
    actual = result.linear_velocity + np.cross(result.angular_velocity, external_offset.astype(dtype))
    expected = units * ((velocity + np.cross(spin, offset)) @ axes.transpose(0, 2, 1))
    check(actual[active], expected[active], dtype)


def test_round_trip(dtype):
    data = scene(dtype, 129)
    result = render_basis_exchange(**data)
    source = data['instances']
    active = source.visible
    cameras = data['camera_active']
    exchanged = render_instances.RenderInstances(result.transform, result.normal, result.instance_id, active)
    back = render_basis_exchange(exchanged, result.view, result.camera_id, result.linear_velocity,
                                 result.angular_velocity, data['basis'].transpose(0, 2, 1),
                                 1 / data['length_scale'], cameras)
    for actual, expected in ((back.transform, source.world), (back.normal, source.normal),
                             (back.linear_velocity, data['linear_velocity']),
                             (back.angular_velocity, data['angular_velocity'])):
        check(actual[active], expected[active].astype(float), dtype)
    check(back.view[cameras], data['view'][cameras].astype(float), dtype)
    np.testing.assert_array_equal(back.reverse_winding, active & [False, True, False])


def test_cross_frame_motion(dtype):
    frames = []
    for step in (0, 1):
        data = scene(dtype, 129, step)
        data['basis'] = np.roll(data['basis'], step, axis=0)
        data['length_scale'] *= 2**step
        result = render_basis_exchange(**data)
        clip = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -1], [0, 0, -1, 0]], dtype) @ result.view
        packed = render_visibility(result.transform, [0, 0, 0, .25, .25, .25], clip, result.instance_id,
                                   1, result.camera_id >= 0, result.instance_id >= 0)
        frames.append(MotionFrame(packed.instance_id, packed.transform, packed.count, clip, result.camera_id))
    motion = render_motion(frames[1], frames[0], [[0, 0, 0]])
    valid = np.zeros_like(motion.history_valid)
    expected = np.zeros(motion.displacement.shape)
    for env, camera in np.ndindex(129, 2):
        if camera and env % 5 == 3:
            assert frames[1].count[env, camera] == 0
            continue
        slot = 0
        for row, depth in enumerate([3, 3.25, 3]):
            if (env + row + 1) % 4 == 2:
                continue
            if (env + row) % 4 != 2:
                valid[env, camera, slot] = True
                expected[env, camera, slot, 0, camera] = (.09375 if camera else .0625) / depth
            slot += 1
        assert frames[1].count[env, camera] == slot
    np.testing.assert_array_equal(motion.history_valid, valid)
    check(motion.displacement, expected, dtype)
    assert not motion.displacement[~valid].any()


@pytest.mark.parametrize('scale', [0, -1, np.inf, np.nan])
def test_invalid_units(dtype, scale):
    data = scene(dtype, 7)
    data['length_scale'][4] = scale
    with pytest.raises(ValueError, match='length_scale'):
        render_basis_exchange(**data)


def test_inactive_payload_is_not_evaluated(dtype):
    data = scene(dtype, 7)
    source = data['instances']
    source.visible[:] = False
    data['camera_active'][:] = False
    for field in (source.world, source.normal, data['view'], data['linear_velocity'], data['angular_velocity']):
        field[:] = np.inf
    with np.errstate(all='raise'):
        result = render_basis_exchange(**data)
    for field in (result.transform, result.normal, result.view, result.linear_velocity, result.angular_velocity,
                  result.reverse_winding):
        assert not field.any()
    assert (result.instance_id == -1).all() and (result.camera_id == -1).all()


def test_mismatched_camera_units_change_projection(dtype):
    data = scene(dtype)
    data.update(basis=np.eye(3, dtype=dtype), length_scale=100)
    result = render_basis_exchange(**data)
    point = result.transform[0, 0, :, 3]
    original = data['view'][0, 0] @ data['instances'].world[0, 0, :, 3]
    correct = result.view[0, 0] @ point
    wrong = data['view'][0, 0] @ point
    check(correct, original.astype(float), dtype)
    assert abs(wrong[0] / wrong[2]) < abs(original[0] / original[2])


def test_shear_is_not_a_basis_rotation(dtype):
    data = scene(dtype)
    data['basis'][0, 0] += data['basis'][0, 1]
    with pytest.raises(ValueError, match='orthogonal'):
        render_basis_exchange(**data)


def kernel_check(actual, expected):
    assert actual._fields == expected._fields
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if reference.dtype != np.float32:
            np.testing.assert_array_equal(value, reference, strict=True, err_msg=name)
            continue
        active = expected.camera_id >= 0 if name == 'view' else expected.instance_id >= 0
        np.testing.assert_array_equal(value[~active], reference[~active], strict=True)
        target = reference.astype(np.float64)
        error = abs(value - target)
        ratios = error / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        worst = np.unravel_index(ratios.argmax(), ratios.shape)
        assert ratios[worst] <= 1, name


def compile_replay(kernel, frame, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compile_trn2(kernel.function, *next(kernel.batches(frame)),
                                     artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return initial, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.export.render_basis_exchange import kernel as exchange
    args = scene(np.float32, 7)
    spec, frame = exchange.bind(**args)
    kernel = exchange.build(spec)
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        initial, launch = compile_replay(kernel, frame, tmp_path_factory.mktemp('exchange'))
        kernel_check(kernel.run(frame, lambda *inputs: initial), render_basis_exchange(**args))

    def execute(data, *, change_padding=False):
        shape, current = exchange.bind(**data)
        assert shape == spec and exchange.build(shape) is kernel
        remaining = current.nenv

        def checked_launch(*inputs):
            nonlocal remaining
            if change_padding and remaining < 128:
                for value in inputs:
                    value[remaining:] = value[0]
            remaining -= 128
            outputs = launch(*inputs)
            world, normal, ids, visible, view, cameras, _, linear, angular, _, _ = inputs
            for result, source in zip(outputs, (world, normal, visible, ids, view, cameras, linear, angular),
                                      strict=True):
                assert result.shape == source.shape and result.dtype == source.dtype
            assert np.isin(outputs[2], [0, 1]).all()
            return outputs

        actual = kernel.run(current, checked_launch)
        assert -128 < remaining <= 0
        kernel_check(actual, render_basis_exchange(**data))
        return actual

    return execute


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frame(run, nenv):
    data = scene(np.float32, nenv)
    source = data['instances']
    source.instance_id[:] += 2**60 + 2**32 - 33
    data['camera_id'][:] += 2**54 + 2**31
    data['camera_id'][-1, 0] = np.iinfo(np.int64).max
    data['linear_velocity'][-1, 0] = [.125, -.375, 2]
    result = run(data)
    valid = data['camera_active'][:, :, None] & source.visible[:, None, :]
    point = np.array([.125, -.25, .0625, 1])[:, None]
    actual = (result.view[:, :, None].astype(float) @ (result.transform[:, None] @ point))[valid]
    expected = (data['view'][:, :, None].astype(float) @ (source.world[:, None] @ point))[valid]
    assert np.all(abs(actual - expected) <= 16 * np.finfo(np.float32).eps * (1 + abs(expected)))


def test_rebind_handedness_and_units(run):
    data = scene(np.float32, 129)
    data.update(basis=np.eye(3, dtype=np.float32), length_scale=1.)
    before = run(data)
    data['basis'] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    after = run(data)
    np.testing.assert_array_equal(before.reverse_winding ^ after.reverse_winding, data['instances'].visible)
    data['length_scale'] = 3.75
    scaled = run(data)
    np.testing.assert_array_equal(scaled.angular_velocity, after.angular_velocity)
    assert not np.array_equal(scaled.linear_velocity, after.linear_velocity)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_runtime_mesh_and_motion(run, nenv):
    data = scene(np.float32, nenv, step=1)
    source = data['instances']
    stretch = np.array([-.75, 2, .125], np.float32)
    source.world[..., :3, :3] *= stretch
    source.normal[:] /= stretch
    data['angular_velocity'][:] += [.125, 3, -2]
    data['camera_active'][:] = True
    data['view'][:, 1, :3, 3] += [.5, -.25, 2]
    data['basis'][:] = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], np.float32) / 3
    run(data)


def test_tail_isolation(run):
    data = scene(np.float32, 129)
    data['basis'][-1, 1] *= -1
    data['length_scale'][-1] = 7.25
    data['camera_active'][-1] = [False, True]
    data['instances'].visible[-1] = [False, True, True]
    original = run(data)
    changed = run(data, change_padding=True)
    for actual, expected in zip(changed, original, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_inactive_payload(run):
    data = scene(np.float32, 129)
    source = data['instances']
    source.visible[::2] = False
    data['camera_active'][::3] = False
    for field in (source.world, source.normal, data['linear_velocity'], data['angular_velocity']):
        field[~source.visible] = np.inf
    data['view'][~data['camera_active']] = np.nan
    run(data)


def test_wrong_axial_sign_rejected(run):
    data = scene(np.float32, 1)
    assert np.linalg.det(data['basis'][0]) < 0
    actual = run(data)
    wrong = actual._replace(angular_velocity=-actual.angular_velocity)
    with pytest.raises(AssertionError, match='angular_velocity'):
        kernel_check(wrong, render_basis_exchange(**data))
