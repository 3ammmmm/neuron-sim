"""Independent camera-space geometry and viewport checks.

Compare all runtime camera ports in NKI and physical-memory trn2 BIR simulation.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.export.external_camera_packet.reference import external_camera_packet
from neuron_sim.render.export.external_camera_packet.reference import external_camera_packet as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    error = abs(actual.astype(np.float64) - expected) / (1 + abs(expected))
    ratio = error.max() / (16 * np.finfo(dtype).eps)
    assert ratio <= 1


def _apply(matrix, points):
    columns = np.concatenate((points, np.ones_like(points[..., :1])), axis=-1)
    result = columns @ matrix.swapaxes(-2, -1)
    return result[..., :3] / result[..., 3:]


def _scene(dtype, nenv):
    rng = np.random.default_rng(79)
    position = rng.uniform(-0.5, 0.5, (nenv, 2, 3)).astype(dtype)
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 2, 3, 3)))
    lens = np.array([[381.25, 420, 281.5, 193], [260, 180.5, 235, 162.25]], dtype)
    rect = np.array([[71, 43, 641, 479], [819, 95, 501, 301]], dtype)
    near = np.array([0.75, 1.125], dtype)
    far = np.array([3.25, 4.75], dtype)
    return position, rotation.astype(dtype), lens, rect, near, far


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('reverse', [False, True])
def test_frustum_corners_and_pixels(dtype, nenv, reverse):
    inputs = _scene(dtype, nenv)
    packet = external_camera_packet(*inputs, orthographic=[False, True], reverse_z=reverse)
    np.testing.assert_array_equal(packet.valid, np.ones((nenv, 2), bool), strict=True)
    for matrix in packet[:-1]:
        assert matrix.shape == (nenv, 2, 4, 4) and matrix.dtype == dtype and matrix.flags.c_contiguous

    position, rotation, lens, rect, near, far = (field.astype(np.float64) for field in inputs)
    for camera in range(2):
        left, top, width, height = rect[camera]
        fx, fy, cx, cy = lens[camera]
        start, end = near[camera], far[camera]
        samples = [(col, row, depth) for depth in (start, end) for col in (0, width) for row in (0, height)]
        samples.extend([(cx, cy, start), (cx, cy, end), (93.5, 71.5, 1.875), (319.5, 266.5, 2.625)])
        col, row, depth = np.array(samples).T
        factor = depth if camera == 0 else np.ones_like(depth)
        local = np.column_stack(((col - cx) * factor / fx, (cy - row) * factor / fy, -depth))
        world = local @ rotation[:, camera].transpose(0, 2, 1) + position[:, camera, None]
        fraction = (depth - start) / (end - start)
        if camera == 0:
            fraction *= end / depth
        zbuffer = 1 - fraction if reverse else fraction
        ndc = np.column_stack((2 * col / width - 1, 1 - 2 * row / height, zbuffer))
        pixels = np.column_stack((left + col, top + row, zbuffer))
        clip_w = packet.projection[:, camera, 3] @ np.column_stack((local, np.ones_like(depth))).T
        np.testing.assert_array_equal(clip_w, np.broadcast_to(factor, clip_w.shape))
        for matrix, source, target in (
            (packet.view, world, local), (packet.inverse_view, local, world),
            (packet.projection, local, ndc), (packet.inverse_projection, ndc, local),
            (packet.view_projection, world, ndc), (packet.inverse_view_projection, ndc, world),
            (packet.ndc_to_pixel, ndc, pixels), (packet.pixel_to_ndc, pixels, ndc),
        ):
            _check(_apply(matrix[:, camera], source), target, dtype)
        projected = _apply(packet.view_projection[:, camera], world)
        recovered = _apply(packet.inverse_view_projection[:, camera], projected)
        _check(recovered, world, dtype)


def test_mixed_depth_endpoints(dtype):
    position = np.zeros((2, 2, 3), dtype)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (2, 2, 3, 3))
    reverse = np.array([[False, True], [True, False]])
    packet = external_camera_packet(position, rotation, [16, 12, 9, 4], [2, 3, 32, 16], 1, 2,
                                    orthographic=[True, False], reverse_z=reverse)
    points = np.array([[0.25, -0.5, -1], [0.25, -0.5, -2]], dtype)
    pixels = _apply(packet.ndc_to_pixel @ packet.view_projection, points)
    expected = np.array([[[15, 13], [15, 13]], [[15, 13], [13, 10]]], dtype)
    np.testing.assert_array_equal(pixels[..., :2], np.broadcast_to(expected, pixels[..., :2].shape), strict=True)
    np.testing.assert_array_equal(pixels[..., 2], np.stack((reverse, ~reverse), -1).astype(dtype), strict=True)
    restored = _apply(packet.inverse_view_projection @ packet.pixel_to_ndc, pixels)
    np.testing.assert_array_equal(restored, np.broadcast_to(points, restored.shape), strict=True)


def test_invalid_rows_are_isolated(dtype):
    position, rotation, lens, rect, near, far = _scene(dtype, 129)
    fields = [np.broadcast_to(field, (129, *field.shape)).copy() for field in (lens, rect, near, far)]
    lens, rect, near, far = fields
    inputs = position, rotation, lens, rect, near, far
    clean = external_camera_packet(*inputs, orthographic=[True, False])
    near[0, 0] = 0
    near[1, 1] = -1
    far[2, 0] = near[2, 0]
    far[3, 1] = 0.5
    far[4, 0] = np.inf
    near[5, 1] = np.nan
    rotation[6, 0] = 0
    rotation[7, 1, :, 0] *= -1
    position[8, 0, 1] = np.nan
    lens[9, 1, 0] = 0
    rect[10, 0, 3] = -2
    lens[11, 1, 2] = np.inf
    rotation[128, 1, 0, 0] = np.inf
    expected = np.ones((129, 2), bool)
    expected[np.arange(12), np.arange(12) % 2] = False
    expected[128, 1] = False
    with np.errstate(all='raise'):
        packet = external_camera_packet(*inputs, orthographic=[True, False])
    np.testing.assert_array_equal(packet.valid, expected, strict=True)
    for actual, ref in zip(packet[:-1], clean[:-1], strict=True):
        np.testing.assert_array_equal(actual[expected], ref[expected], strict=True)
        np.testing.assert_array_equal(actual[~expected], 0)


CASES = ('endpoints', 'off_center', 'ortho', 'reverse', 'mixed', 'broadcast', 'gram', 'bad_pose', 'bad_optics',
         'bad_clip', 'tail', 'motion')


def scene(case, nenv=None):
    if nenv is None:
        nenv = {'endpoints': 1, 'tail': 129}.get(case, 7)
    shape = (nenv, 2)
    env, slot = np.indices(shape)
    rng = np.random.default_rng(179 + nenv)
    position = rng.uniform(-2, 2, (*shape, 3)).astype(np.float32)
    rotation, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    rotation = rotation.astype(np.float32)
    lens = np.tile(np.array([[381.25, 420, 281.5, 193], [260, 180.5, 235, 162.25]], 'f'), (nenv, 1, 1))
    rect = np.tile(np.array([[71, 43, 641, 479], [819, 95, 501, 301]], 'f'), (nenv, 1, 1))
    lens[..., 0] += env % 31
    rect[..., 3] += env % 11
    near = (.75 + slot * .375 + (env % 5) / 32).astype('f')
    far = (3.25 + slot * 1.5 + (env % 7) / 8).astype('f')
    modes = dict(orthographic=(env + slot) % 2 == 0, reverse_z=(env // 2 + slot) % 2 == 1)
    if case == 'endpoints':
        position.fill(0)
        rotation[:] = np.eye(3)
        return (position, rotation, [16, 12, 9, 4], [2, 3, 32, 16], 1, 2), modes
    if case == 'off_center':
        modes = {}
    elif case == 'ortho':
        modes = dict(orthographic=True, reverse_z=[False, True])
    elif case == 'reverse':
        modes = dict(orthographic=[True, False], reverse_z=True)
    elif case == 'broadcast':
        modes = dict(orthographic=slot[0] == 1, reverse_z=env[:, :1] % 2 == 0)
        return (position, rotation, lens[0], rect[:, :1], near[:, :1], far[0]), modes
    elif case == 'gram':
        rotation[:] = np.eye(3)
        rotation[:, 0, 0, 1] = 16 * np.finfo('f').eps
        rotation[:, 1, 0, 1] = 17 * np.finfo('f').eps
    elif case == 'bad_pose':
        rotation[0, 1, :, 0] *= -1
        rotation[1, 0, 0] = 0
        rotation[2, 1, 1, 2] = np.inf
        rotation[3, 0, 2, 1] = np.nan
        position[4, 1, 0] = np.nan
        position[5, 0, 2] = -np.inf
        rotation[6, 1, :, 2] *= 1.01
    elif case == 'bad_optics':
        near[0, 0] = 0
        far[1, 1] = near[1, 1]
        far[2, 0] = np.inf
        rect[3, 1, 3] = -2
        lens[4, 0, 1] = 0
        lens[5, 1, 2] = np.nan
        lens[6, 0, 0] = np.finfo('f').max
    elif case == 'bad_clip':
        near[:4, 0] = [-1, np.inf, np.nan, far[3, 0] + 1]
        far[4:, 1] = [-np.inf, 0, np.nan]
    elif case == 'tail':
        rect[127, 0, 0] = np.inf
        near[128, 1] = np.nan
    return (position, rotation, lens, rect, near, far), modes


def check(case, args, modes, packet):
    expected = reference(*args, **modes)
    assert_array_equal(packet.valid, expected.valid, strict=True)
    if case in ('bad_pose', 'bad_optics', 'bad_clip', 'gram'):
        assert_array_equal(packet.valid.sum(axis=1), 1)
    elif case == 'tail':
        assert_array_equal(packet.valid[127:129], [[False, True], [True, False]])
    else:
        assert packet.valid.all()
    worst = (0., '', ())
    for name, actual, target in zip(expected._fields[:-1], packet[:-1], expected[:-1], strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        assert_array_equal(actual[~expected.valid], 0.)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64)))
        ratio = np.abs(actual.astype(np.float64) - target) / bound
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (name, location, actual[location], target[location], ratio.max())
        worst = max(worst, (float(ratio.max()), name, location))
    if case == 'endpoints':
        points = np.array([[.25, -.5, -1, 1], [.25, -.5, -2, 1]], dtype='f').T
        clip = packet.ndc_to_pixel @ packet.view_projection @ points
        pixels = clip / clip[..., 3:, :]
        assert_array_equal(pixels[0, :, :3], [[[15, 15], [13, 13], [0, 1]], [[15, 13], [13, 10], [1, 0]]])


def exercise(case, run):
    args, modes = scene(case)
    packet = run(*args, **modes)
    check(case, args, modes, packet)
    if case == 'motion':
        args[0][:, 0] += [.25, -.75, 1.5]
        args[1][:, 0] = np.roll(args[1][:, 0], 1, axis=-1)
        moved = run(*args, **modes)
        check(case, args, modes, moved)
        assert np.all(np.any(packet.view[:, 0] != moved.view[:, 0], axis=(1, 2)))
        for before, after in zip(packet, moved, strict=True):
            assert_array_equal(before[:, 1], after[:, 1], strict=True)
        args[2][:, 1, 2] += 17
        args[3][:, 1, 0] -= 9
        args[4][:, 1] *= .5
        modes['reverse_z'][:, 1] ^= True
        updated = run(*args, **modes)
        check(case, args, modes, updated)
        for before, after in zip(moved, updated, strict=True):
            assert_array_equal(before[:, 0], after[:, 0], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.render.export.external_camera_packet import kernel as camera
    exercise(case, camera.external_camera_packet)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.external_camera_packet import kernel as camera
    folder = tmp_path_factory.mktemp('camera_packet')
    compiler = compiled_support.namespace()
    args, modes = scene('mixed')
    spec, data = camera.bind(*args, **modes)
    kernel = camera.build(spec)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == 17
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    tables = (work / 'act_info.json').resolve(strict=True)
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink(missing_ok=True)
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    def run(*args, **modes):
        layout, bound = camera.bind(*args, **modes)
        assert layout == spec
        batches = [replay(batch) for batch in kernel.batches(bound)]
        assert len(batches) == (bound.nenv + 127) // 128
        fields = []
        for parts, sample, name in zip(zip(*batches, strict=True), first, kernel.writes, strict=True):
            assert all(part.shape == sample.shape and part.dtype == sample.dtype for part in parts)
            fields.append(np.concatenate(parts)[:bound.nenv].reshape(getattr(bound, name).shape))
        assert fields[-1].dtype == np.int32
        assert_array_equal(fields[-1], fields[-1].astype(bool))
        return camera.CameraPacket(*fields[:-1], fields[-1].astype(bool))

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(compiled, case):
    exercise(case, compiled)
