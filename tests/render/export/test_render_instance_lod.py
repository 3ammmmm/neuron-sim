from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.export.render_instance_lod.reference import render_instance_lod
from neuron_sim.render.export.render_visibility.reference import render_visibility
from neuron_sim.runtime import launcher, loader
from neuron_sim.render.export.render_instance_lod.reference import render_instance_lod as reference
from tests.support import compiled
from tests.support.chip_probe import resources

PERSPECTIVE = np.array([[1, 0, .25, 0], [0, 1.5, -.125, 0], [0, 0, -1, -2], [0, 0, -1, 0]])
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check_size(actual, reference, dtype, thresholds):
    assert actual.dtype == dtype
    reference = np.asarray(reference, float)
    if dtype == np.float32:
        ratio = np.abs(actual.astype(float) - reference) / (LIMIT * (np.abs(reference) + 1))
        close = np.zeros(reference.shape, bool)
        for limit in thresholds:
            close |= abs(reference - limit) < LIMIT * (limit + 1)
        assert not close.any()
        assert np.all(ratio <= 1)
    else:
        assert_array_equal(actual, reference)


@pytest.mark.parametrize('depth', [0., 1.25, 2.75, 5.25, 16.5])
def test_distance_and_near_intersections(dtype, depth):
    bounds = np.array([[[.375, -.25, -depth, .5, .125, 1.5], [2, .125, -depth, .25, .75, 1.5]]], dtype)
    clip = PERSPECTIVE.astype(dtype)[None, None]
    result = render_instance_lod(bounds, [[[True, True]]], [5, 9], clip, 8, [800, 480], [310, 93])
    expected = []
    for center_x, center_y, center_z, half_x, half_y, half_z in bounds[0].astype(float):
        depths = [max(1., -center_z - half_z), -center_z + half_z]
        projected = [((center_x + sign_x * half_x - .25 * distance) / distance,
                      (1.5 * (center_y + sign_y * half_y) + .125 * distance) / distance)
                     for sign_x, sign_y, distance in product((-1, 1), (-1, 1), depths)]
        expected.append((np.ptp(projected, axis=0) * [400, 240]).max())
    check_size(result.pixel_size[0, 0], expected, dtype, [310, 93])
    assert_array_equal(result.level[0, 0], [0 if size >= 310 else 1 if size >= 93 else 2 for size in expected])
    assert_array_equal(result.near_clipped, np.full((1, 1, 2), depth < 2.5))


def test_translated_side_camera_and_orthographic_near_cut(dtype):
    view = np.array([[0, 0, 1, -3], [0, 1, 0, 0], [-1, 0, 0, 2], [0, 0, 0, 1]], dtype)
    ortho_clip = np.diag([1., 1., -.5, 1.])
    ortho_clip[2, 3] = -1.5
    clip = np.array([[PERSPECTIVE @ view, ortho_clip @ view]], dtype)
    bounds = np.array([[[3.25, 0, 3.5, .75, .125, .25], [6, 0, 3.5, 0, .125, .25]]], dtype)
    result = render_instance_lod(bounds, np.ones((1, 2, 2), bool), [8, 9], clip, [1, 2], [512, 128], [145, 65])
    check_size(result.pixel_size, [[[160, 32], [128, 128]]], dtype, [145, 65])
    assert_array_equal(result.near_clipped, [[[True, False], [True, False]]])
    assert_array_equal(result.level, [[[0, 2], [1, 1]]])


def test_visibility_input_and_stable_groups(dtype):
    transform = np.tile(np.eye(4, dtype=dtype), (1, 6, 1, 1))
    transform[..., 2, 3] = [-8, -2, -4, -8, -4, -2]
    transform[0, 5, 0, 3] = 20
    clip = np.array([[PERSPECTIVE, np.diag([.5, 1, .0625, 1])]], dtype)
    ids = np.array([50, 7, 92, 4, 0, 23])
    scene = render_visibility(transform, [0, 0, 0, .5, .125, 0], clip, ids, [3, 3, 1, 1, 3, 3], [1, 2], True)
    result = render_instance_lod(scene.world_aabb, scene.visible, ids, clip, [11, 12], [[1024, 256], [320, 448]],
                                 [200, 90])
    check_size(result.pixel_size, [[[64, 256, 128, 64, 128, 0], [80, 80, 0, 0, 80, 0]]], dtype, [200, 90])
    assert_array_equal(result.level, [[[2, 0, 1, 2, 1, -1], [2, 2, -1, -1, 2, -1]]])
    assert_array_equal(result.source, [[[1, 2, 4, 0, 3, -1], [0, 1, 4, -1, -1, -1]]])
    assert_array_equal(result.instance_id, [[[7, 92, 0, 50, 4, -1], [50, 7, 0, -1, -1, -1]]])
    assert_array_equal(result.count, [[[1, 2, 2], [0, 0, 3]]])
    assert_array_equal(result.history.instance_id, [[[50, 7, 92, 4, 0, -1], [50, 7, -1, -1, 0, -1]]])
    assert not result.history_valid.any()


def ortho(dtype, widths, ids, previous=None, visible=True, cameras=(3,), reset=False, zoom=1.):
    widths = np.atleast_2d(widths)
    bounds = np.zeros((*widths.shape, 6), dtype)
    bounds[..., 3] = widths / 256
    clip = np.tile(np.eye(4, dtype=dtype), (len(widths), len(cameras), 1, 1))
    clip[..., 0, 0] = zoom
    mask = np.broadcast_to(visible, (*clip.shape[:2], widths.shape[1]))
    return render_instance_lod(bounds, mask, ids, clip, cameras, [256, 128], [100, 40], .25, previous, reset)


def test_zoom_hysteresis_and_multi_level_jumps(dtype):
    history = None
    for pixels, level in [(110, 0), (90, 0), (76, 0), (74, 1), (105, 1), (124, 1), (126, 0),
                          (20, 2), (45, 2), (51, 1), (34, 1), (29, 2), (180, 0)]:
        result = ortho(dtype, [128], [7], history, zoom=pixels / 128)
        check_size(result.pixel_size, [[[pixels]]], dtype, [100, 40, 75, 125, 30, 50])
        assert result.level.item() == level
        assert result.history_valid.item() == (history is not None)
        assert_array_equal(result.count[0, 0], np.eye(3, dtype=int)[level])
        history = result.history


def test_exact_boundary_convention():
    first = ortho(np.float64, [100, 40, 15, 65], [1, 2, 3, 4])
    assert_array_equal(first.level, [[[0, 1, 2, 1]]])
    second = ortho(np.float64, [75, 125, 50, 30], [1, 2, 3, 4], first.history)
    assert_array_equal(second.level, [[[0, 0, 1, 1]]])


def test_float32_threshold_batch():
    widths = np.arange(36, 165, dtype=np.float32)
    bounds = np.zeros((129, 1, 6), np.float32)
    bounds[:, 0, 3] = widths / 256
    bounds[:, 0, 2] = -3
    bounds[0, 0, 2] = -1
    clip = np.tile(PERSPECTIVE.astype(np.float32), (129, 1, 1, 1))
    clip[..., 0, 2] = 0
    bounds[1:, 0, 3] *= 3
    result = render_instance_lod(bounds, np.ones((129, 1, 1), bool), [99], clip, 0, [256, 128], [100])
    check_size(result.pixel_size[:, 0, 0], widths, np.float32, [])
    near = np.abs(-bounds[:, 0, 2] - 1) < LIMIT * 2
    boundary = np.abs(widths - 100) < LIMIT * 101
    assert near.mean() <= .01 and boundary.mean() <= .01
    assert not result.near_clipped[~near].any()
    levels = result.level[:, 0, 0]
    assert np.isin(levels[boundary], [0, 1]).all()
    assert_array_equal(levels[~boundary], (widths[~boundary] < 100).astype(int))
    assert_array_equal(result.count[:, 0], np.eye(2, dtype=int)[levels])


def test_reorder_replacement_and_snapshot(dtype):
    ids = np.array([70, 3, 8])
    cameras = np.array([5])
    first = ortho(dtype, [130, 65, 20], ids, cameras=cameras)
    ids[:] = 0
    cameras[:] = 0
    first.level[:] = -1
    second = ortho(dtype, [45, 90, 90, 45], [8, 99, 70, 3], first.history, cameras=[5])
    assert_array_equal(second.level, [[[2, 1, 0, 1]]])
    assert_array_equal(second.history_valid, [[[True, False, True, True]]])
    assert_array_equal(second.instance_id, [[[70, 99, 3, 8]]])
    assert_array_equal(first.history.level, [[[0, 1, 2]]])
    assert_array_equal(first.history.instance_id, [[[70, 3, 8]]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history_isolated_by_view_and_environment(dtype, nenv):
    env = np.arange(nenv)
    reset = env % 5 == 3
    fine = env % 2 == 0
    first = ortho(dtype, np.where(fine, 150, 60)[:, None], [42], cameras=[1, 2, 3], zoom=[1, .5, 1])
    second = ortho(dtype, np.full((nenv, 1), 90), [42], first.history, cameras=[1, 2, 4], reset=reset)
    expected = np.ones((nenv, 3, 1), int)
    expected[fine & ~reset, 0, 0] = 0
    assert_array_equal(second.level, expected)
    assert_array_equal(second.history_valid[..., 0], (~reset[:, None]) & [True, True, False])
    assert_array_equal(second.count, np.eye(3, dtype=int)[expected[..., 0]])
    assert_array_equal(second.history.camera_id, np.tile([1, 2, 4], (nenv, 1)))


def test_invisible_frame_clears_history(dtype):
    first = ortho(dtype, [150, 15], [0, 1])
    empty = ortho(dtype, [np.nan, np.nan], [0, 1], first.history, visible=False)
    for field in (empty.source, empty.instance_id, empty.level, empty.history.level, empty.history.instance_id):
        assert_array_equal(field, [[[-1, -1]]])
    for field in (empty.pixel_size, empty.near_clipped, empty.count, empty.history_valid):
        assert not field.any()
    restored = ortho(dtype, [90, 45], [0, 1], empty.history)
    assert not restored.history_valid.any()
    assert_array_equal(restored.level, [[[1, 1]]])


@pytest.mark.parametrize('ncam,ninst', [(0, 4), (3, 0), (2, 3)])
def test_single_level_zero_extent_and_empty_axes(dtype, ncam, ninst):
    shape = (1, ncam, ninst)
    bounds = np.zeros((1, ninst, 6), dtype)
    clip = np.tile(np.eye(4, dtype=dtype), (1, ncam, 1, 1))
    result = render_instance_lod(bounds, np.ones(shape, bool), np.arange(ninst), clip, np.arange(ncam), [8, 8], [])
    assert_array_equal(result.level, np.zeros(shape, np.int32), strict=True)
    assert_array_equal(result.pixel_size, np.zeros(shape, dtype), strict=True)
    assert_array_equal(result.count, np.full((1, ncam, 1), ninst, np.int32), strict=True)
    assert_array_equal(result.source, np.broadcast_to(np.arange(ninst), shape))


def test_duplicate_visible_identity():
    with pytest.raises(ValueError, match='duplicate'):
        ortho(np.float64, [60, 90], [7, 7])


@pytest.mark.parametrize('thresholds,margin', [([4, 7], 0), ([10, 10], .1), ([0], .2), ([10], -1), ([10], 1)])
def test_invalid_policy(thresholds, margin):
    with pytest.raises(ValueError, match='thresholds'):
        render_instance_lod(np.zeros((1, 1, 6)), [[[True]]], [8], np.eye(4)[None, None], 0, [8, 8], thresholds, margin)


CASES = ('ortho', 'perspective', 'oblique', 'near', 'multiple', 'tail', 'reorder', 'reset', 'replace',
         'hidden', 'empty', 'single', 'zoom', 'threshold', 'scaled', 'resize', 'roundtrip')


def scene(name):
    from neuron_sim.render.export.render_instance_lod import kernel as lod

    envs = {'ortho': 1, 'tail': 129, 'threshold': 129, 'scaled': 128}.get(name, 7)
    channels = 2 if name in ('multiple', 'reset', 'replace') else 1
    count = 0 if name == 'empty' else 5
    env = np.arange(envs)
    bounds = np.zeros((envs, count, 6), np.float32)
    bounds[..., 3] = np.array([45, 134, 70, 15, 110])[:count] / 256
    bounds[..., 4] = .03125
    matrix = np.tile(np.eye(4, dtype=np.float32), (envs, channels, 1, 1))
    matrix[:, :, 0, 0] = np.array([1., .5])[:channels]
    visible = np.ones((envs, channels, count), bool)
    ids = np.array([2**31 - 1, 2**31 - 2, 3, 0, 65539], np.int32)[:count]
    cameras = np.broadcast_to(np.array([2**60 + 1, 2**60 + 2])[:channels], (envs, channels)).copy()
    limits = [100, 40]
    if name in ('perspective', 'oblique', 'near', 'multiple'):
        matrix[:, 0] = [[1.125, 0, .25, 0], [0, 1.5, -.125, 0], [0, 0, -1, -2], [0, 0, -1, 0]]
        bounds[..., :2] = np.random.default_rng(158).uniform(-.5, .5, (envs, count, 2))
        bounds[..., 2] = [-2.7, -1.25, -3.5, -1.375, -4.125]
        bounds[..., 5] = [.3125, .5, .25, .75, .125]
        if channels == 2:
            matrix[:, 1, 2, 2] = .125
            visible[:, 1, 1::2] = False
        if name == 'oblique':
            matrix[:, 0, 2, :2] = [.3125, -.125]
            matrix[:, 0, 0, 1] = .25
        if name == 'near':
            bounds[..., 2] = -.625
            bounds[..., 5] = 1.25
    if name == 'tail':
        bounds[..., 3] *= (1 + env[:, None] / 190)
        visible[:, 0, 2] = env % 3 == 0
        ids = ids[None, :] - np.array([0, 0, 0, 0, 1]) * env[:, None]
    if name in ('threshold', 'scaled'):
        bounds[:, 0, 3] = (env + 35) / 256
    if name == 'scaled':
        matrix *= np.exp2(env % 8 - 4)[:, None, None, None]
    if name == 'single':
        limits = []
        bounds[:] = 0
    if name == 'hidden':
        visible[:] = False
        bounds[:] = np.nan
    return lod.Frame(bounds, visible, ids, matrix, cameras, [256, 128], limits, .25)


def frames(name):
    first = scene(name)
    if name == 'hidden':
        yield scene('reorder')
    if name == 'roundtrip':
        for width in (135, 90, 74, 122, 126, 22, 47, 54, 29, 151):
            matrix = first.world_to_clip.copy()
            matrix[..., 0, 0] = width / 110
            yield first._replace(world_to_clip=matrix)
        return
    yield first
    if name in ('replace', 'reset', 'zoom', 'reorder', 'resize', 'tail', 'hidden'):
        second = scene('reorder' if name == 'hidden' else name)
        second.world_to_clip[..., 0, 0] *= .8125
        if name == 'replace':
            second.camera_id[:, 1] += 1
        if name == 'reset':
            second = second._replace(reset=np.arange(7) % 2 == 0)
        if name == 'zoom':
            second = second._replace(thresholds=[117, 37], hysteresis=.125, resolution=[288, 144])
        if name in ('reorder', 'resize'):
            order = [4, 0, 3, 1, 2] if name == 'reorder' else [3, 1, 4]
            second = second._replace(world_aabb=second.world_aabb[:, order], visible=second.visible[..., order],
                                     instance_id=second.instance_id[order])
            second.instance_id[-1] = 100000003
        yield second


def check(actual, expected, frame):
    assert actual.pixel_size.dtype == np.float32
    pixels = expected.pixel_size.astype(float)
    ratio = abs(actual.pixel_size - pixels) / (LIMIT * (abs(pixels) + 1))
    close = np.zeros(pixels.shape, bool)
    scales = (1.,) if frame.previous is None else (1., 1 - frame.hysteresis, 1 + frame.hysteresis)
    for threshold in frame.thresholds:
        for scale in scales:
            close |= abs(pixels - threshold * scale) < LIMIT * (threshold * scale + 1)
    signs = np.array(list(product((-1, 1), repeat=3)), np.float32)
    bounds = frame.world_aabb[:, None, :, None]
    corners = bounds[..., :3] + bounds[..., 3:] * signs
    matrix = frame.world_to_clip[:, :, None]
    coords = corners @ matrix[..., :3].swapaxes(-1, -2) + matrix[..., None, :, 3]
    near = (abs(coords[..., 2] + coords[..., 3]) < LIMIT).any(axis=-1) & frame.visible
    assert (close | near).sum() <= .01 * close.size
    assert np.all(ratio <= 1)
    for name in actual._fields[1:-1]:
        assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for name in actual.history._fields:
        assert_array_equal(getattr(actual.history, name), getattr(expected.history, name), strict=True, err_msg=name)


def exercise(name, execute):
    previous = expected_previous = None
    for frame in frames(name):
        inputs = frame._replace(previous=previous)
        expected = reference(*frame._replace(previous=expected_previous))
        actual = execute(inputs)
        check(actual, expected, inputs)
        previous, expected_previous = actual.history, expected.history


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_simulator(name):
    from neuron_sim.render.export.render_instance_lod import kernel as lod
    from tests.support import kernel_contract_checks as _testing

    def execute(frame):
        with _testing.simulator_only():
            return lod.render_instance_lod(*frame)

    exercise(name, execute)


@pytest.mark.simulator
def test_dispatch():
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    frame = scene('tail')
    with _testing.simulator_only():
        actual = launcher.run_segment(model, frame, 'render_instance_lod', device='sim')
    info = launcher.last_run()
    assert info['executed'] == 'simulator' and len(info['steps']) == 2
    check(actual, reference(*frame), frame)


@pytest.mark.simulator
@pytest.mark.parametrize('error', ['duplicate', 'projection', 'thresholds'])
def test_invalid(error):
    from neuron_sim.render.export.render_instance_lod import kernel as lod

    frame = scene('ortho')
    if error == 'duplicate':
        frame.instance_id[1] = frame.instance_id[0]
    elif error == 'projection':
        frame.world_aabb[..., 2] = -4
    else:
        frame = frame._replace(thresholds=[20, 70])
    with pytest.raises(ValueError, match=error):
        lod.render_instance_lod(*frame)


@pytest.mark.simulator
def test_corruption(monkeypatch):
    from neuron_sim.render.export.render_instance_lod import kernel as lod

    original = lod.emit

    def wrong(cx, boundaries):
        outputs = original(cx, boundaries)
        cx.issue('offset', outputs[4], outputs[4], 1.)
        return outputs

    monkeypatch.setattr(lod, 'emit', wrong)
    with pytest.raises(AssertionError, match='source'):
        exercise('ortho', lambda frame: lod.render_instance_lod(*frame))


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiled(name, compiler, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_instance_lod import kernel as lod

    def launch(leaf, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size and compiler.instruction_counts(folder)
        report = resources(folder)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < report['instructions']['DMA'] <= leaf.instructions['DMA']
        return outputs

    exercise(name, lambda frame: lod.run(frame, launch))
