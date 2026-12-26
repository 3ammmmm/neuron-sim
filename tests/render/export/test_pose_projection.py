"""Cross-check external poses, internal triangle slots and the pixels they actually win."""

import subprocess
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.export.render_pose_export.static import initial_state, make_exchange
from neuron_sim.render.export.render_pose_export import reference as publication
from tests.support.cases.pose_projection import project, transforms, triangle_coefficients
from tests.render.core.test_raster_setup import execute as compile_batch

EPS = 16 * np.finfo(np.float32).eps
PANELS = (
    '<geom name="red" pos="-1.55 .09 .13" euler="6 -9 7" size="1.17 1.21 .1" rgba=".9 .2 .3 1"/>',
    '<geom name="blue" pos="1.52 -.12 -.11" euler="-7 11 -5" size="1.12 1.18 .1" rgba=".1 .4 .8 1"/>',
)
CAMERAS = (
    '<camera name="wide" pos=".13 -.12 .05" euler="1 -2 3" resolution="16 8" fovy="51"/>',
    '<camera name="narrow" pos="-.14 .09 -.08" euler="-2 1 -4" resolution="16 8" fovy="44"/>',
)
KEYS = (('cam', 1), ('body', 1), ('geom', 0), ('body', 2), ('geom', 1), ('cam', 0))


def close(label, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    ratio = abs(actual.astype(float) - expected) / (EPS * (1 + abs(expected)))
    assert ratio.max() <= 1, (label, ratio.max())
    return ratio.max()


def compiled(kernel, reads, batch, folder):
    from nki import _config

    with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
        first = compile_batch(kernel, batch, True, folder)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=['original', 'reordered'])
def scene(request, level, tmp_path_factory):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.render.export.render_pose_export import kernel as render_pose_export
    from tests.support.kernel_contract_checks import simulator_only

    order = 1 if request.param == 'original' else -1
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom type="plane"/></default><worldbody>
      <body name="carrier" mocap="true">{''.join(PANELS[::order])}</body>
      <body name="rig" mocap="true">{''.join(CAMERAS[::order])}</body>
    </worldbody></mujoco>''')
    model = loader.put_model(source).cast(np.float32)
    keys = KEYS[::order]
    exporter = render_pose_export.build(model, keys=keys)
    front = _raster_setup.build(model)
    renderer = raster.build(model)

    def launcher(kernel, reads):
        assert 0 < kernel.sbuf_peak <= 212984
        replay = None

        def launch(*batch):
            nonlocal replay
            if level == 'nki':
                with simulator_only():
                    return kernel.simulate_batch(*batch)
            if replay is None:
                first, replay = compiled(kernel, reads, batch, tmp_path_factory.mktemp(kernel.segment))
                return first
            return replay(*batch)

        return launch

    publish = launcher(exporter, exporter.reads)
    setup = launcher(front, (*front.reads, 'coordinates'))
    draw = launcher(renderer, ('positions', 'rotations', 'eye', 'camera', 'coordinates', 'pixel', 'xy',
                               'ones', 'light', 'flags', 'overflow_count'))

    def execute(data, state, tick):
        if state is None:
            state = initial_state(model, data, keys)
        tags = np.arange(data.nenv, dtype=np.int64) * 4 + tick
        exchange = make_exchange(model, data, state, tags, state.generation)
        pose = exporter.run(exchange, publish)
        target = publication.run(model, exchange)
        assert pose.updated.all() and tuple((obj.kind, obj.model_id) for obj in pose.objects) == keys
        np.testing.assert_array_equal(pose.frame, tags)
        for name in exporter.writes:
            np.testing.assert_array_equal(getattr(pose, name), getattr(target, name), strict=True, err_msg=name)
        batches = [setup(*batch) for batch in front.batches(data)]
        shape = data.nenv, model.ncam
        buckets = tuple(np.concatenate(parts)[:data.nenv * model.ncam].reshape(*shape, *parts[0].shape[3:])
                        for parts in zip(*batches, strict=True))
        image = renderer.render(data, draw)
        np.testing.assert_array_equal(image.flags, data.flags)
        np.testing.assert_array_equal(image.overflow_count, data.overflow_count)
        return pose, buckets, image

    return source, model, execute


def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def inputs(source, count, motion, tick):
    rows = []
    for lane in range(count):
        row = mujoco.MjData(source)
        row.time = tick / 8 + lane / 4096
        row.mocap_pos[:] = [[lane / 16384, .04, 0], [.02, -.03, 4.4]]
        row.mocap_quat[:] = [[1, .035, -.042, .047], [1, -.017, .012, -.026]]
        if tick:
            if motion in ('turn', 'joint'):
                row.mocap_quat[0] = [1, -.071, .063, -.118]
            if motion in ('camera', 'joint'):
                row.mocap_quat[1] = [1, .028, -.036, .052]
                row.mocap_pos[1] += [.32, -.24, .08]
            if motion == 'shift':
                row.mocap_pos[0] += [.41, .22, -.17]
            if motion == 'common':
                turn = np.array([.5, .5, -.5, .5])
                row.mocap_pos[:] = row.mocap_pos @ rotation(turn).T + [.5, -.25, .75]
                for quat in row.mocap_quat:
                    mujoco.mju_mulQuat(quat, turn, quat.copy())
        row.mocap_quat[:] /= np.linalg.norm(row.mocap_quat, axis=1, keepdims=True)
        mujoco.mj_fwdPosition(source, row)
        rows.append(row)
    return rows


def check_mounts(source, pose, rows):
    errors = []
    for obj in pose.objects:
        accessor = source.camera if obj.kind == 'cam' else getattr(source, obj.kind)
        owner = obj.model_id if obj.kind == 'body' else getattr(source, obj.kind + '_bodyid')[obj.model_id]
        assert obj.name == accessor(obj.model_id).name and obj.body_id == owner and obj.visible
    for kind, count in [('body', source.nbody), ('geom', source.ngeom), ('cam', source.ncam)]:
        ids = list(range(int(kind == 'body'), count))
        pos, mat = transforms(pose, kind, ids)
        prefix = '' if kind == 'body' else kind + '_'
        for suffix, actual in [('xpos', pos), ('xmat', mat)]:
            expected = np.stack([getattr(row, prefix + suffix)[ids] for row in rows]).reshape(actual.shape)
            errors.append(close(kind + suffix, actual, expected))
        if kind != 'body':
            owners = getattr(source, kind + '_bodyid')
            origin, basis = transforms(pose, 'body', owners)
            offset = getattr(source, kind + '_pos')
            local = np.stack([rotation(quat) for quat in getattr(source, kind + '_quat')])
            errors.append(close('mount offset', pos, origin + np.einsum('egij,gj->egi', basis, offset)))
            errors.append(close('mount rotation', mat, basis @ local))
    return max(errors)


def check_slots(source, buckets, camera, ids):
    slots, coefficients, overflow, lengths = buckets
    assert not overflow.any() and np.all(lengths == 4) and np.all(slots[..., 4:] == -1)
    live = slots[..., :4]
    np.testing.assert_array_equal(np.sort(live), np.broadcast_to(np.arange(4), live.shape))
    expected = np.stack([triangle_coefficients(camera[:, cam, :, :4], source.cam_resolution[cam],
                                               source.cam_fovy[cam]) for cam in range(source.ncam)], axis=1)
    expected = expected[:, :, np.argsort(ids)].reshape(*live.shape, 4, 3)
    ordered = np.take_along_axis(expected, live[..., None, None], axis=2)
    return close('tile coefficients', coefficients[..., :4, :].reshape(ordered.shape), ordered)


def check_pixels(source, rows, image, xy, ids):
    errors = []
    margin = np.inf
    for env, row in enumerate(rows):
        for cam in range(source.ncam):
            width, height = source.cam_resolution[cam]
            focal = height / (2 * np.tan(np.deg2rad(source.cam_fovy[cam]) / 2))
            view = row.cam_xmat[cam].reshape(3, 3)
            eye = row.cam_xpos[cam]
            for geom, point in zip(ids, xy[env, cam], strict=True):
                col, line = np.floor(point).astype(int)
                assert 0 <= col < width and 0 <= line < height
                ray = view @ [(col + .5 - width / 2) / focal, (height / 2 - line - .5) / focal, -1]
                axes = row.geom_xmat[geom].reshape(3, 3)
                normal = axes[:, 2]
                delta = row.geom_xpos[geom] - eye
                depth = (delta @ normal) / (ray @ normal)
                unit = (depth * ray - delta) @ axes[:, :2] / source.geom_size[geom, :2]
                margin = min(margin, 1 - abs(unit).max(), abs(unit[0] - unit[1]))
                index = env, cam, line, col
                assert image.raster_geomid[index] == geom and depth > 0
                shade = .3 + .7 * max(0, normal @ view[:, 2])
                errors.extend([close('depth', image.raster_depth[index], depth),
                               close('normal', image.raster_normal[index], normal),
                               close('rgb', image.raster_rgb[index], shade * source.geom_rgba[geom, :3])])
    assert margin > .05, margin
    return max(errors)


@pytest.mark.parametrize('motion,count', [('turn', 7), ('camera', 1), ('joint', 7), ('shift', 7), ('common', 7),
                                          ('joint', 129)])
def test_projection(scene, motion, count):
    source, model, execute = scene
    ids = [source.geom(name).id for name in ('red', 'blue')]
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    points = corners * source.geom_size[ids, None]
    local = np.concatenate((points, [[[.39, -.37, 0]], [[-.42, .36, 0]]]), axis=1)
    previous = before = None
    for tick in range(2):
        rows = inputs(source, count, motion, tick)
        data = loader.put_data(source, rows, model, np.float32)
        pose, buckets, image = execute(data, previous, tick)
        actual = project(model, pose, ids, local.astype(np.float32))
        world = np.stack([[row.geom_xpos[geom] + probes @ row.geom_xmat[geom].reshape(3, 3).T
                           for geom, probes in zip(ids, local, strict=True)] for row in rows])
        camera = np.stack([[(points - eye) @ axes.reshape(3, 3)
                            for eye, axes in zip(row.cam_xpos, row.cam_xmat, strict=True)]
                           for points, row in zip(world, rows, strict=True)])
        focal = source.cam_resolution[:, 1] * .5 / np.tan(np.deg2rad(source.cam_fovy * .5))
        offset = camera[..., :2] * [-1, 1] * focal[:, None, None, None] / camera[..., 2:]
        xy = source.cam_resolution[:, None, None] / 2 + offset
        marker = xy[..., -1, :]
        distance = abs(marker - np.rint(marker))
        thresholds = distance <= EPS * (1 + abs(np.rint(marker)))
        assert not thresholds.any() and distance.min() > .001
        projected = actual.xy[..., -1, :]
        np.testing.assert_array_equal(np.floor(projected), np.floor(marker))
        check_mounts(source, pose, rows)
        close('world', actual.world, world)
        close('camera', actual.camera, camera)
        close('projection', actual.xy, xy)
        check_slots(source, buckets, camera, ids)
        check_pixels(source, rows, image, projected, ids)
        if previous is not None:
            if motion == 'common':
                close('relative projection', actual.xy, before.xy)
            else:
                assert np.all(np.linalg.norm(actual.xy[..., -1, :] - before.xy[..., -1, :], axis=-1) > .01)
            if motion == 'joint':
                check_faults(source, model, pose, previous, ids, local.astype(np.float32), xy)
        previous, before = pose, actual


def check_faults(source, model, pose, previous, ids, local, xy):
    for fault in ('order', 'identity', 'stale'):
        pos, mat = pose.render_xpos.copy(), pose.render_xmat.copy()
        for slot, obj in enumerate(pose.objects):
            if fault == 'order' and obj.kind == 'geom':
                _, body = transforms(pose, 'body', [obj.body_id])
                mat[:, slot] = rotation(source.geom_quat[obj.model_id]) @ body[:, 0]
            if fault == 'identity' and obj.kind == 'geom':
                other, axes = transforms(pose, 'geom', [1 - obj.model_id])
                pos[:, slot], mat[:, slot] = other[:, 0], axes[:, 0]
            if fault == 'stale' and obj.kind == 'cam':
                pos[:, slot], mat[:, slot] = previous.render_xpos[:, slot], previous.render_xmat[:, slot]
        broken = project(model, replace(pose, render_xpos=pos, render_xmat=mat), ids, local)
        with pytest.raises(AssertionError, match=fault):
            close(fault, broken.xy[..., -1, :], xy[..., -1, :])
