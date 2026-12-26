"""Independent pinhole samples of named sites on visible marker faces."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.support import fixtures as testing


@dataclass(frozen=True)
class Frame:
    xy: np.ndarray
    geomid: np.ndarray
    depth: np.ndarray
    poses: dict[str, np.ndarray]


def reference(model, sources, names):
    """Use C site positions, then trace the actual pixel centers, not the sites."""
    shape = (len(sources), model.ncam, len(names))
    xy = np.empty((*shape, 2))
    geomid = np.empty(shape, np.int32)
    depth = np.empty(shape)
    for env, source in enumerate(sources):
        for cam in range(model.ncam):
            width, height = model.cam_resolution[cam]
            focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
            eye = source.cam_xpos[cam]
            right, up, back = source.cam_xmat[cam].reshape(3, 3).T
            for slot, name in enumerate(names):
                delta = source.site(name).xpos - eye
                axial = -delta @ back
                assert axial > 0
                pixel = xy[env, cam, slot]
                pixel[:] = (width / 2 + focal * (delta @ right) / axial,
                            height / 2 - focal * (delta @ up) / axial)
                assert np.all((pixel >= 0) & (pixel < (width, height)))
                col, row = np.floor(pixel) + .5
                ray = (col - width / 2) / focal * right + (height / 2 - row) / focal * up - back
                hit = geomid[env, cam, slot:slot + 1]
                depth[env, cam, slot] = mujoco.mj_ray(model, source, eye, ray, None, True, -1, hit)
                assert hit[0] == model.geom(name).id and depth[env, cam, slot] > 0
    poses = {field: np.stack([getattr(source, field) for source in sources])
             for field in ('xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')}
    return Frame(xy, geomid, depth, poses)


def project(model, pose, names, local):
    """Project external geom-local probes in receiver order, independently of raster setup."""
    ids = [pose.geom_names.index(name) for name in names]
    world = pose.geom_xpos[:, ids] + np.einsum('enij,nj->eni', pose.geom_xmat[:, ids], local)
    view = (world[:, None] - pose.cam_xpos[:, :, None]) @ pose.cam_xmat
    assert np.all(view[..., 2] < 0)
    size = model.cam_resolution.astype(world.dtype)
    focal = size[:, 1] / (2 * np.tan(np.deg2rad(model.cam_fovy.astype(world.dtype)) / 2))
    scale = np.stack((focal, -focal), axis=-1)
    return size[:, None] / 2 + view[..., :2] / -view[..., 2:] * scale[:, None]


def check_frame(model, pose, image, names, local, expected):
    dtype = pose.xpos.dtype
    assert pose.geom_names == tuple(model.geom(index).name for index in range(model.ngeom))
    assert pose.cam_names == tuple(model.camera(index).name for index in range(model.ncam))
    xy = project(model, pose, names, local)
    assert xy.dtype == dtype and xy.shape == expected.xy.shape
    ratio = np.abs(xy - expected.xy) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected.xy)))
    assert ratio.max() <= 1, f'projection: {ratio.max()}'
    np.testing.assert_array_equal(np.floor(xy), np.floor(expected.xy))
    for segment, fields in [('kinematics', ('xpos', 'xmat', 'geom_xpos', 'geom_xmat')),
                            ('camlight', ('cam_xpos', 'cam_xmat'))]:
        actual = {field: getattr(pose, field) for field in fields}
        wanted = {field: expected.poses[field].reshape(actual[field].shape) for field in fields}
        testing.assert_fields(actual, wanted, segment, dtype=dtype)
    col, row = np.moveaxis(np.floor(expected.xy).astype(int), -1, 0)
    env, cam = np.ogrid[:len(row), :model.ncam]
    index = (env[..., None], cam[..., None], row, col)
    testing.assert_fields({'raster_geomid': image.raster_geomid[index], 'raster_depth': image.raster_depth[index]},
                          {'raster_geomid': expected.geomid, 'raster_depth': expected.depth}, 'raster', dtype=dtype)
    return ratio.max()
