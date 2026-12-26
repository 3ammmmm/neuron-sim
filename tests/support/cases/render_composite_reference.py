"""C poses and analytic box intersections for a two-light linear RGB sequence."""

import mujoco
import numpy as np


def scene(texture=0):
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <texture name="grid" type="2d" builtin="flat" width="4" height="3"/>
      <material name="paint" texture="grid" rgba=".61 .37 .82 1" specular=".32" shininess=".0625"/>
      <material name="plain" rgba=".29 .73 .46 1" specular=".18" shininess=".03125"/>
    </asset><worldbody>
      <camera pos=".17 -.11 2.25" resolution="13 9" fovy="90"/>
      <light type="directional" dir="-.8 .19 -1" diffuse=".83 .24 .17" specular=".36 .21 .14"
             ambient=".08 .05 .03" castshadow="true"/>
      <body pos="0 0 -.06"><joint axis="0 0 1"/>
        <geom type="box" size="2.37 1.64 .06" material="paint"/></body>
      <body pos="-.43 .16 .71"><joint type="slide" axis="1 0 0"/>
        <geom type="box" size=".34 .29 .17" material="plain"/></body>
      <body pos="-1.42 -.53 1.96"><joint type="slide" axis="1 0 0"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
        <light type="point" pos="0 0 0" diffuse=".18 .52 .91" specular=".12 .31 .48"
               ambient=".02 .04 .09" attenuation=".8 .12 .04" castshadow="true"/></body>
      <body pos="-.13 .27 1.81"><joint type="slide" axis="0 1 0"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
        <camera xyaxes="0 1 0 -1 0 0" resolution="13 9" fovy="82"/></body>
    </worldbody></mujoco>''')
    row, col = np.indices((3, 4))
    grid = np.stack((21 + 57 * col, 213 - 74 * row, 32 + 19 * col + 43 * row), axis=-1)
    source.tex_data[:] = (grid if not texture else 255 - grid[::-1]).ravel()
    return source


def trajectory():
    """Yield texture variant and (receiver yaw, blocker, lamp, camera) joint rows."""
    phase = np.arange(7)[:, None] * .23
    for step in range(8):
        yield step % 2, (.23, .56, .91, .43) * np.sin(phase + step * .61 + np.arange(4))


def _box(origin, direction, center, rotation, size):
    local = (origin - center) @ rotation
    slope = direction @ rotation
    parallel = slope == 0
    safe = np.where(parallel, 1, slope)
    first = (-size - local) / safe
    last = (size - local) / safe
    lower = np.where(parallel, -np.inf, np.minimum(first, last))
    upper = np.where(parallel, np.inf, np.maximum(first, last))
    enter, leave = lower.max(axis=-1), upper.min(axis=-1)
    outside = (parallel & (abs(local) > size)).any(axis=-1)
    hit = ~outside & (enter > 0) & (enter <= leave)
    axis = lower.argmax(axis=-1)
    normal = (-np.sign(slope) * np.eye(3)[axis]) @ rotation.T
    bound = 16 * np.finfo(np.float32).eps
    near = ~outside & (abs(enter - leave) < bound * (1 + abs(leave)))
    near |= hit & (enter - np.sort(lower, axis=-1)[..., 1] < bound * (1 + abs(enter)))
    parallel_edge = (parallel & (abs(abs(local) - size) < bound * (1 + size))).any(axis=-1)
    near |= parallel_edge & (enter > 0) & (enter <= leave)
    return np.where(hit, enter, np.inf), normal, near


def _sample(source, uv):
    height, width = int(source.tex_height[0]), int(source.tex_width[0])
    grid = source.tex_data.reshape(height, width, 3).astype(float) / 255
    xy = uv * (width, height) - .5
    start = np.floor(xy).astype(int)
    color = np.zeros((*uv.shape[:-1], 3))
    for offset in ((0, 0), (1, 0), (0, 1), (1, 1)):
        tap = start + offset
        weight = (1 - abs(xy - tap)).prod(axis=-1)
        col, row = np.moveaxis(np.clip(tap, 0, (width - 1, height - 1)), -1, 0)
        color += weight[..., None] * grid[row, col]
    return color


def _camera(source, state, camera, open_edges=False):
    width, height = source.cam_resolution[camera]
    row, col = np.indices((height, width))
    focal = height / (2 * np.tan(np.radians(source.cam_fovy[camera]) / 2))
    local = np.stack((col + .5 - width / 2, height / 2 - row - .5, np.full(row.shape, -focal)), axis=-1)
    rays = local @ state.cam_xmat[camera].reshape(3, 3).T / focal
    eye = state.cam_xpos[camera]
    boxes = list(zip(state.geom_xpos, state.geom_xmat.reshape(-1, 3, 3), source.geom_size, strict=True))
    depths, normals, edges = zip(*(_box(eye, rays, *box) for box in boxes), strict=True)
    if open_edges:
        depths = np.where(edges, np.inf, depths)
    depth = np.minimum(*depths)
    valid = np.isfinite(depth)
    owner = np.where(valid, np.argmin(depths, axis=0), -1).astype(np.int32)
    normal = np.where(valid[..., None], np.stack(normals)[owner, row, col], 0)
    depth = np.where(valid, depth, -1)
    position = np.where(valid[..., None], eye + rays * depth[..., None], 0)
    sampled = owner == 0
    center, rotation, size = boxes[0]
    coords = (position - center) @ rotation[:, :2]
    uv = np.where(sampled[..., None], .5 + coords * (.5, -.5) / size[:2], 0)
    texture = np.where(sampled[..., None], _sample(source, uv), 0)
    matid = source.geom_matid[owner]
    albedo = source.mat_rgba[matid, :3].astype(float) * np.where(sampled[..., None], texture, 1)
    ambient = np.where(valid[..., None], albedo * source.light_ambient.astype(float).sum(axis=0), 0)
    view = -rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    near = np.logical_or.reduce(edges)
    visibility, direct, blockers = [], [], []
    for light in range(source.nlight):
        if source.light_type[light] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
            toward = np.broadcast_to(-state.light_xdir[light], rays.shape)
            limit, attenuation = np.inf, 1.
        else:
            delta = state.light_xpos[light] - position
            limit = np.linalg.norm(delta, axis=-1)
            toward = delta / limit[..., None]
            constant, linear, square = source.light_attenuation[light].astype(float)
            attenuation = (constant + linear * limit + square * limit**2)[..., None]
        blocker = np.full(row.shape, -1, np.int32)
        for index, box in enumerate(boxes):
            distance, _, edge = _box(position, toward, *box)
            other = valid & (owner != index)
            near |= other & edge
            blocker[other & (distance < limit)] = index
        visible = valid & (blocker < 0)
        cosine = (normal * toward).sum(axis=-1)
        half = view + toward
        shine = np.maximum(0, (normal * half).sum(axis=-1) / np.linalg.norm(half, axis=-1))
        highlight = source.mat_specular[matid] * shine ** (128 * source.mat_shininess[matid])
        diffuse = cosine[..., None] * source.light_diffuse[light] * albedo
        specular = highlight[..., None] * source.light_specular[light]
        direct.append(np.where((visible & (cosine > 0))[..., None], (diffuse + specular) / attenuation, 0))
        visibility.append(visible)
        blockers.append(blocker)
    image = dict(raster_geomid=owner, raster_depth=depth, raster_normal=normal, position=position, valid=valid,
                 uv=uv, sampled=sampled, texture=texture, visibility=np.stack(visibility, axis=-1),
                 ray_geomid=np.stack(blockers, axis=-1), direct=np.stack(direct, axis=-2), ambient=ambient,
                 raster_rgb=ambient + sum(direct), near=near)
    if not open_edges:
        alternate = _camera(source, state, camera, True) if near.any() else image
        for key in ('raster_geomid', 'valid', 'sampled', 'visibility', 'ray_geomid'):
            image['open_' + key] = alternate[key]
    return image


def reference(source, qpos):
    """Return complete (environment, camera, row, column, ...) images for this scene."""
    state = mujoco.MjData(source)
    frames = []
    for joints in qpos:
        state.qpos[:] = joints
        mujoco.mj_forward(source, state)
        frames.append([_camera(source, state, camera) for camera in range(source.ncam)])
    return {key: np.array([[image[key] for image in batch] for batch in frames]) for key in frames[0][0]}
