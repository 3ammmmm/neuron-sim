"""Moving probes and occluder: C sensors, independent slabs and pixel-centre C rays."""

import mujoco as mj
import numpy as np

from neuron_sim.sensors.core.range_scan import host as range_scan
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.render.core.raster import static as raster

XML = '''<mujoco><option timestep=".25" gravity="0 0 0"><flag contact="disable"/></option>
<worldbody><geom type="box" pos="0 0 -.125" size="1.625 1.125 .125"/>
<body pos="0 0 3"><joint type="slide" axis="0 0 1"/><joint axis="0 1 0"/>
<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
<site name="probe"/><site name="down" quat="0 1 0 0"/>
<camera resolution="5 3" fovy="60"/></body>
<body pos="0 0 1.5"><joint type="slide" axis="1 0 0"/>
<geom type="box" size=".4375 .5 .25" mass="1"/></body></worldbody>
<sensor><rangefinder site="down"/><rangefinder site="down" cutoff="2"/>
<rangefinder site="probe" cutoff=".25"/></sensor></mujoco>'''
GRID = ((-1., 0., .75, 2.), (0., .625))
LIDAR = ((0., np.pi / 2, np.pi, -np.pi / 2), (-1.3, -.9, .25))
LIMITS = dict(minimum=1.5, maximum=3.)
SOURCES = {'mj_sensorPos': ('sensordata',), 'box_slabs': ('height_scan_dist', 'height_scan_geomid',
                                                       'lidar_dist', 'lidar_geomid'),
           'pixel_mj_ray': ('raster_depth', 'raster_geomid'), 'mj_step': ('qpos', 'qvel', 'time')}


def slabs(model, state, point, direction):
    delta = state.geom_xpos - point
    parallel = direction == 0
    reciprocal = 1 / np.where(parallel, 1., direction)
    first = (delta - model.geom_size) * reciprocal
    last = (delta + model.geom_size) * reciprocal
    near = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1)
    far = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1)
    outside = (parallel & (abs(delta) > model.geom_size)).any(axis=1)
    roots = np.where(outside | (near > far) | (far < 0), np.inf, np.where(near >= 0, near, far))
    if not np.isfinite(roots).any():
        return -1., {-1}
    return roots.min(), set(np.flatnonzero(roots == roots.min()))


def beams(model, state, name, dtype):
    columns, rows = GRID if name == 'height_scan' else LIDAR
    distances = np.empty((len(rows), len(columns)), dtype)
    ids = np.empty(distances.shape, np.int32)
    rotation = state.site_xmat[0].reshape(3, 3)
    for row, pitch in enumerate(rows):
        for column, yaw in enumerate(columns):
            if name == 'height_scan':
                offset, vector = (yaw, pitch, 0.), (0., 0., -1.)
            else:
                offset = (0., 0., 0.)
                vector = (np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch))
            point = (state.site_xpos[0] + rotation @ offset).astype(dtype).astype(float)
            direction = (rotation @ np.asarray(vector, dtype)).astype(dtype).astype(float)
            travel, legal = slabs(model, state, point, direction)
            hit = np.empty(1, np.int32)
            value = mj.mj_ray(model, state, point, direction, None, 1, model.site_bodyid[0], hit)
            assert hit.item() in legal and abs(travel - value) <= 1e-9 * (1 + abs(value))
            ids[row, column] = hit.item()
            distances[row, column] = -1 if value < 0 else np.clip(travel, LIMITS['minimum'], LIMITS['maximum'])
    return distances, ids


def pixels(model, state, dtype):
    width, height = model.cam_resolution[0]
    depth = np.full((1, height, width), -1., dtype)
    ids = np.full(depth.shape, -1, np.int32)
    scale = 2 * np.tan(np.deg2rad(model.cam_fovy[0]) / 2) / height
    for row, column in np.ndindex(height, width):
        local = np.array([(column + .5 - width / 2)*scale, (height / 2 - row - .5)*scale, -1.])
        local /= np.linalg.norm(local)
        direction = (state.cam_xmat[0].reshape(3, 3) @ local).astype(dtype).astype(float)
        hit = ids[0, row, column:column+1]
        travel = mj.mj_ray(model, state, state.cam_xpos[0], direction, None, 1, -1, hit)
        if hit.item() >= 0:
            depth[0, row, column] = -local[2] * travel
    return depth, ids


def reference(entry):
    dtype = entry['qpos'].dtype
    model = mj.MjModel.from_xml_string(XML)
    samples = []
    for env, position in enumerate(entry['qpos']):
        state = mj.MjData(model)
        state.qpos[:] = position
        state.qvel[:] = entry['qvel'][env]
        state.time = entry['time'][env]
        mj.mj_step(model, state)
        for name in ('geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat', 'cam_xpos', 'cam_xmat'):
            pose = getattr(state, name)
            pose[:] = pose.astype(dtype)
        mj.mj_sensorPos(model, state)
        sample = dict(qpos=state.qpos.astype(dtype), qvel=state.qvel.astype(dtype), time=dtype.type(state.time),
                      sensordata=state.sensordata.astype(dtype))
        for name in ('height_scan', 'lidar'):
            sample[name + '_dist'], sample[name + '_geomid'] = beams(model, state, name, dtype)
        sample['raster_depth'], sample['raster_geomid'] = pixels(model, state, dtype)
        samples.append(sample)
    expected = {name: np.stack([sample[name] for sample in samples]) for name in samples[0]}
    rules = {name: dict(kind='exact' if name.endswith('_geomid') else 'float') for name in expected}
    return expected, rules


def cases(capability, seed):
    if capability != 'range_scan':
        raise ValueError('expected range_scan')
    lane = np.random.default_rng(seed).permutation(7).astype(np.float32)
    position = np.column_stack((lane / 16, lane * 0, (lane - 3) / 4))
    velocity = np.full_like(position, [-.25, .375, 1.5])
    height, grid = range_scan.scan_extension('height_scan', range_scan.grid(0, *GRID, **LIMITS), len(lane))
    lidar, angles = range_scan.scan_extension('lidar', range_scan.angles(0, *LIDAR, **LIMITS), len(lane))
    camera = RenderChain((raster.BINDING,), outputs=('raster_depth', 'raster_geomid'))
    yield dict(name='moving_probes', capability=capability, source=XML, nenv=len(lane),
               extensions=(height, lidar, camera), initial=grid | angles,
               segments=['range_scan', 'height_scan', 'lidar', 'raster'], models={'raster': 'quadratic_frictionloss'},
               inputs=dict(qpos=position, qvel=velocity, time=np.zeros(len(lane), np.float32)), frames=({}, {}, {}),
               outputs=[name for fields in SOURCES.values() for name in fields], reference=reference)
