"""Ordered render probes; the case runner reads public planes, replay also checks pass captures."""

from functools import partial
from typing import NamedTuple

import mujoco
import numpy as np

from tests.support.cases.render_composite_reference import reference, scene


OUTPUTS = ('raster_geomid', 'raster_depth', 'raster_normal', 'raster_rgb')
FIELDS = OUTPUTS + ('position', 'valid', 'uv', 'sampled', 'texture', 'visibility',
                    'ray_geomid', 'direct', 'ambient')


class Frame(NamedTuple):
    name: str
    source: mujoco.MjModel
    qpos: np.ndarray


def schedule(seed=0):
    """Drive the receiver, blocker, point lamp and camera mount through qpos only."""
    rng = np.random.default_rng(seed)
    yaw = rng.permutation([-.12, 0., .17])
    intensity = rng.uniform(.35, .55)
    for name, blocker, lamp, camera, texture, swap, dim in (
        ('clear', 4., 0., 0., 0, False, False),
        ('enter', .09, 0., 0., 0, False, False),
        ('camera', .09, 0., -.68, 0, False, False),
        ('point', .09, 1.73, -.68, 0, False, False),
        ('sun', .09, 1.73, -.68, 0, False, True),
        ('texture', .09, 1.73, -.68, 1, False, True),
        ('material', .09, 1.73, -.68, 1, True, True),
        ('exit', 4., 1.73, -.68, 1, True, True),
        ('combined', .83, 1.41, .59, 0, False, False),
    ):
        source = scene(texture)
        if swap:
            source.geom_matid[:] = source.geom_matid[::-1].copy()
            source.mat_texid[:] = source.mat_texid[::-1].copy()
        if dim:
            source.light_diffuse[0] *= intensity
        joints = np.broadcast_to([0., blocker, lamp, camera], (len(yaw), source.nq)).astype(np.float32)
        joints[:, 0] = yaw
        yield Frame(name, source, joints)


def replay(frames):
    """Snapshot all reference planes in time order, with environment and camera axes intact."""
    return [reference(frame.source, frame.qpos) for frame in frames]


def check_sequence(expected, measured):
    """Check complete float32 captures, including exact miss and no-response values."""
    maximum = 0.
    for tick, (target, capture) in enumerate(zip(expected, measured, strict=True)):
        assert set(capture) == set(FIELDS), (tick, set(capture) ^ set(FIELDS))
        near = target['near']
        assert 100 * near.sum() <= near.size, tick
        alternate = near & (capture['raster_geomid'] != target['raster_geomid'])
        for name in FIELDS:
            actual, want = capture[name], target[name]
            label = f'frame {tick}: {name}'
            assert actual.shape == want.shape, label
            if want.dtype.kind != 'f':
                discrete = want.copy()
                discrete[alternate] = target['open_' + name][alternate]
                np.testing.assert_array_equal(actual, discrete, strict=True, err_msg=label)
                continue
            assert actual.dtype == np.float32 and np.isfinite(actual).all(), label
            fixed = ~target['valid'] if name in ('position', 'raster_depth') else want == 0
            stable = ~near
            exact = fixed[stable]
            got, goal = actual[stable], want[stable]
            np.testing.assert_array_equal(got[exact], goal[exact], err_msg=label)
            ratio = np.max(abs(got - goal) / ((1 + abs(goal)) * 16 * np.finfo(np.float32).eps))
            assert ratio <= 1, (label, ratio)
            maximum = max(maximum, float(ratio))
    assert expected, 'empty sequence'
    return maximum


def _public_reference(source, inputs):
    image = reference(source, inputs['qpos'])
    planes = {name: image[name].astype(np.int32 if name == 'raster_geomid' else np.float32)
              for name in OUTPUTS}
    rules = {name: dict(kind='exact' if name == 'raster_geomid' else 'float') for name in OUTPUTS}
    return planes, rules


def cases(capability, seed):
    for frame in schedule(seed):
        yield dict(capability=capability, name=frame.name, source=frame.source, nenv=len(frame.qpos),
                   inputs=dict(qpos=frame.qpos), outputs=OUTPUTS, reference=partial(_public_reference, frame.source),
                   segments=('camlight', 'raster', 'render_shadow_step', 'render_texture_step', 'render_light_step'),
                   models=dict(camlight='humanoid', raster='humanoid'))
