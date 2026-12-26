"""Finite point-light segments from named receiver sites to moving lights."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ShadowStep:
    frame: int
    light_id: np.ndarray
    site_id: np.ndarray
    owner: int
    light_xpos: np.ndarray
    pnt: np.ndarray
    geom_xpos: np.ndarray
    ray_geomid: np.ndarray
    alternate: np.ndarray

    @property
    def visible(self):
        return self.ray_geomid == -1

    @property
    def boundary(self):
        return self.alternate != self.ray_geomid


def shadow_scene(reverse=False):
    lights = ['<light name="left" type="point" pos="0 0 4"/>',
              '<light name="right" type="point" pos="2 0 4"/>']
    sites = [f'<site name="sample{index}" pos="0 {index / 16} 0" size=".01"/>' for index in range(-16, 17)]
    blockers = [
        '<body pos="-.75 0 2"><joint name="sweep" type="slide" axis="1 0 0"/>'
        '<geom name="crossing" type="sphere" size=".25"/></body>',
        '<body pos="0 0 3.78125"><joint name="rise" type="slide" axis="0 0 1"/>'
        '<geom name="rising" type="sphere" size=".25"/></body>',
    ]
    if reverse:
        lights.reverse()
        sites.reverse()
        blockers.reverse()
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep=".0625"><flag contact="disable"/></option>
      <worldbody><body><joint name="drift" type="slide" axis="0 1 0"/>
        <geom name="receiver" type="box" size="3 2 .125" pos="0 0 -.125"/>
        {''.join(lights + sites + blockers)}
      </body></worldbody></mujoco>''')


def shadow_trajectory(model, nenv):
    states = [mujoco.MjData(model) for _ in range(nenv)]
    for env, state in enumerate(states):
        state.joint('sweep').qpos[0] = env / 8
        state.joint('sweep').qvel[0] = 1
        state.joint('rise').qvel[0] = 2
        state.joint('drift').qvel[0] = (env + 1) / 8
    for frame in range(49):
        for state in states:
            if frame:
                mujoco.mj_step(model, state)
            mujoco.mj_forward(model, state)
        yield frame, states


def segment_labels(pnt, light, centers, radii, geom_ids, dtype):
    """External origins, distinct endpoints. Last axis before xyz indexes spheres."""
    delta = np.asarray(light, np.float64) - pnt
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    unit = delta / length
    offset = centers - pnt[..., None, :]
    along = np.sum(offset * unit[..., None, :], axis=-1)
    closest = np.clip(along, 0, length)
    residual = offset - closest[..., None] * unit[..., None, :]
    residual = np.where((along >= length)[..., None], centers - light[..., None, :], residual)
    separation = np.linalg.norm(residual, axis=-1)
    perpendicular = offset - along[..., None] * unit[..., None, :]
    half_chord = np.sqrt(np.maximum(0, radii**2 - np.sum(perpendicular**2, axis=-1)))
    entry = along - half_chord
    tangent = (separation == radii) & (along > 0) & (along < length)
    hit = (separation < radii) | tangent
    near = (dtype == np.float32) & (np.abs(separation - radii) < 16 * np.finfo(np.float32).eps * (radii + 1))
    assert np.all(near.sum(axis=-1) <= 1), 'ambiguous simultaneous boundaries'

    def nearest(mask):
        index = np.argmin(np.where(mask, entry, np.inf), axis=-1)
        return np.where(mask.any(axis=-1), geom_ids[index], -1)

    return nearest(hit), nearest(hit ^ near)


def shadow_reference(model, states, frame, dtype):
    lights = np.array([model.light(name).id for name in ('left', 'right')])
    sites = np.array([model.site(f'sample{index}').id for index in range(-16, 17)])
    blockers = np.array([model.geom(name).id for name in ('crossing', 'rising')])
    light_xpos = np.stack([state.light_xpos[lights] for state in states])
    pnt = np.stack([state.site_xpos[sites] for state in states])
    geom_xpos = np.stack([state.geom_xpos for state in states])
    labels, alternate = segment_labels(pnt[:, None], light_xpos[:, :, None], geom_xpos[:, None, None, blockers],
                                       model.geom_size[blockers, 0], blockers, dtype)
    return ShadowStep(frame, lights, sites, model.geom('receiver').id, light_xpos, pnt, geom_xpos, labels, alternate)


def check_shadow_step(reference, visible, ray_geomid):
    assert visible.shape == ray_geomid.shape == reference.visible.shape
    assert visible.dtype == np.bool_ and ray_geomid.dtype == np.int32
    legal = (ray_geomid == reference.ray_geomid) | (ray_geomid == reference.alternate)
    legal &= visible == (ray_geomid == -1)
    if not legal.all():
        env, light, site = np.argwhere(~legal)[0]
        raise AssertionError(f'frame={reference.frame} env={env} light={reference.light_id[light]} '
                             f'site={reference.site_id[site]} blocker={ray_geomid[env, light, site]} '
                             f'visible={visible[env, light, site]} expected={reference.ray_geomid[env, light, site]} '
                             f'or {reference.alternate[env, light, site]}')


def check_shadow_boundaries(steps):
    count = sum(np.count_nonzero(step.boundary) for step in steps)
    total = sum(step.visible.size for step in steps)
    assert total and 100 * count <= total, 'boundary fraction exceeds 1%'
    return count
