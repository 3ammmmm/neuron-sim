"""Frame inputs and checks for local render readbacks, independent of the runner."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.render.export import test_render_object_remap as remap

OBJECTS = ('floor', 'ruby', 'lime')
ORDERS = tuple(OBJECTS[index:] + OBJECTS[:index] for index in range(len(OBJECTS)))
STEPS = (('initial', 'ruby', 0), ('paint', 'iris', 0), ('enter', 'iris', -.35), ('exit', 'iris', 0))
IMAGES = ('raster_geomid', 'ray_geomid', 'visibility', 'valid', 'sampled', 'texture', 'direct', 'raster_rgb')
OUTPUTS = (*IMAGES, 'geom_xpos', 'geom_xmat', 'geom_matid', 'geom_texture')


@dataclass(frozen=True)
class IdentityFrame:
    name: str
    step: str
    order: tuple
    paint: str
    source: mujoco.MjModel
    inputs: dict

    @property
    def nenv(self):
        return len(self.inputs['qpos'])


def identity_cases(seed=0, nenv=7, dtype=np.float32):
    """Yield consecutive frames per permutation; the same environment rows recur in every order."""
    phase = np.random.default_rng(seed).permutation(nenv) * (.09 / nenv)
    for index, order in enumerate(ORDERS):
        reverse = index == 1
        for step, paint, shift in STEPS:
            source = remap._scene(order[::-1] if reverse else order, None, reverse, 17)
            source.geom_matid[source.geom('ruby').id] = source.material('m_' + paint).id
            qpos = np.zeros((nenv, source.nq), dtype=dtype)
            for name, sign in [('ruby', 1), ('lime', -1)]:
                qpos[:, source.joint(name).qposadr[0]] = sign * (phase + shift)
            yield IdentityFrame(f'identity-{index}-{step}', step, order, paint, source, dict(qpos=qpos))


def _view(case, state, camera):
    source = case.source
    view = remap._reference(source, state, source.camera(camera).id, OBJECTS)
    if case.paint != 'ruby':
        mask = view['owner'] == 'ruby'

        def albedo(name):
            return np.asarray(remap.PAINT[name][1]) * source.material('m_' + name).rgba[:3]

        scale = albedo(case.paint) / albedo('ruby')
        view['texture'][mask] = np.array(remap.PAINT[case.paint][1]) / 255
        for field in ('direct', 'raster_rgb'):
            view[field][mask] *= scale
    return view


def reference(case):
    """C transforms and analytic ray results, in stable object/camera/light order."""
    source = case.source
    state = mujoco.MjData(source)
    slots = [source.geom(name).id for name in OBJECTS]
    views, positions, rotations = [], [], []
    for row in case.inputs['qpos']:
        state.qpos[:] = row
        mujoco.mj_forward(source, state)
        positions.append(state.geom_xpos[slots])
        rotations.append(state.geom_xmat[slots].reshape(-1, 3, 3))
        views.append([_view(case, state, camera) for camera in remap.CAMERAS])
    fields = ('owner', 'blocker', 'near', *IMAGES[2:])
    target = {key: np.array([[view[key] for view in pair] for pair in views]) for key in fields}
    near = target.pop('near')
    assert near.sum() * 100 <= near.size
    target.update(geom_xpos=np.array(positions), geom_xmat=np.array(rotations))
    return target


def _canonical(case, result):
    source = case.source
    names = tuple(source.geom(index).name for index in range(source.ngeom))
    assert names == case.order
    paints = [case.paint if name == 'ruby' else name for name in names]
    materials = [source.material('m_' + name).id for name in paints]
    textures = [source.texture('t_' + name).id for name in paints]
    used = sorted(set(textures))
    for field, ids in [('geom_matid', materials), ('geom_texture', [used.index(tex) for tex in textures])]:
        np.testing.assert_array_equal(result[field], np.array(ids, np.int32), strict=True, err_msg=field)
    cameras = [source.camera(name).id for name in remap.CAMERAS]
    lights = [source.light(name).id for name in remap.LIGHTS]
    slots = [source.geom(name).id for name in OBJECTS]
    actual = {key: result[key][:, cameras] for key in IMAGES}
    for key in ('geom_xpos', 'geom_xmat'):
        actual[key] = result[key][:, slots]
    lookup = np.array([*names, ''])
    for field, key in [('raster_geomid', 'owner'), ('ray_geomid', 'blocker')]:
        ids = actual.pop(field)
        assert ids.dtype == np.int32 and np.all((ids >= -1) & (ids < source.ngeom)), field
        actual[key] = lookup[ids]
    for key in ('blocker', 'visibility'):
        actual[key] = actual[key][..., lights]
    actual['direct'] = actual['direct'][..., lights, :]
    for key in ('valid', 'sampled', 'visibility'):
        assert actual[key].dtype == np.bool_, key
    return actual


def check_permutations(cases, results):
    """Check results[case.name] with OUTPUTS in local slots; return aligned frames by step."""
    aligned, seen = {}, set()
    for case in cases:
        identity = case.order, case.step
        assert identity not in seen, identity
        seen.add(identity)
        actual = _canonical(case, results[case.name])
        dtype = case.inputs['qpos'].dtype.type
        remap._check(actual, reference(case), dtype)
        if case.step in aligned:
            remap._check(actual, aligned[case.step], dtype)
        else:
            aligned[case.step] = actual
    assert seen == {(order, step) for order in ORDERS for step, _, _ in STEPS}
    return aligned
