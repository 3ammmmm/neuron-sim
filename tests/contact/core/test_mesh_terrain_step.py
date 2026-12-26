"""Whole steps with convex meshes and height-field terrain: the NKI simulator against the host reference.

Scenes, each started from contacting poses that vary a little per environment (some environments have no
contact at all):

- ``gripper``: two 24-vertex finger meshes closing on a cube that rests on a floor plane (GRIPPER_XML).
  Families convex_convex and plane_convex.
- ``terrain``: a box, a mesh and a capsule on a 17 x 21 random height field (terrain_xml). Families
  hfield_convex with a moving window per pair, and hfield_capsule.
- ``convex``: the shipped convex asset, three convex meshes and a box on a floor, with one mesh stacked on
  the box in some environments. Families plane_convex and convex_convex. Stepped by the chip tests.

The poses are found with MuJoCo: every body is lowered until its geom first touches what it rests on, then
pressed a few millimetres further (or lifted clear). The scene builders and the step comparison are shared
with tests/chip/contact/test_mesh_terrain_step.py.
"""

import math

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import families, hfield_convex_window, make_contact_layout
from neuron_sim.sim import Sim
from tests.contact.convex_ccd.test_convex_hull_scale import GRIPPER_XML
from tests.contact.hfield.test_hfield_convex_window import terrain_xml

SCENES = ('gripper', 'terrain', 'convex')
NENV = 7
CONTACT = ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')
STATE = ('qpos', 'qvel')
# Geom pairs, by name, that touch in environment 0 of each scene.
TOUCHING = {
    'gripper': {('cube', 'floor'), ('cube', 'finger_left'), ('cube', 'finger_right')},
    'terrain': {('ground', 'solid_box'), ('ground', 'solid_mesh'), ('ground', 'solid_capsule')},
    'convex': {('box1', 'floor'), ('floor', 'tetrahedron'), ('floor', 'pyramid'), ('box1', 'dodecahedron')},
}
# Families each scene must build.
FAMILIES = {
    'gripper': {'convex_convex', 'plane_convex'},
    'terrain': {'hfield_convex', 'hfield_capsule'},
    'convex': {'convex_convex', 'plane_convex'},
}
_BISECTIONS = 48

# Gripper poses, one per environment, cycled: cube shift along x, cube height change, yaw and tilt about x in
# degrees, left and right slide positions (positive closes the finger on the cube). At qpos0 the cube rests
# exactly on the floor and each finger overlaps it by .001.
_GRIPPER_POSES = (
    (0., -.002, 0., 0., 0., 0.),              # floor and both fingers
    (0., -.003, 4., 0., .001, .001),          # yawed cube between pressed fingers
    (0., .01, 0., 0., -.008, -.008),          # no contact
    (.004, -.002, -3., 0., -.006, -.006),     # floor only
    (0., -.001, 0., 4., .001, 0.),            # cube tilted onto one bottom edge
    (-.003, -.0015, 2., 0., .0005, -.007),    # floor and the left finger
    (0., .012, 6., 0., -.009, -.009),         # no contact
)


# Scene builders -----------------------------------------------------------------------------------------------


def _id(mjm, kind, name):
    return mujoco.mj_name2id(mjm, kind, name)


def _address(mjm, body):
    """qpos address of the free or slide joint of a body."""
    return int(mjm.jnt_qposadr[mjm.body_jntadr[body]])


def _random_quat(rng):
    quat = rng.normal(size=4)
    return quat / np.linalg.norm(quat)


def _yaw_quat(angle):
    return np.array([math.cos(angle / 2), 0., 0., math.sin(angle / 2)])


def _touches(mjm, data, geom, other):
    """Whether geoms geom and other penetrate at the pose of data (MuJoCo, margin as in the model)."""
    mujoco.mj_fwdPosition(mjm, data)
    contact = data.contact
    pair = (np.sort(contact.geom, axis=1) == sorted((geom, other))).all(axis=1)
    return bool((pair & (contact.dist < 0)).any())


def _drop(mjm, data, body, other, low, high, depth):
    """Move the free body along z so that its geom sits depth below the height where it first touches other.

    low and high are heights of the geom centre: at low the geom touches other, at high it does not. A
    negative depth leaves the geom that far above the touching height. Return the final geom centre height.
    """
    geom = int(mjm.body_geomadr[body])
    address = _address(mjm, body)
    mujoco.mj_kinematics(mjm, data)
    offset = data.geom_xpos[geom, 2] - data.qpos[address + 2]

    def touches(height):
        data.qpos[address + 2] = height - offset
        return _touches(mjm, data, geom, other)

    assert touches(low) and not touches(high), (mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, body), low, high)
    for _ in range(_BISECTIONS):
        middle = (low + high) / 2
        if touches(middle):
            low = middle
        else:
            high = middle
    data.qpos[address + 2] = high - depth - offset
    return high - depth


def _depth(env):
    """Penetration of a resting body: 2 to 5 mm; every third environment lifts every body 5 cm clear."""
    return -.05 if env % 3 == 2 else .002 + .001 * (env % 4)


def gripper_qpos(nenv):
    """(nenv, nq) float32 start positions of GRIPPER_XML, cycling through _GRIPPER_POSES."""
    mjm = mujoco.MjModel.from_xml_string(GRIPPER_XML)
    cube = _address(mjm, _id(mjm, mujoco.mjtObj.mjOBJ_BODY, 'cube'))
    left = int(mjm.jnt_qposadr[_id(mjm, mujoco.mjtObj.mjOBJ_JOINT, 'left')])
    right = int(mjm.jnt_qposadr[_id(mjm, mujoco.mjtObj.mjOBJ_JOINT, 'right')])
    qpos = np.tile(mjm.qpos0, (nenv, 1))
    for env in range(nenv):
        shift, lift, yaw, tilt, close_left, close_right = _GRIPPER_POSES[env % len(_GRIPPER_POSES)]
        half_yaw, half_tilt = math.radians(yaw) / 2, math.radians(tilt) / 2
        # Yaw about z, then tilt about the body x axis.
        quat = np.array([math.cos(half_yaw) * math.cos(half_tilt), math.cos(half_yaw) * math.sin(half_tilt),
                         math.sin(half_yaw) * math.sin(half_tilt), math.sin(half_yaw) * math.cos(half_tilt)])
        qpos[env, cube:cube + 3] += (shift, 0., lift)
        qpos[env, cube + 3:cube + 7] = quat
        qpos[env, left] = close_left
        qpos[env, right] = close_right
    return qpos.astype(np.float32)


def terrain_qpos(mjm, nenv, seed=0):
    """(nenv, nq) float32 start positions of terrain_xml: each body in its own band across the field.

    Box, mesh and capsule sit at field x of about -.6, 0 and .6 times the half length (so they never touch
    each other) and a random y, with a random orientation, pressed _depth(env) into the terrain.
    """
    rng = np.random.default_rng(seed)
    ground = _id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, mjm.geom_quat[ground])
    rotation = rotation.reshape(3, 3)
    base = mjm.geom_pos[ground]
    size = mjm.hfield_size[mjm.geom_dataid[ground]]
    bodies = [_id(mjm, mujoco.mjtObj.mjOBJ_BODY, f'solid_{kind}') for kind in ('box', 'mesh', 'capsule')]
    data = mujoco.MjData(mjm)
    qpos = np.empty((nenv, mjm.nq))
    for env in range(nenv):
        data.qpos[:] = mjm.qpos0
        for body, band in zip(bodies, (-.6, 0., .6), strict=True):
            address = _address(mjm, body)
            local = np.array([(band + rng.uniform(-.04, .04)) * size[0], rng.uniform(-.5, .5) * size[1], 0.])
            data.qpos[address:address + 3] = base + rotation @ local
            data.qpos[address + 3:address + 7] = _random_quat(rng)
            reach = float(mjm.geom_rbound[mjm.body_geomadr[body]])
            _drop(mjm, data, body, ground, base[2], base[2] + size[2] + reach + .05, _depth(env))
        qpos[env] = data.qpos
    return qpos.astype(np.float32)


def convex_qpos(mjm, nenv, seed=0):
    """(nenv, nq) float32 start positions of the convex asset.

    The four bodies stand in a row on the floor, spaced by their bounding spheres, pressed _depth(env) into
    it. The box only turns about z; the meshes take random orientations. In every fourth environment
    (starting with environment 0) the dodecahedron rests on top of the box instead of on the floor.
    """
    rng = np.random.default_rng(seed)
    floor = _id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    names = ('tetrahedron', 'dodecahedron', 'box', 'pyramid')
    bodies = {name: _id(mjm, mujoco.mjtObj.mjOBJ_BODY, name) for name in names}
    reach = {name: float(mjm.geom_rbound[mjm.body_geomadr[body]]) for name, body in bodies.items()}
    row = [0.]
    for first, second in zip(names, names[1:], strict=False):
        row.append(row[-1] + reach[first] + reach[second] + .1)
    centre = (row[0] + row[-1]) / 2
    box = int(mjm.body_geomadr[bodies['box']])
    top = float(mjm.geom_size[box, 2])
    data = mujoco.MjData(mjm)
    qpos = np.empty((nenv, mjm.nq))
    for env in range(nenv):
        data.qpos[:] = mjm.qpos0
        stacked = env % 4 == 0
        for name, x in zip(names, row, strict=True):
            address = _address(mjm, bodies[name])
            data.qpos[address:address + 3] = (x - centre + rng.uniform(-.03, .03), 2. + rng.uniform(-.1, .1), 0.)
            data.qpos[address + 3:address + 7] = (_yaw_quat(rng.uniform(0, np.pi)) if name == 'box'
                                                  else _random_quat(rng))
        for name in ('tetrahedron', 'box', 'pyramid'):
            _drop(mjm, data, bodies[name], floor, 0., reach[name] + .05, _depth(env))
        dodecahedron = bodies['dodecahedron']
        if stacked:
            mujoco.mj_kinematics(mjm, data)
            address = _address(mjm, dodecahedron)
            data.qpos[address:address + 2] = data.geom_xpos[box, :2]
            height = float(data.geom_xpos[box, 2])
            _drop(mjm, data, dodecahedron, box, height, height + top + reach['dodecahedron'] + .05, _depth(env))
        else:
            _drop(mjm, data, dodecahedron, floor, 0., reach['dodecahedron'] + .05, _depth(env))
        qpos[env] = data.qpos
    return qpos.astype(np.float32)


def convex_source():
    """Path of the shipped convex asset."""
    return str(neuron_sim.asset('convex/convex.xml'))


def scene(name, nenv):
    """(source, mjm, qpos) of a named scene: the Sim source, its MuJoCo model and (nenv, nq) start positions."""
    if name == 'gripper':
        return GRIPPER_XML, mujoco.MjModel.from_xml_string(GRIPPER_XML), gripper_qpos(nenv)
    if name == 'terrain':
        xml = terrain_xml()
        mjm = mujoco.MjModel.from_xml_string(xml)
        return xml, mjm, terrain_qpos(mjm, nenv)
    if name == 'convex':
        source = convex_source()
        mjm = mujoco.MjModel.from_xml_path(source)
        return source, mjm, convex_qpos(mjm, nenv)
    raise ValueError(f'unknown scene {name!r}; expected one of {SCENES}')


# Step comparison ----------------------------------------------------------------------------------------------


def start(source, nenv, device, qpos):
    """A Sim of source on device, reset to qpos."""
    sim = Sim(source, nenv, device=device)
    sim.reset(qpos=qpos)
    return sim


def read_step(sim):
    """The fields compared after a step: ncon, contact_cand, the contact fields and the state."""
    return sim.read('ncon', 'contact_cand', *CONTACT, *STATE)


def touching(mjm, values, env=0):
    """Geom-name pairs, sorted, of the active contacts of one environment."""
    rows = np.flatnonzero(values['contact_cand'][env] >= 0)
    return {tuple(sorted(mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) for geom in pair))
            for pair in values['contact_geom'][env, rows]}


def match_contacts(got, want):
    """Pair the active contact rows of got with those of want.

    Rows are matched within one environment and one geom pair, each row of want with the unmatched row of
    got whose position is nearest. Return ((envs, rows) of got, (envs, rows) of want), index arrays in want
    order.
    """
    np.testing.assert_array_equal(got['ncon'], want['ncon'])
    picked_got, picked_want = [], []
    for env, count in enumerate(want['ncon']):
        mine = list(np.flatnonzero(got['contact_cand'][env] >= 0))
        theirs = np.flatnonzero(want['contact_cand'][env] >= 0)
        assert len(mine) == len(theirs) == count, (env, len(mine), len(theirs), count)
        for row in theirs:
            key = sorted(want['contact_geom'][env, row])
            options = [other for other in mine if sorted(got['contact_geom'][env, other]) == key]
            assert options, f'env {env}: no contact between geoms {key}'
            best = min(options, key=lambda other: np.linalg.norm(
                got['contact_pos'][env, other].astype(np.float64) - want['contact_pos'][env, row]))
            mine.remove(best)
            picked_got.append((env, best))
            picked_want.append((env, row))

    def index(picked):
        envs = np.array([env for env, _ in picked], np.intp)
        rows = np.array([row for _, row in picked], np.intp)
        return envs, rows

    return index(picked_got), index(picked_want)


def compare_step(got, want):
    """Contacts of got and want agree row by row at the kernel tolerance; qpos and qvel to 1e-3 / 1e-4."""
    from tests.support.kernel_contract_checks import assert_kernel_fields

    mine, theirs = match_contacts(got, want)
    assert_kernel_fields('contact_assemble', '*', {name: got[name][mine] for name in CONTACT},
                         {name: want[name][theirs] for name in CONTACT})
    for name in STATE:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-3, atol=1e-4, err_msg=name)


def check_start(name, mjm, want):
    """The scene starts as designed: the expected pairs touch in env 0, and some env has no contact."""
    assert TOUCHING[name] <= touching(mjm, want), (name, touching(mjm, want))
    if len(want['ncon']) >= 3:
        assert not want['ncon'].all(), name


# Tests --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('name', SCENES)
def test_layout_families(name):
    _, mjm, _ = scene(name, 1)
    model = loader.put_model(mjm)
    assert FAMILIES[name] <= set(families(model)), (name, families(model))
    if name != 'terrain':
        return
    layout = make_contact_layout(model)
    entry, = (family for family in layout.families if family.name == 'hfield_convex')
    solids = set()
    width = 0
    for pair in range(entry.pairs.start, entry.pairs.stop):
        hill, solid = (int(geom) for geom in layout.pair_geom[pair])
        window = hfield_convex_window(model, hill, solid, int(layout.pair_id[pair]))
        assert window is not None, mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, solid)
        width += 2 * window[0] * window[1]
        solids.add(mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, solid))
    assert solids == {'solid_box', 'solid_mesh'}
    assert entry.slots.stop - entry.slots.start == width


@pytest.mark.parametrize('name', SCENES)
def test_start_poses(name):
    _, mjm, qpos = scene(name, NENV)
    assert qpos.shape == (NENV, mjm.nq) and qpos.dtype == np.float32
    assert np.all(np.isfinite(qpos))
    assert not np.array_equal(qpos[0], qpos[1])


@pytest.mark.simulator
@pytest.mark.parametrize('name', ('gripper', 'terrain'))
def test_step_matches_reference(name):
    source, mjm, qpos = scene(name, NENV)
    reference = start(source, NENV, 'cpu', qpos)
    reference.step()
    want = read_step(reference)
    check_start(name, mjm, want)
    simulated = start(source, NENV, 'simulator', qpos)
    simulated.step()
    run = launcher.last_run()
    assert run['execution'] == 'simulator', run['execution']
    assert 'contact_assemble' in [step['segment'] for step in run['steps']]
    compare_step(read_step(simulated), want)
