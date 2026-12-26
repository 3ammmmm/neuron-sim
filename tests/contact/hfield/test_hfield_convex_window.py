"""Height field against box and mesh on fields of more than four prisms: shared scenes and reference checks.

The scene builders at module level (KINDS, SOLIDS, window_xml, window_model, window_poses, window_inputs,
LIMIT_XML, limit_inputs, terrain_xml) are shared with the kernel, chip and whole-step tests. They are
deterministic and need nothing beyond MuJoCo and the host package.
"""

import math

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.narrowphase_hfield_convex import reference as numpy_ref
from neuron_sim.contact.hfield.narrowphase_hfield_convex import static
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.reference import _filter
from neuron_sim.primitives.vector_math.reference import make_frame
from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import (CONTACT_INACTIVE_DIST, hfield_convex_window, hfield_window,
                                               make_contact_layout)
from tests.support import fixtures as testing

SEGMENT = 'narrowphase_hfield_convex'

# Shared scenes -----------------------------------------------------------------------------------------------

KINDS = ('box', 'mesh')
SOLIDS = {'box': 'type="box" size=".18 .14 .1"',
          'mesh': 'type="mesh" mesh="rock"'}
_SHAPES = {**SOLIDS, 'capsule': 'type="capsule" size=".07 .12"'}
# Eight fixed vertices; every one lies within .23 of the body origin.
_ROCK = ('-.16 -.12 -.08  .15 -.13 -.07  .17 .12 -.09  -.14 .13 -.08  '
         '-.1 -.09 .1  .11 -.08 .09  .12 .1 .11  -.09 .11 .1')
# Every solid of these scenes lies inside a sphere of this radius about its body origin, and contains the
# ball of radius .06 about it.
_REACH = .25
_FIELD_POSE = 'pos=".05 -.04 .02" euler="0 0 12"'


def _scene_xml(rows, cols, size, bodies, elevation=None):
    names = ['solid'] if len(bodies) == 1 else [f'solid_{body}' for body in bodies]
    data = '' if elevation is None else ' elevation="' + ' '.join(f'{value:.4f}' for value in elevation) + '"'
    mesh = f'<mesh name="rock" vertex="{_ROCK}"/>' if 'mesh' in bodies else ''
    spread = [.6 * (index - (len(bodies) - 1) / 2) for index in range(len(bodies))]
    solids = ''.join(f'<body name="{name}" pos="{x:g} 0 .6"><freejoint/><geom name="{name}" {_SHAPES[body]}/></body>'
                     for name, body, x in zip(names, bodies, spread, strict=True))
    return f'''<mujoco>
  <asset><hfield name="land" nrow="{rows}" ncol="{cols}" size="{size}"{data}/>{mesh}</asset>
  <worldbody><geom name="ground" type="hfield" hfield="land" {_FIELD_POSE}/>{solids}</worldbody>
</mujoco>'''


def window_xml(kind, rows=9, cols=11, size='1 .8 .2 .1', bodies=None):
    """A field "land" of rows x cols samples under geom "ground", and one free body per entry of bodies.

    bodies defaults to (kind,) and holds distinct names among 'box', 'mesh' and 'capsule'. A single body has
    geom "solid", several have geoms "solid_<name>". Every pair collides through contype/conaffinity.
    """
    return _scene_xml(rows, cols, size, (kind,) if bodies is None else tuple(bodies))


def window_model(kind, rows=9, cols=11, seed=7):
    """window_xml compiled, with uniform random heights in [0, 1] from seed."""
    mjm = mujoco.MjModel.from_xml_string(window_xml(kind, rows, cols))
    mjm.hfield_data[:] = np.random.default_rng(seed).uniform(0, 1, rows * cols)
    return mjm


def _ground(mjm):
    ground = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, mjm.geom_quat[ground])
    return ground, rotation.reshape(3, 3)


def _free_joints(mjm):
    return [joint for joint in range(mjm.njnt) if mjm.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE]


def _surface(mjm, x, y):
    """Height of the triangulated field surface at (x, y) of the field frame, clamped to the field."""
    ground, _ = _ground(mjm)
    asset = mjm.geom_dataid[ground]
    nrow, ncol = int(mjm.hfield_nrow[asset]), int(mjm.hfield_ncol[asset])
    size = mjm.hfield_size[asset]
    start = mjm.hfield_adr[asset]
    heights = mjm.hfield_data[start:start + nrow * ncol].reshape(nrow, ncol).astype(np.float64) * size[2]
    u = min(max((x + size[0]) / (2 * size[0]) * (ncol - 1), 0.), ncol - 1.)
    v = min(max((y + size[1]) / (2 * size[1]) * (nrow - 1), 0.), nrow - 1.)
    col, row = min(int(u), ncol - 2), min(int(v), nrow - 2)
    fx, fy = u - col, v - row
    corner, right, up, far = (heights[row, col], heights[row, col + 1], heights[row + 1, col],
                              heights[row + 1, col + 1])
    if fx >= fy:
        return corner + fx * (right - corner) + fy * (far - right)
    return corner + fy * (up - corner) + fx * (far - up)


def _place(mjm, placements):
    """States staged at mj_kinematics; placements[env][joint] = (point, quat) of each free joint in the field frame."""
    ground, rotation = _ground(mjm)
    joints = _free_joints(mjm)
    sources = []
    for entry in placements:
        state = mujoco.MjData(mjm)
        for joint, (point, quat) in zip(joints, entry, strict=True):
            address = mjm.jnt_qposadr[joint]
            state.qpos[address:address + 3] = mjm.geom_pos[ground] + rotation @ np.asarray(point, np.float64)
            unit = np.asarray(quat, np.float64) / np.linalg.norm(quat)
            mujoco.mju_mulQuat(state.qpos[address + 3:address + 7], mjm.geom_quat[ground], unit)
        sources.append(state)
    return testing.staged(mjm, sources, 'mj_kinematics')


def window_poses(mjm, nenv, seed=0):
    """Random poses of every free body, staged at mj_kinematics.

    Per env and body: x and y uniform inside 80% of the field, a random orientation, and the body origin at
    the surface height under it plus an offset. Envs cycle through penetrating (offset in [-.03, .03], 4 of 6),
    separated (the solid .3 above the surface under its origin, 1 of 6) and outside the field along x
    (1 of 6).
    """
    rng = np.random.default_rng(seed)
    ground, _ = _ground(mjm)
    size = mjm.hfield_size[mjm.geom_dataid[ground]]
    placements = []
    for env in range(nenv):
        entry = []
        for _ in _free_joints(mjm):
            x, y = rng.uniform(-.8, .8, 2) * size[:2]
            quat = rng.normal(size=4)
            press, side = rng.uniform(-.03, .03), rng.uniform(.05, .3)
            if env % 6 == 5:
                x = math.copysign(size[0] + _REACH + side, x)
                z = _surface(mjm, x, y) + press
            elif env % 3 == 2:
                z = _surface(mjm, x, y) + _REACH + .3
            else:
                z = _surface(mjm, x, y) + press
            entry.append(((x, y, z), quat))
        placements.append(entry)
    return _place(mjm, placements)


def _round(mjm, poses, dtype):
    for values in (mjm.geom_size, mjm.hfield_size, mjm.geom_rbound):
        values[:] = values.astype(dtype)
    for pose in poses:
        pose.geom_xpos[:] = pose.geom_xpos.astype(dtype)
        pose.geom_xmat[:] = pose.geom_xmat.astype(dtype)


def _inputs(mjm, poses, dtype):
    _round(mjm, poses, dtype)
    model = loader.put_model(mjm)
    return mjm, model, loader.put_data(mjm, poses, model, dtype), poses


def window_inputs(kind, nenv, seed=0, rows=9, cols=11, dtype=np.float32):
    """(mjm, model, data, poses) of window_model(kind, rows, cols) at window_poses(mjm, nenv, seed).

    Sizes and poses are rounded to dtype, so MuJoCo C and the package see the same numbers.
    """
    mjm = window_model(kind, rows, cols)
    return _inputs(mjm, window_poses(mjm, nenv, seed), dtype)


# A flat 17x17 field (cells of 1/16) and a flat box pressed .01 into it. The box covers about 40 cells, two
# prisms a cell, so more than 50 prisms touch; its 11x11 window (242 slots) keeps the kernel within SBUF.
LIMIT_XML = '''<mujoco>
  <asset><hfield name="flat" nrow="17" ncol="17" size=".5 .5 .1 .1"/></asset>
  <worldbody><geom name="ground" type="hfield" hfield="flat"/>
    <body name="solid" pos="0 0 .02"><freejoint/><geom name="solid" type="box" size=".2 .2 .03"/></body>
  </worldbody>
</mujoco>'''
_LIMIT_PRESS = .01
_LIMIT_TILT = math.radians(.5)
# The tilt axis lies along no edge of the box: about x or y, the box would keep a bottom edge level and its side
# faces upright, and every prism under that edge (or beside those faces) would touch it along a shared edge or
# face at one depth, where the witness is any point of the overlap.
_LIMIT_AXIS = (math.cos(math.radians(30)), math.sin(math.radians(30)))


def _limit_inputs(nenv, dtype, cap=None):
    xml = LIMIT_XML if cap is None else LIMIT_XML.replace(
        '<mujoco>', f'<mujoco><custom><numeric name="max_contact_points" data="{cap}"/></custom>', 1)
    mjm = mujoco.MjModel.from_xml_string(xml)
    rng = np.random.default_rng(13)
    placements = []
    half = float(mjm.geom_size[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'solid'), 2])
    for env in range(nenv):
        x, y = rng.uniform(-.08, .08, 2)
        yaw = rng.uniform(0, np.pi)
        cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
        ct, st = math.cos(_LIMIT_TILT / 2), math.sin(_LIMIT_TILT / 2)
        ax, ay = _LIMIT_AXIS
        # yaw about z after a half-degree tilt about the horizontal axis _LIMIT_AXIS of the box frame
        quat = (cz * ct, st * (cz * ax - sz * ay), st * (cz * ay + sz * ax), sz * ct)
        height = half + .2 if env % 4 == 3 else half - _LIMIT_PRESS
        placements.append([((x, y, height), quat)])
    return _inputs(mjm, _place(mjm, placements), dtype)


def limit_inputs(nenv, dtype=np.float32):
    """(mjm, model, data, poses) of LIMIT_XML: the flat box pressed .01 into the flat field with a random
    shift and yaw and a half-degree tilt about an axis along no box edge, so that no prism touches it along
    a shared edge or face (where its witness would not be unique), except every fourth env, where it hangs .2
    above the field."""
    return _limit_inputs(nenv, dtype)


def terrain_xml(rows=17, cols=21):
    """A random field of rows x cols samples with one box, one mesh and one capsule body, for step tests."""
    elevation = np.random.default_rng(17).uniform(0, 1, rows * cols)
    return _scene_xml(rows, cols, '1 .8 .2 .1', ('box', 'mesh', 'capsule'), elevation)


# A 9x11 field with a box "cone" that carries an analytic cone (radius .1, height .4, along +z) and a plain box.
_CONE_XML = '''<mujoco>CUSTOM
  <asset><hfield name="land" nrow="9" ncol="11" size="1 .8 .2 .1"/></asset>
  <worldbody><geom name="ground" type="hfield" hfield="land" FIELD/>
    <body name="cone" pos="-.3 0 .6"><freejoint/><geom name="cone" type="box" size=".1 .1 .2"/></body>
    <body name="plain" pos=".3 0 .6"><freejoint/><geom name="plain" type="box" size=".18 .14 .1"/></body>
  </worldbody>
</mujoco>'''


def cone_carrier_inputs(nenv, declared, dtype=np.float64):
    """(mjm, model, data) of _CONE_XML with random heights, staged at mj_kinematics.

    The cone is declared in the MJCF numeric neuron_sim_cones when declared is True, and attached otherwise.
    In each env the upright cone stands .01 into the surface under its axis and the plain box has a random
    orientation with its origin within .03 of the surface; every third env lifts both .5 above the field.
    """
    from neuron_sim.contact.core.cone_geometry.host import Cone, attach

    custom = '<custom><numeric name="neuron_sim_cones" data="1 3"/></custom>' if declared else ''
    mjm = mujoco.MjModel.from_xml_string(_CONE_XML.replace('CUSTOM', custom).replace('FIELD', _FIELD_POSE))
    assert [mjm.geom(name).id for name in ('ground', 'cone', 'plain')] == [0, 1, 2]
    mjm.hfield_data[:] = np.random.default_rng(9).uniform(0, 1, 99)
    rng = np.random.default_rng(10)
    placements = []
    for env in range(nenv):
        lift = .5 if env % 3 == 2 else 0.
        x, y = rng.uniform(-.45, -.15), rng.uniform(-.3, .3)
        cone = ((x, y, _surface(mjm, x, y) + .19 + lift), (1., 0., 0., 0.))
        x, y = rng.uniform(.15, .45), rng.uniform(-.3, .3)
        plain = ((x, y, _surface(mjm, x, y) + rng.uniform(-.03, .03) + lift), rng.normal(size=4))
        placements.append([cone, plain])
    poses = _place(mjm, placements)
    model = loader.put_model(mjm)
    if not declared:
        model = attach(model, [Cone(1, .1, .4, 3)])
    return mjm, model, loader.put_data(mjm, poses, model, dtype)


# Helpers ------------------------------------------------------------------------------------------------------


def _row(model, dtype):
    _, intervals, rows = static.tables(model.cast(dtype))
    (interval,), (row,) = intervals, rows
    return interval, row


def _window_prisms(row, data, env):
    """Window slot -> global prism of one env, from MuJoCo's subgrid formulas in float64; {} without overlap."""
    hill, solid, field, hull, window = row
    xpos, xmat = data.geom_xpos[env].astype(np.float64), data.geom_xmat[env].astype(np.float64)
    local = (hull.vert.astype(np.float64) @ xmat[solid].T + xpos[solid] - xpos[hill]) @ xmat[hill]
    lower, upper = local.min(axis=0), local.max(axis=0)
    size = field.hfield_size.astype(np.float64)
    if (lower[0] > size[0] or upper[0] < -size[0] or lower[1] > size[1] or upper[1] < -size[1]
            or lower[2] > size[2] or upper[2] < -size[3]):
        return {}
    nrow, ncol = field.hfield_data.shape
    bounds = []
    for axis, count in enumerate((ncol - 1, nrow - 1)):
        first = max(0, math.floor((lower[axis] + size[axis]) / (2 * size[axis]) * count))
        last = min(count, math.ceil((upper[axis] + size[axis]) / (2 * size[axis]) * count))
        if first == last:
            first, last = first - (first > 0), last + (last < count)
        bounds.append((first, last))
    (cmin, cmax), (rmin, rmax) = bounds
    rows, cols = window
    assert rmax - rmin <= rows and cmax - cmin <= cols
    return {2 * (r * cols + c) + tri: 2 * ((rmin + r) * (ncol - 1) + cmin + c) + tri
            for r in range(rmax - rmin) for c in range(cmax - cmin) for tri in range(2)}


def _check_slot(result, env, slot, record, dtype):
    if record is None:
        assert result.cand_dist[env, slot] == CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(result.cand_pos[env, slot], 0)
        np.testing.assert_array_equal(result.cand_frame[env, slot], 0)
        return
    dist, pos, normal = record
    assert result.cand_dist[env, slot] == dist
    np.testing.assert_array_equal(result.cand_pos[env, slot], pos)
    np.testing.assert_allclose(result.cand_frame[env, slot], make_frame(normal[None])[0],
                               rtol=0, atol=16 * np.finfo(dtype).eps)


def _check_compacted(result, env, records, cap):
    """Compacted contacts of a single-pair model; records maps candidate slot -> (dist, pos, frame) in slot order."""
    keep = list(records) if cap is None else sorted(records, key=lambda slot: records[slot][0])[:cap]
    dropped = len(records) - len(keep)
    assert result.ncon[env] == len(keep)
    assert result.overflow_count[env, flags.counter_index('contact_overflow')] == dropped
    assert result.flags[env] == (int(dropped > 0) << flags.bit('CONTACT_OVERFLOW'))
    active = np.flatnonzero(result.contact_cand[env] >= 0)
    np.testing.assert_array_equal(result.contact_cand[env, active], keep)
    inactive = result.contact_cand[env] < 0
    np.testing.assert_array_equal(result.contact_cand[env, inactive], -1)
    np.testing.assert_array_equal(result.contact_dist[env, inactive], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(result.contact_pos[env, inactive], 0)
    np.testing.assert_array_equal(result.contact_frame[env, inactive], 0)
    for index, slot in zip(active, keep, strict=True):
        dist, pos, frame = records[slot]
        assert result.contact_dist[env, index] == dist
        np.testing.assert_array_equal(result.contact_pos[env, index], pos)
        np.testing.assert_array_equal(result.contact_frame[env, index], frame)


# Tests --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', KINDS)
def test_prism_subset(kind, dtype):
    _, model, data, _ = window_inputs(kind, 12, seed=2, dtype=dtype)
    _, (hill, solid, field, hull, _) = _row(model, dtype)
    poses = data.geom_xpos[:, hill], data.geom_xmat[:, hill], data.geom_xpos[:, solid], data.geom_xmat[:, solid]
    whole = contacts(field, hull, *poses)
    assert whole[0].any()
    ids = np.random.default_rng(4).permutation(whole[0].shape[1])[:37]
    ids = np.append(ids, ids[0])
    part = contacts(field, hull, *poses, prisms=ids)
    for full, subset in zip(whole, part, strict=True):
        assert subset.shape == (data.nenv, len(ids)) + full.shape[2:]
        np.testing.assert_array_equal(subset, full[:, ids])
    empty = contacts(field, hull, *poses, prisms=np.zeros(0, np.intp))
    assert [value.shape for value in empty] == [(data.nenv, 0), (data.nenv, 0), (data.nenv, 0, 3), (data.nenv, 0, 3)]
    with pytest.raises(ValueError, match='prism indices'):
        contacts(field, hull, *poses, prisms=[whole[0].shape[1]])


@pytest.mark.parametrize('kind', KINDS)
def test_static_rows(kind):
    _, model, _, _ = window_inputs(kind, 1, dtype=np.float64)
    layout = make_contact_layout(model)
    (start, width), (hill, solid, field, hull, window) = _row(model, np.float64)
    assert window == hfield_window(model, hill, solid, -1)
    assert window[0] < field.hfield_data.shape[0] - 1 and window[1] < field.hfield_data.shape[1] - 1
    assert width == 2 * window[0] * window[1]
    assert layout.candidates[(hill, solid, layout.pair_dim[0])] == ((0, start, width),)


def test_mixed_rows():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="small" nrow="2" ncol="3" size=".5 .5 .1 .1"/>
      <hfield name="land" nrow="9" ncol="11" size="1 .8 .2 .1"/></asset>
      <worldbody><geom name="left" type="hfield" hfield="small" pos="-4 0 0"/>
        <geom name="ground" type="hfield" hfield="land"/>
        <body><freejoint/><geom name="solid" type="box" size=".18 .14 .1"/></body></worldbody></mujoco>''')
    mjm.hfield_data[mjm.hfield_adr[1]:] = np.random.default_rng(3).uniform(0, 1, 99)
    model = loader.put_model(mjm)
    family, intervals, rows = static.tables(model)
    assert [row[:2] for row in rows] == [(0, 2), (1, 2)]
    assert rows[0][-1] is None and rows[1][-1] == hfield_convex_window(model, 1, 2, -1) == (4, 4)
    assert intervals == ((family.slots.start, 4), (family.slots.start + 4, 32))
    poses = _place(mjm, [[((.1, -.2, _surface(mjm, .1, -.2)), (1., .2, -.1, .3))]])
    data = loader.put_data(mjm, poses, model, np.float64)
    result = numpy_ref.run(model, data)
    refs = testing.staged(mjm, poses, 'mj_collision')
    assert result.ncon[0] == refs[0].ncon > 0
    np.testing.assert_array_equal(result.cand_dist[0, :4], CONTACT_INACTIVE_DIST)


def test_window_width_mismatch(monkeypatch):
    mjm = window_model('box')
    monkeypatch.setattr(static, 'hfield_convex_window', lambda *args: (1, 1))
    with pytest.raises(ValueError, match='window 1x1 requires 2 prism slots, layout provides 32'):
        static.tables(loader.put_model(mjm))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', KINDS)
def test_window_matches_whole_field(kind, dtype):
    _, model, data, _ = window_inputs(kind, 24, seed=3, dtype=dtype)
    (start, width), row = _row(model, dtype)
    hill, solid, field, hull, window = row
    assert width <= 50
    valid, dist, pos, normal = contacts(field, hull, data.geom_xpos[:, hill], data.geom_xmat[:, hill],
                                        data.geom_xpos[:, solid], data.geom_xmat[:, solid])
    result = numpy_ref.candidates(model, data)
    moved = False
    for env in range(data.nenv):
        slots = _window_prisms(row, data, env)
        moved |= bool(slots) and min(slots.values()) > 0
        assert set(np.flatnonzero(valid[env])) <= set(slots.values())
        for slot in range(width):
            prism = slots.get(slot)
            record = None if prism is None or not valid[env, prism] else (dist[env, prism], pos[env, prism],
                                                                          normal[env, prism])
            _check_slot(result, env, start + slot, record, dtype)
        if env % 6 == 5:
            assert not slots and not valid[env].any()
        elif env % 3 != 2:
            assert valid[env].any()
    assert moved


@pytest.mark.parametrize('kind', KINDS)
def test_small_field_window_is_whole_field(kind):
    mjm = mujoco.MjModel.from_xml_string(window_xml(kind, rows=3, cols=4, size='.18 .12 .2 .1'))
    mjm.hfield_data[:] = np.random.default_rng(5).uniform(0, 1, 12)
    rng = np.random.default_rng(6)
    placements = [[((0., 0., _surface(mjm, 0., 0.) + rng.uniform(-.02, .02)), rng.normal(size=4))]
                  for _ in range(8)]
    _, model, data, _ = _inputs(mjm, _place(mjm, placements), np.float64)
    (start, width), row = _row(model, np.float64)
    hill, solid, field, hull, window = row
    assert window == (2, 3) and width == 12
    valid, dist, pos, normal = contacts(field, hull, data.geom_xpos[:, hill], data.geom_xmat[:, hill],
                                        data.geom_xpos[:, solid], data.geom_xmat[:, solid])
    assert valid.any(axis=1).all()
    result = numpy_ref.candidates(model, data)
    for env in range(data.nenv):
        assert _window_prisms(row, data, env) == {slot: slot for slot in range(12)}
        for prism in range(12):
            record = (dist[env, prism], pos[env, prism], normal[env, prism]) if valid[env, prism] else None
            _check_slot(result, env, start + prism, record, np.float64)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', KINDS)
def test_mujoco_contacts(kind, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, model, data, poses = window_inputs(kind, 12, seed=1, dtype=dtype)
    expected = numpy_ref.run(model, data)
    refs = testing.staged(mjm, poses, 'mj_collision')
    assert expected.ncon.any() and not expected.ncon.all()
    references = [mjref.contacts(mjm, state) for state in refs]
    result = metrics.match_contacts(mjm, references, loader.get_data(model, expected), SEGMENT,
                                    metrics.Tolerances.load(), np.dtype(dtype).name, dtype, family='hfield_convex')
    errors = [item.line() for item in result.results if not item.ok]
    assert not errors, errors


def _limit_records(row, data, start):
    """Per env: candidate slot -> (dist, pos, frame) kept by the pair limit; per env count and deepest dist
    of the window contacts before the limit."""
    hill, solid, field, hull, window = row
    width = 2 * window[0] * window[1]
    maps = [_window_prisms(row, data, env) for env in range(data.nenv)]
    ids = np.unique([prism for slots in maps for prism in slots.values()]).astype(np.intp)
    valid, dist, pos, normal = contacts(field, hull, data.geom_xpos[:, hill], data.geom_xmat[:, hill],
                                        data.geom_xpos[:, solid], data.geom_xmat[:, solid], prisms=ids)
    column = {prism: index for index, prism in enumerate(ids)}
    hits = np.zeros((data.nenv, width), bool)
    depth = np.zeros((data.nenv, width), data.dtype)
    point = np.zeros((data.nenv, width, 3), data.dtype)
    direction = np.zeros((data.nenv, width, 3), data.dtype)
    for env, slots in enumerate(maps):
        for slot, prism in slots.items():
            index = column[prism]
            hits[env, slot] = valid[env, index]
            depth[env, slot], point[env, slot], direction[env, slot] = dist[env, index], pos[env, index], normal[env, index]
    before = hits.sum(axis=1), np.where(hits, depth, np.inf).min(axis=1)
    _filter(hits, depth, point)
    records = []
    for env in range(data.nenv):
        slots = np.flatnonzero(hits[env])
        frames = make_frame(direction[env, slots])
        records.append({start + slot: (depth[env, slot], point[env, slot], frame)
                        for slot, frame in zip(slots, frames, strict=True)})
    return records, before


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pair_limit(dtype):
    _, model, data, _ = limit_inputs(4, dtype)
    (start, width), row = _row(model, dtype)
    assert row[-1] is not None and width == 2 * row[-1][0] * row[-1][1] > 50
    records, (before, deepest) = _limit_records(row, data, start)
    result = numpy_ref.run(model, data)
    for env in range(data.nenv):
        if env % 4 == 3:
            assert before[env] == 0 and not records[env]
        else:
            assert before[env] > 50 and len(records[env]) == 50
            assert result.cand_dist[env, start:start + width].min() == deepest[env]
        active = start + np.flatnonzero(result.cand_dist[env, start:start + width] < CONTACT_INACTIVE_DIST)
        np.testing.assert_array_equal(active, list(records[env]))
        for slot, (dist, pos, frame) in records[env].items():
            assert result.cand_dist[env, slot] == dist
            np.testing.assert_array_equal(result.cand_pos[env, slot], pos)
            np.testing.assert_allclose(result.cand_frame[env, slot], frame, rtol=0, atol=16 * np.finfo(dtype).eps)
        _check_compacted(result, env, {slot: (result.cand_dist[env, slot], result.cand_pos[env, slot],
                                              result.cand_frame[env, slot]) for slot in records[env]}, None)


def test_pair_limit_overflow():
    _, model, data, _ = _limit_inputs(4, np.float32, cap=20)
    (start, _), row = _row(model, np.float32)
    records, _ = _limit_records(row, data, start)
    result = numpy_ref.run(model, data)
    for env in range(data.nenv):
        kept = {slot: (result.cand_dist[env, slot], result.cand_pos[env, slot], result.cand_frame[env, slot])
                for slot in records[env]}
        _check_compacted(result, env, kept, 20)
    assert result.ncon.max() == 20 and result.ncon[3] == 0


@pytest.mark.parametrize('kind', KINDS)
def test_no_contact_outside_or_above(kind):
    mjm = window_model(kind)
    ground, _ = _ground(mjm)
    size = mjm.hfield_size[mjm.geom_dataid[ground]]
    top = mjm.hfield_data.max() * size[2]
    points = [(size[0] + _REACH + .05, 0., .1), (0., -size[1] - _REACH - .05, .1), (.2, .1, top + _REACH + .05),
              (-.3, .2, -size[3] - _REACH - .05), (-3., 2., .1)]
    quats = np.random.default_rng(8).normal(size=(len(points), 4))
    _, model, data, _ = _inputs(mjm, _place(mjm, [[pose] for pose in zip(points, quats, strict=True)]), np.float64)
    (start, width), row = _row(model, np.float64)
    env, slot, dist, pos, frame = numpy_ref._window_contacts(data, *row)
    assert env.shape == slot.shape == dist.shape == (0,) and pos.shape == (0, 3) and frame.shape == (0, 3, 3)
    result = numpy_ref.run(model, data)
    np.testing.assert_array_equal(result.cand_dist[:, start:start + width], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(result.ncon, 0)
    assert not result.overflow_count.any() and not result.flags.any()


def test_nonzero_margin_window():
    mjm = window_model('box')
    hill, solid = (mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ('ground', 'solid'))
    mjm.geom_margin[solid] = .01
    model = loader.put_model(mjm)
    assert hfield_convex_window(model, hill, solid, -1) is not None
    with pytest.raises(NotImplementedError, match='zero margin'):
        run_segment(model, loader.make_data(model, 1), SEGMENT, device='reference')


@pytest.mark.parametrize('declared', [False, True])
def test_cone_carrier_beside_plain_box(declared):
    """A box carrying a cone and a plain box on the same large field build and run together.

    The cone row keeps the fixed four slots and this stage leaves them inactive; the plain box keeps its
    window contacts; the whole assembly puts the cone stage's contact into the cone slots.
    """
    from neuron_sim.contact.convex_ccd.narrowphase_cone import reference as narrowphase_cone
    from neuron_sim.contact.core.contact_assemble import reference as contact_assemble

    _, model, data = cone_carrier_inputs(6, declared)
    _, intervals, rows = static.tables(model)
    by_solid = {int(row[1]): (interval, row) for interval, row in zip(intervals, rows, strict=True)}
    (cone_start, cone_width), cone_row = by_solid[1]
    (start, width), row = by_solid[2]
    assert cone_row[-1] == static.CONE and cone_width == 4
    assert row[-1] == hfield_window(model, 0, 2, -1) and width == 2 * row[-1][0] * row[-1][1] > 4
    cones = slice(cone_start, cone_start + 4)

    result = numpy_ref.candidates(model, data)
    np.testing.assert_array_equal(result.cand_dist[:, cones], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(result.cand_pos[:, cones], 0)
    env, slot, dist, pos, frame = numpy_ref._window_contacts(data, *row)
    assert len(env) and set(env) < set(range(data.nenv))
    expected = np.full((data.nenv, width), CONTACT_INACTIVE_DIST, data.dtype)
    expected[env, slot] = dist
    np.testing.assert_array_equal(result.cand_dist[:, start:start + width], expected)
    np.testing.assert_array_equal(result.cand_pos[env, start + slot], pos)
    np.testing.assert_array_equal(result.cand_frame[env, start + slot], frame)
    assert numpy_ref.run(model, data).ncon.any()

    assembled = contact_assemble.run(model, data)
    cone = narrowphase_cone.candidates(model, data)
    np.testing.assert_array_equal(assembled.cand_dist[:, cones], cone.cand_dist[:, cones])
    np.testing.assert_array_equal(assembled.cand_dist[:, start:start + width], expected)
    assert (assembled.cand_dist[:, cone_start] < 0).any()
    np.testing.assert_array_equal(assembled.cand_dist[:, cone_start + 1:cone_start + 4], CONTACT_INACTIVE_DIST)
