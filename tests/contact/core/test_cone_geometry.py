"""Closed-form cone witnesses and independent MuJoCo polygonal limits.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.narrowphase_cone import reference as narrowphase_cone
from neuron_sim.contact.core.cone_geometry.host import Cone, attach, declared_pairs, put_model
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.runtime import loader

KINDS = ('plane', 'sphere', 'capsule', 'box', 'mesh', 'hfield')
PLATE = '-1 -.75 .125 1 -.75 .125 0 .75 .125 0 0 -.875'


def scene(kind, count_env, dtype, axis=3, reverse=False):
    attrs = {'plane': 'size="1 1 .1"', 'sphere': 'size=".125"', 'capsule': 'size=".125 .25"',
             'box': 'size="1 .75 .125"', 'mesh': 'mesh="plate"', 'hfield': 'hfield="hill"'}
    carrier = '<geom name="solid" type="box" size=".01 .01 .01"/>'
    other = f'<geom name="other" type="{kind}" {attrs[kind]}/>'
    fixed, moving = (carrier, other) if reverse else (other, carrier)
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><asset><mesh name="plate" vertex="{PLATE}"/>
        <hfield name="hill" nrow="17" ncol="19" size="10 10 1 .5"/></asset>
        <worldbody>{fixed}<body><freejoint/>{moving}</body></worldbody></mujoco>''')
    geom, partner = source.geom('solid').id, source.geom('other').id
    model = put_model(source, [Cone(geom, .375, .5, axis)])
    data = loader.make_data(model, count_env, dtype)
    data.geom_xmat[:] = np.eye(3)
    shift = np.resize(np.array([0., .25, .03125, -.015625], dtype), count_env)
    if kind in ('sphere', 'capsule'):
        data.geom_xpos[:, partner, 0] = .25 + shift
        data.geom_xmat[:, partner] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    else:
        data.geom_xpos[:, geom, 2] = .1875 + shift
        if kind in ('box', 'mesh'):
            data.geom_xpos[:, partner, 2] = -.125
        if kind == 'mesh':
            data.geom_xpos[:, partner] += source.geom_pos[partner]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, source.geom_quat[partner])
            data.geom_xmat[:, partner] = rotation.reshape(3, 3)
        if kind == 'hfield':
            data.geom_xpos[:, geom, :2] = [.25, .375]
    return model, data, shift


@pytest.mark.parametrize('direction,expected', [((0, 0, 1), (0, 0, .25)), ((0, 0, -1), (0, 0, -.25)),
                                                 ((3, 4, 0), (.225, .3, -.25)), ((4, 0, 3), (.375, 0, -.25)),
                                                 ((4, 0, 3.001), (0, 0, .25)), ((0, 0, 0), (0, 0, -.25))])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_support(direction, expected, dtype):
    point = narrowphase_cone.support(np.asarray(direction, dtype), dtype(.375), dtype(.5))
    assert point.dtype == dtype
    np.testing.assert_allclose(point, expected, rtol=0, atol=2 * np.finfo(dtype).eps)


@pytest.mark.parametrize('axis', [-3, -2, -1, 1, 2, 3])
def test_signed_axis(axis):
    model, data, _ = scene('plane', 3, np.float64, axis)
    data.geom_xpos[:, 1, 2] = [.1875, .25, .5]
    data.geom_xmat[:, 1] = np.roll(np.eye(3), abs(axis) - 3, axis=1)
    result = contact_assemble.run(model, data)
    np.testing.assert_array_equal(result.cand_dist[:, 0], [-.0625, 0, .25])
    np.testing.assert_array_equal(result.ncon, [1, 0, 0])
    np.testing.assert_array_equal(result.contact_geom[0, 0], [0, 1])
    np.testing.assert_array_equal(result.contact_pos[0, 0], [0, 0, -.03125])
    np.testing.assert_array_equal(result.contact_frame[0, 0, 0], [0, 0, 1])


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sphere_features(reverse, dtype):
    model, data, _ = scene('sphere', 6, dtype, reverse=reverse)
    partner = int(reverse)
    data.geom_xpos[:, partner] = [[0, 0, .3125], [0, 0, -.3125], [.25, 0, 0], [.40625, 0, -.28125],
                                  [0, 0, .375], [0, 0, .5]]
    result = contact_assemble.run(model, data)
    root = np.sqrt(.5)
    normals = [[0, 0, -1], [0, 0, 1], [-.8, 0, -.6], [-root, 0, root]]
    gaps = [-.0625, -.0625, -.075, np.sqrt(2) / 32 - .125, 0, .125]
    np.testing.assert_array_equal(result.ncon, [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(result.contact_geom[:4, 0], np.tile([partner, 1 - partner], (4, 1)))
    np.testing.assert_allclose(result.cand_dist[:, 0], gaps, atol=16 * np.finfo(dtype).eps, rtol=0)
    np.testing.assert_allclose(result.contact_frame[:4, 0, 0], normals, atol=16 * np.finfo(dtype).eps, rtol=0)
    positions = data.geom_xpos[:4, partner] + (.125 + .5 * np.array(gaps[:4]))[:, None] * normals
    np.testing.assert_allclose(result.contact_pos[:4, 0], positions, atol=16 * np.finfo(dtype).eps, rtol=0)


@pytest.mark.parametrize('cone', [Cone(0, 1, 2), Cone(1, 0, 2), Cone(1, 1, np.inf), Cone(1, 1, 2, 0), Cone(2, 1, 2)])
def test_invalid_declarations(cone):
    model = loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="sphere" size="1"/>
        <body><freejoint/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>'''))
    with pytest.raises(ValueError):
        attach(model, [cone])
    with pytest.raises(ValueError, match='duplicate'):
        attach(model, [Cone(1, 1, 2)] * 2)
    assert 'cone_axis' not in model.arrays


def mesh_reference(kind, count, dtype, tip=False):
    from tests.support.mujoco_reference import mjref

    angles = (2 * np.arange(count) + 1) * np.pi / count
    ring = np.column_stack((.375 * np.cos(angles), .375 * np.sin(angles), np.full(count, -.25)))
    vertices = ' '.join(map(str, np.vstack((ring, [0, 0, .25])).ravel()))
    other = {'plane': 'type="plane" size="1 1 .1"', 'sphere': 'type="sphere" pos=".25 0 0" size=".125"',
             'capsule': 'type="capsule" size=".125 .25" pos=".25 0 0" quat="1 1 0 0"',
             'box': 'type="box" size="1 .75 .125" pos="0 0 -.125"', 'mesh': 'type="mesh" mesh="plate" pos="0 0 -.125"',
             'hfield': 'type="hfield" hfield="hill"'}[kind]
    pose = '' if kind in ('sphere', 'capsule') else 'pos=".15 .1 .3125" quat=".9238795325112867 0 .3826834323650898 0"'
    if tip:
        pose = 'pos="0 0 .1875" quat="0 1 0 0"'
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option ccd_tolerance="1e-12"><flag multiccd="disable"/></option>
        <asset><mesh name="cone" vertex="{vertices}"/><mesh name="plate" vertex="{PLATE}"/>
        <hfield name="hill" nrow="17" ncol="19" size="10 10 1 .5"/></asset><worldbody><geom {other}/>
        <body {pose}><freejoint/><geom type="mesh" mesh="cone"/></body></worldbody></mujoco>''')
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    mujoco.mj_collision(source, state)
    assert state.ncon
    return source, state


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_convergence(kind, dtype):
    model, data, _ = scene(kind, 1, dtype)
    curved = kind in ('sphere', 'capsule')
    exact = -.075 if curved else .3125 - .625 / np.sqrt(2)
    if not curved:
        data.geom_xpos[0, 1] = [.15, .1, .3125]
        cosine = np.sqrt(.5)
        data.geom_xmat[0, 1] = [[cosine, 0, cosine], [0, 1, 0], [-cosine, 0, cosine]]
    if kind == 'mesh':
        vertices = model.mesh_vert @ data.geom_xmat[0, 0].astype(np.float64).T + data.geom_xpos[0, 0]
        top = vertices[np.argsort(vertices[:, 2])[-3:]]
        outward = np.cross(top[1] - top[0], top[2] - top[0])
        outward *= np.sign(outward[2]) / np.linalg.norm(outward)
        cosine = outward @ data.geom_xmat[0, 1, :, 2].astype(np.float64)
        exact = outward @ (data.geom_xpos[0, 1] - top[0]) - .25 * cosine - .375 * np.sqrt(1 - cosine**2)
    result = contact_assemble.run(model, data)
    assert result.ncon.item() == 1
    implementation = abs(float(result.contact_dist[0, 0]) - exact)
    assert implementation <= 16 * np.finfo(dtype).eps * (1 + abs(exact))
    errors = []
    for count in (8, 32, 128):
        _, state = mesh_reference(kind, count, dtype)
        mesh = float(np.min(state.contact.dist))
        errors.append(mesh - exact)
        apothem = .375 * np.cos(np.pi / count)
        polygon = ((.125 - .25 * apothem) / np.hypot(.5, apothem) - .125 if curved
                   else .3125 - (.25 + apothem) / np.sqrt(2))
        assert abs(mesh - polygon) <= 16 * np.finfo(np.float32).eps * (1 + abs(polygon))
    assert 0 < errors[2] < errors[1] / 10 < errors[0] / 100


def match_tip(model, result, dtype, level):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    source, state = mesh_reference('plane', 16, dtype, tip=True)
    expected = mjref.contacts(source, state)
    replay = metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, expected)
    check = metrics.match_contacts(source, [expected], loader.get_data(model, result), 'contact_assemble',
                                   metrics.Tolerances.load().for_model('cone'), level, np.dtype(dtype).name,
                                   params=True, replay=[replay])
    assert check.count == 1
    assert all(item.ok for item in check.results), [item.line() for item in check.results if not item.ok]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tip_replay(dtype):
    model, data, _ = scene('plane', 1, dtype, axis=-3)
    match_tip(model, contact_assemble.run(model, data), dtype, np.dtype(dtype).name)


@pytest.mark.parametrize('count', [8, 12, 16, 20])
def test_same_polygon_selection(count):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    source, state = mesh_reference('plane', count, np.float64)
    model = loader.put_model(source)
    data = loader.make_data(model, 1)
    data.geom_xpos[:] = state.geom_xpos
    data.geom_xmat[:] = state.geom_xmat.reshape(-1, 3, 3)
    result = contact_assemble.run(model, data)
    expected = mjref.contacts(source, state)
    replay = metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, expected)
    check = metrics.match_contacts(source, [expected], loader.get_data(model, result), 'contact_assemble',
                                   metrics.Tolerances.load().for_model('cone'), 'float64', 'float64',
                                   params=True, pointwise=True, replay=[replay])
    assert check.count == state.ncon
    assert all(item.ok for item in check.results), [item.line() for item in check.results if not item.ok]
    positions = result.contact_pos[0, result.contact_cand[0] >= 0]
    np.testing.assert_allclose(positions, state.contact.pos, rtol=0, atol=16 * np.finfo(np.float64).eps)


def two_boxes(declared=True):
    """A plane and two upright boxes .1 x .1 x .2: geom 1 "declared", geom 2 "added".

    With ``declared`` the MJCF numeric neuron_sim_cones declares a cone on geom 1. The boxes touch only the
    plane (contype/conaffinity), so no pair joins two cone carriers.
    """
    custom = '<custom><numeric name="neuron_sim_cones" data="1 3"/></custom>' if declared else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}<worldbody>
        <geom name="floor" type="plane" size="2 2 .1" contype="1" conaffinity="2"/>
        <body pos="-.5 0 .3"><freejoint/><geom name="declared" type="box" size=".1 .1 .2" contype="2"
            conaffinity="1"/></body>
        <body pos=".5 0 .3"><freejoint/><geom name="added" type="box" size=".1 .1 .2" contype="2"
            conaffinity="1"/></body></worldbody></mujoco>''')


def _summary(pairs):
    """Comparable rows of a dispatch result: the ordinary families and, per cone pair, its fixed fields."""
    ordinary, rows = pairs
    return ordinary, [(pair.cone, pair.other, pair.kind, pair.sign, pair.slots) for pair in rows]


@pytest.mark.parametrize('path', ['attach', 'options'])
def test_declared_cones_survive_added_cones(path):
    """Cones added to a model join the cones its MJCF declares (contact.Options(cones=...) path included)."""
    from neuron_sim.contact.solver import _attach_cones

    model = loader.put_model(two_boxes())
    added = [Cone(2, .1, .4, -3)]
    result = attach(model, added) if path == 'attach' else _attach_cones(model, added)
    assert 'cone_axis' not in model.arrays
    np.testing.assert_array_equal(result.cone_axis, [0, 3, -3])
    np.testing.assert_array_equal(result.cone_size[1:], np.asarray([[.1, .4], [.1, .4]], model.dtype))
    ordinary, pairs = dispatch(result)
    assert not ordinary
    assert sorted((pair.cone.geom, pair.cone.axis, pair.other) for pair in pairs) == [(1, 3, 0), (2, -3, 0)]


def test_cone_on_a_declared_geom():
    """A different cone on a declared geom is refused; the same cone again is the declared one."""
    model = loader.put_model(two_boxes())
    for cone in (Cone(1, .1, .4, -3), Cone(1, .05, .4, 3), Cone(1, .1, .2, 3)):
        with pytest.raises(ValueError, match=r'cone geom 1 is already declared in the model \(numeric '
                                             r'neuron_sim_cones\)'):
            attach(model, [cone])
    with pytest.raises(ValueError, match='duplicate'):
        attach(model, [Cone(1, .1, .4, 3)] * 2)
    same = attach(model, [Cone(1, .1, .4, 3)])
    np.testing.assert_array_equal(same.cone_axis, [0, 3, 0])
    _, pairs = dispatch(same)
    assert [pair.cone.geom for pair in pairs] == [1]
    with pytest.raises(ValueError, match='duplicate'):
        attach(same, [Cone(1, .1, .4, 3)])


def test_declared_pairs_unchanged():
    """declared_pairs of a model that only declares its cone equals the same cone attached to the plain model."""
    declared = loader.put_model(two_boxes())
    expected = dispatch(attach(loader.put_model(two_boxes(declared=False)), [Cone(1, .1, .4, 3)]))
    assert _summary(declared_pairs(declared)) == _summary(expected)
    assert _summary(dispatch(declared)) == _summary(expected)
    assert 'cone_axis' not in declared.arrays
    assert declared_pairs(loader.put_model(two_boxes(declared=False))) == (None, ())


def wide_cone_over_fine_field(declared):
    """A flat cone (radius 1, height .2) tipped so only its +x base edge dips into a flat field of .05 m cells.

    With ``declared`` the cone comes from the MJCF numeric neuron_sim_cones on a box 1 x 1 x .1, otherwise
    it is attached to the same box. The box radius (1.42) is much larger than the cone's (1.005).
    """
    custom = '<custom><numeric name="neuron_sim_cones" data="1 3"/></custom>' if declared else ''
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}<asset>
        <hfield name="fine" nrow="81" ncol="81" size="2 2 .1 .1"/></asset><worldbody>
        <geom name="field" type="hfield" hfield="fine"/>
        <body><freejoint/><geom name="cone" type="box" size="1 1 .1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source) if declared else put_model(source, [Cone(1, 1., .2, 3)])
    data = loader.make_data(model, 1, np.float64)
    cosine, sine = np.cos(.1), np.sin(.1)
    data.geom_xmat[:] = np.eye(3)
    data.geom_xmat[0, 1] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    data.geom_xpos[0, 1] = [.3, .2, .19]
    return model, data


def test_declared_cone_finds_the_far_edge_on_a_fine_field():
    """The field search of a declared cone uses the cone's bound, like its window, not the box's larger one."""
    results = [contact_assemble.run(*wide_cone_over_fine_field(declared)) for declared in (True, False)]
    edge = .3 + np.cos(.1) - .1 * np.sin(.1)
    contacts = []
    for result in results:
        assert result.ncon.item() == 1
        slot = int(np.flatnonzero(result.contact_cand[0] >= 0)[0])
        assert result.contact_dist[0, slot] < 0
        assert abs(result.contact_pos[0, slot, 0] - edge) < .05
        contacts.append([getattr(result, name)[0, slot] for name in ('contact_dist', 'contact_pos', 'contact_frame')])
    for declared, attached in zip(*contacts, strict=True):
        np.testing.assert_allclose(declared, attached, rtol=0, atol=1e-12)
