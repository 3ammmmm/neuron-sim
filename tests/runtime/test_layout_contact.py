# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: host layout and C exchange.
"""Static slot and contact exchange contracts, checked against MuJoCo."""

from dataclasses import fields

import mujoco
import numpy as np
import pytest

from neuron_sim.assets import asset
from neuron_sim.runtime import flags, layout, loader
from neuron_sim.runtime import layout_contact as collision
from neuron_sim.types import GeomType
from tests.support import fixtures as testing


def derived_arm():
    spec = mujoco.MjSpec.from_file(str(asset('arm/arm.xml')))
    spec.delete(spec.numeric('max_geom_pairs'))
    return spec.compile()


def test_arm_numeric():
    original = testing.model('arm')
    info = collision.make_contact_layout(loader.put_model(original))
    arm = derived_arm()
    assert arm.nnumeric == original.nnumeric - 1
    np.testing.assert_array_equal(arm.numeric('max_contact_points').data, [15])
    assert arm.nmesh == original.nmesh > 0
    assert arm.ntex == original.ntex > 0
    assert arm.nmat == original.nmat > 0
    for field in ('mesh_vert', 'mesh_face', 'geom_dataid', 'tex_data', 'mat_texid', 'mat_rgba', 'geom_matid'):
        np.testing.assert_array_equal(getattr(arm, field), getattr(original, field), err_msg=field)
    without_limit = collision.make_contact_layout(loader.put_model(arm))
    for field in fields(info):
        actual, expected = getattr(info, field.name), getattr(without_limit, field.name)
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, expected, err_msg=field.name, strict=True)
        else:
            assert actual == expected, field.name
    assert info.ncon_max == 15 < info.ncand


def _xml(world, extra=''):
    return mujoco.MjModel.from_xml_string(f'<mujoco>{extra}<worldbody>{world}</worldbody></mujoco>')


@pytest.mark.parametrize('nested,disable,expected', [(False, False, 0), (True, False, 0), (True, True, 1)])
def test_body_filter(nested, disable, expected):
    geom = '<geom size=".2"/>'
    other = f'<body pos="0 0 .1"><joint/>{geom}</body>' if nested else geom
    mjm = _xml(f'<body><freejoint/>{geom}{other}</body>')
    if disable:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    model = loader.put_model(mjm)
    data = mujoco.MjData(mjm)
    mujoco.mj_step(mjm, data)
    assert collision.make_contact_layout(model).npair == data.ncon == expected


@pytest.mark.parametrize('disabled', [False, True])
def test_condim(disabled):
    mjm = testing.model('constraints')
    if disabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    model = loader.put_model(mjm)
    info = collision.make_contact_layout(model)
    np.testing.assert_array_equal(info.contact_dim, [] if disabled else [1]*4 + [3]*28 + [4]*4 + [6]*4)
    if disabled:
        assert (info.npair, info.ncand, info.ncon_max) == (0, 0, 0)
        assert collision.families(model) == ()
    assert collision.make_contact_layout(model) is info
    for value in (info.pair_geom, info.pair_id, info.pair_family, info.pair_dim, info.contact_dim):
        assert not value.flags.writeable


def test_mesh_groups():
    model = loader.put_model(testing.model('convex'))
    info = collision.make_contact_layout(model)
    assert collision.families(model) == ('plane_convex', 'convex_convex')
    assert info.ncon_max == info.ncand == 40
    for index, fam in enumerate(info.families):
        np.testing.assert_array_equal(info.pair_family[fam.pairs], index)
        assert fam.slots == slice(4*fam.pairs.start, 4*fam.pairs.stop)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hfield_window(dtype):
    mjm = _xml('''<geom name="terrain" type="hfield" hfield="grid" margin=".125" gap=".125"/>
                  <body><freejoint/><geom name="small" size=".125"/>
                    <geom name="large" size=".25" margin=".125" gap=".125"/></body>''',
               '''<asset><hfield name="grid" nrow="11" ncol="21" size="5 5 1 .1"/></asset>
                  <contact><pair geom1="terrain" geom2="small" margin=".125" gap=".125"/></contact>''')
    info = collision.make_contact_layout(loader.put_model(mjm).cast(dtype))
    assert info.candidates[(0, 1, 3)] == ((0, 0, 12),)
    assert info.candidates[(0, 2, 3)] == ((1, 12, 24),)
    assert info.ncand == info.ncon_max == 36


_ROCK = ('<mesh name="rock" vertex=".15 .1 .08  -.12 .14 .06  -.16 -.09 .1  .11 -.15 .07  '
         '.13 .12 -.09  -.14 .1 -.08  -.1 -.13 -.1  .12 -.11 -.07"/>')
_SOLIDS = {'box': 'type="box" size=".18 .14 .1"', 'mesh': 'type="mesh" mesh="rock"'}


def _terrain(fields, kind='box', solid='', contact=''):
    """One world height field geom per (name, nrow, ncol) and one free body holding the solid."""
    assets = ''.join(f'<hfield name="{name}" nrow="{rows}" ncol="{cols}" size="1 .8 .2 .1"/>'
                     for name, rows, cols in fields)
    world = ''.join(f'<geom name="{name}" type="hfield" hfield="{name}"/>' for name, _, _ in fields)
    world += f'<body><freejoint/><geom name="solid" {_SOLIDS[kind]} {solid}/></body>'
    return _xml(world, f'<asset>{assets}{_ROCK}</asset>{contact}')


@pytest.mark.parametrize('kind', ['box', 'mesh'])
@pytest.mark.parametrize('rows,cols', [(2, 2), (2, 3), (3, 2), (9, 11)])
def test_hfield_convex_window(kind, rows, cols):
    mjm = _terrain([('land', rows, cols)], kind)
    model = loader.put_model(mjm)
    info = collision.make_contact_layout(model)
    hill, solid = mjm.geom('land').id, mjm.geom('solid').id
    assert collision.families(model) == ('hfield_convex',)
    window = collision.hfield_convex_window(model, hill, solid, -1)
    if 2 * (rows - 1) * (cols - 1) <= 4:
        assert window is None
        width = 4
    else:
        assert window == collision.hfield_window(model, hill, solid, -1)
        assert window[0] < rows - 1 and window[1] < cols - 1
        width = 2 * window[0] * window[1]
    assert info.candidates[(hill, solid, 3)] == ((0, 0, width),)
    assert info.families[0].slots == slice(0, width)
    assert info.ncand == info.ncon_max == width


def test_hfield_convex_mixed_fields():
    mjm = _terrain([('small', 2, 3), ('land', 9, 11)])
    model = loader.put_model(mjm)
    info = collision.make_contact_layout(model)
    small, land, solid = (mjm.geom(name).id for name in ('small', 'land', 'solid'))
    assert collision.hfield_convex_window(model, small, solid, -1) is None
    rows, cols = collision.hfield_convex_window(model, land, solid, -1)
    expected = ((small, 4), (land, 2 * rows * cols))
    family, = info.families
    assert family.name == 'hfield_convex' and family.pairs == slice(0, 2)
    cursor = 0
    for pair, (hill, width) in enumerate(expected):
        assert tuple(info.pair_geom[pair]) == (hill, solid)
        assert info.candidates[(hill, solid, 3)] == ((pair, cursor, width),)
        cursor += width
    assert family.slots == slice(0, cursor)
    assert info.ncand == cursor


def test_hfield_convex_explicit_pair():
    contact = '<contact><pair geom1="land" geom2="solid" margin="0" gap="0"/></contact>'
    mjm = _terrain([('land', 9, 11)], solid='margin=".3"', contact=contact)
    model = loader.put_model(mjm)
    info = collision.make_contact_layout(model)
    hill, solid = mjm.geom('land').id, mjm.geom('solid').id
    window = collision.hfield_convex_window(model, hill, solid, 0)
    assert window == collision.hfield_window(model, hill, solid, 0)
    assert window != collision.hfield_convex_window(model, hill, solid, -1)
    assert info.npair == 1 and info.pair_id[0] == 0
    assert info.candidates[(hill, solid, 3)] == ((0, 0, 2 * window[0] * window[1]),)


@pytest.mark.parametrize('declared', [False, True], ids=['attached', 'declared'])
def test_hfield_convex_cone_carrier(declared):
    """A box carrying an analytic cone keeps the fixed four slots on a large field; a plain box gets a window."""
    from neuron_sim.contact.core.cone_geometry.host import Cone, attach

    world = ('<geom name="land" type="hfield" hfield="land"/>'
             '<body><freejoint/><geom name="cone" type="box" size=".1 .1 .2"/></body>'
             '<body><freejoint/><geom name="plain" type="box" size=".1 .1 .2" pos=".5 0 0"/></body>')
    assets = '<asset><hfield name="land" nrow="9" ncol="11" size="1 .8 .2 .1"/></asset>'
    probe = _xml(world, assets)
    hill, cone, plain = (probe.geom(name).id for name in ('land', 'cone', 'plain'))
    if declared:
        custom = f'<custom><numeric name="neuron_sim_cones" data="{cone} 3"/></custom>'
        model = loader.put_model(_xml(world, custom + assets))
    else:
        model = attach(loader.put_model(probe), [Cone(cone, .1, .4, 3)])
    assert collision.hfield_convex_window(model, hill, cone, -1) is None
    window = collision.hfield_convex_window(model, hill, plain, -1)
    assert window == collision.hfield_window(model, hill, plain, -1)
    info = collision.make_contact_layout(model)
    assert info.candidates[(hill, cone, 3)][0][2] == 4
    assert info.candidates[(hill, plain, 3)][0][2] == 2 * window[0] * window[1]


def test_all_family_slices():
    widths = {'plane': (1, 2, 1, 4, 4, 4), 'hfield': (2, 2, 0, 0, 4, 4),
              'sphere': (1, 1, 1, 1, 1, 1), 'capsule': (2, 1, 2, 2, 2),
              'ellipsoid': (1, 1, 0, 0), 'cylinder': (4, 0, 0), 'box': (8, 4), 'mesh': (4,)}
    types = tuple(widths)
    assets = ('<asset><hfield name="hf" size="1 1 1 .1" nrow="2" ncol="2"/>'
              '<mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>')

    def geom(kind, suffix):
        asset = {'mesh': 'mesh="tet"', 'hfield': 'hfield="hf"'}.get(kind, '')
        return f'<geom name="{kind}{suffix}" type="{kind}" size=".2 .2 .2" contype="0" conaffinity="0" {asset}/>'

    expected, pairs = {}, []
    for left, counts in widths.items():
        for right, width in zip(types[-len(counts):], counts, strict=True):
            if width:
                pairs.append(f'<pair geom1="{right}2" geom2="{left}1"/>')
                family = f'{left}_{right}'
                if family != 'box_box':
                    family = family.replace('box', 'convex').replace('mesh', 'convex')
                expected[(left, right)] = family, width
    world = ''.join(geom(kind, 1) for kind in types)
    world += '<body><freejoint/>' + ''.join(geom(kind, 2) for kind in types[2:]) + '</body>'
    mjm = _xml(world, assets + '<contact>' + ''.join(pairs) + '</contact>')
    model = loader.put_model(mjm)
    info = collision.make_contact_layout(model)
    assert mjm.npair == info.npair == 27
    assert len(collision.families(model)) == 22
    assert sorted(info.pair_id) == list(range(27))
    start = stop = 0
    for index, family in enumerate(info.families):
        assert (family.pairs.start, family.slots.start) == (start, stop)
        for row in range(family.pairs.start, family.pairs.stop):
            pair = tuple(GeomType(value).name.lower() for value in mjm.geom_type[info.pair_geom[row]])
            name, width = expected.pop(pair)
            assert family.name == name and info.pair_family[row] == index
            start += 1
            stop += width
        assert (family.pairs.stop, family.slots.stop) == (start, stop)
    assert not expected and (start, stop) == (info.npair, info.ncand)


@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'convex', 'constraints'])
def test_step_coverage(name):
    mjm = testing.model(name)
    info = collision.make_contact_layout(loader.put_model(mjm))
    pairs = {tuple(sorted(pair)) for pair in info.pair_geom}
    data = mujoco.MjData(mjm)
    seen = set()
    for _ in range(200):
        mujoco.mj_step(mjm, data)
        seen.update(tuple(sorted(pair)) for pair in data.contact.geom)
    assert seen and seen <= pairs


@pytest.mark.parametrize('left,right', [('hfield', 'hfield'), ('hfield', 'ellipsoid'), ('hfield', 'cylinder'),
                                      ('ellipsoid', 'box'), ('ellipsoid', 'mesh'), ('cylinder', 'box'),
                                      ('cylinder', 'mesh'), ('sphere', 'sdf')])
def test_unsupported(left, right):
    mjm = _xml('<geom name="anchor" size=".2"/><body><freejoint/><geom name="moving" size=".2"/></body>')
    mjm.geom_type[:] = [GeomType[left.upper()], GeomType[right.upper()]]
    with pytest.raises(collision.UnsupportedPairError) as error:
        loader.put_model(mjm)
    for text in ('anchor', 'moving', left, right, 'no contact routine', 'contype', 'exclude'):
        assert text in str(error.value)
    mjm.geom_contype[:] = 0
    assert collision.make_contact_layout(loader.put_model(mjm)).npair == 0


def test_unsupported_pair_error_is_an_unsupported_model_error():
    """UnsupportedPairError is an ns.errors.UnsupportedModelError, and a Sim raises it unchanged."""
    import pickle

    from neuron_sim.errors import Error, UnsupportedModelError
    from neuron_sim.runtime.layout_contact import UnsupportedPairError
    from neuron_sim.sim import Sim

    assert UnsupportedPairError is collision.UnsupportedPairError
    assert issubclass(UnsupportedPairError, UnsupportedModelError)
    assert issubclass(UnsupportedPairError, Error) and issubclass(UnsupportedPairError, NotImplementedError)
    assert UnsupportedPairError.__module__ == 'neuron_sim.runtime.layout_contact'
    assert UnsupportedPairError.__qualname__ == 'UnsupportedPairError'
    assert not hasattr(collision, 'NoSuchName')
    mjm = _xml('<geom name="anchor" size=".2"/><body><freejoint/><geom name="moving" size=".2"/></body>')
    mjm.geom_type[:] = [GeomType.CYLINDER, GeomType.BOX]
    with pytest.raises(UnsupportedPairError) as error:
        Sim(mjm)
    assert type(error.value) is UnsupportedPairError
    assert str(error.value).startswith("no contact routine for 'anchor' (cylinder) and 'moving' (box)")
    copy = pickle.loads(pickle.dumps(error.value))
    assert type(copy) is UnsupportedPairError and copy.args == error.value.args


def test_explicit_exclude_and_priority():
    world = ('<geom name="floor" type="plane" size="1 1 .1" condim="6"/>'
             '<body name="a"><freejoint/><geom name="a" size=".1" priority="1" condim="1"/></body>'
             '<body name="b"><freejoint/><geom name="b" size=".1"/></body>')
    for pair in ('', '<pair geom1="b" geom2="a" condim="4"/>'):
        mjm = _xml(world, '<contact><exclude body1="a" body2="b"/>' + pair + '</contact>')
        info = collision.make_contact_layout(loader.put_model(mjm))
        actual = {tuple(sorted(geom)): (idx, dim) for geom, idx, dim in
                  zip(info.pair_geom, info.pair_id, info.pair_dim, strict=True)}
        assert actual == {(0, 1): (-1, 1), (0, 2): (-1, 6), **({(1, 2): (0, 4)} if pair else {})}
        assert np.all(mjm.geom_type[info.pair_geom[:, 0]] <= mjm.geom_type[info.pair_geom[:, 1]])


def test_weld_and_directional_masks():
    mjm = _xml('<geom size=".2" contype="0" conaffinity="2"/>'
               '<body><freejoint/><geom size=".2" contype="2" conaffinity="4"/>'
               '<body><geom size=".1" contype="4" conaffinity="2"/></body></body>')
    info = collision.make_contact_layout(loader.put_model(mjm))
    np.testing.assert_array_equal(info.pair_geom, [[0, 1]])


def test_full_four_point_exchange():
    mjm = _xml('<geom type="plane" size="2 2 .1"/>'
               '<body pos="0 0 .08"><freejoint/><geom type="box" size=".1 .1 .1"/></body>')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 4
    output = loader.put_data(mjm, [source], model)
    assert output.ncon[0] == output.contact_dist.shape[1] == 4
    assert sorted(output.contact_cand[0]) == list(range(4))
    for row, pos in enumerate(source.contact.pos):
        slots = np.flatnonzero((output.contact_pos[0] == pos).all(axis=1))
        assert len(slots) == 1
        cand = output.contact_cand[0, slots[0]]
        np.testing.assert_array_equal(output.cand_pos[0, cand], pos)
        np.testing.assert_array_equal(output.cand_frame[0, cand], source.contact.frame[row].reshape(3, 3))


def test_box_manifold_cannot_borrow_another_pairs_slots():
    mjm = _xml('<geom type="box" size="1 1 .1"/><geom pos="20 0 0" size=".2"/>'
               '<body pos="0 0 .19" euler="0 0 45"><freejoint/><geom type="box" size="1 1 .1"/></body>')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 8
    mapping = collision.slot_of_contact(mjm, source, model)
    keep = np.argsort(source.contact.dist, kind='stable')[:8]
    np.testing.assert_array_equal(np.flatnonzero(mapping >= 0), sorted(keep))
    output = loader.put_data(mjm, [source], model)
    assert output.ncon[0] == 8 < output.contact_dist.shape[1]
    cand = output.contact_cand[0, mapping[keep]]
    assert len(set(cand)) == 8 and min(cand) >= 0
    np.testing.assert_array_equal(output.cand_pos[0, cand], source.contact.pos[keep])


def _spheres(cap=None):
    world = '<geom type="plane" size="2 2 .1"/>' + ''.join(
        f'<body pos="{index} 0 {height}"><freejoint/><geom size=".1"/></body>'
        for index, height in enumerate((.08, .05, .09)))
    extra = '<custom><numeric name="other" data="37 19"/>' + (
        '' if cap is None else f'<numeric name="max_contact_points" data="{cap}"/>') + '</custom>'
    return _xml(world, extra)


@pytest.mark.parametrize('cap', [0, 1, 2, -1])
def test_overflow(cap):
    mjm = _spheres(cap)
    model = loader.put_model(mjm)
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    info = collision.make_contact_layout(model)
    assert info.ncon_max == (6 if cap < 0 else cap)
    keep = np.argsort(data.contact.dist)[:None if cap < 0 else cap]
    mapping = collision.slot_of_contact(mjm, data, model)
    np.testing.assert_array_equal(np.flatnonzero(mapping >= 0), sorted(keep))
    np.testing.assert_array_equal(sorted(mapping[keep]), np.arange(len(keep)))
    result = loader.put_data(mjm, [data], model)
    np.testing.assert_array_equal(result.contact_dist[0, mapping[keep]], data.contact.dist[keep])
    assert result.ncon[0] == len(keep)
    assert not flags.any_bad(result)
    assert flags.bit('CONTACT_OVERFLOW') == 8
    assert flags.counters(result.overflow_count)['contact_overflow'][0] == 0


def test_cap_per_dim_and_gap():
    mjm = _spheres(1)
    mjm.geom_priority[1:] = 1
    mjm.geom_condim[1:] = [1, 4, 6]
    mjm.geom_gap[1] = .1
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    source.qpos[2] = .13
    mujoco.mj_forward(mjm, source)
    output = loader.put_data(mjm, [source], model)
    np.testing.assert_array_equal(output.contact_dim[0], [1, 4, 6])
    assert source.ncon == 3
    np.testing.assert_array_equal(output.contact_dist < output.contact_includemargin, [[False, True, True]])
    assert output.ncon[0] == 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exchange(dtype):
    from tests.support.mujoco_reference import metrics, mjref

    mjm = _spheres()
    model = loader.put_model(mjm)
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    sources[1].qpos[2] += .3
    for source in sources:
        mujoco.mj_forward(mjm, source)
    info = collision.make_contact_layout(model)
    fresh = loader.make_data(model, 2, dtype)
    assert np.all(fresh.pair_hit) and np.all(fresh.broadphase_geom == -1)
    for spec in collision.FIELDS:
        array = getattr(fresh, spec.name)
        assert layout.tile_shape(spec, model, 5) == (128, 5, *array.shape[1:])
        assert layout.bytes_per_partition(spec, model, 1) == array[0].size * 4
        assert spec.get is None
    assert collision.sbuf_bytes(model) == 4*(13*info.ncand + 3*info.npair + 33*info.ncon_max)
    for shift in (0, .5):
        sources[0].qpos[2] += shift
        mujoco.mj_forward(mjm, sources[0])
        got = loader.get_data(model, loader.put_data(mjm, sources, model, dtype))
        expected = [mjref.contacts(mjm, source) for source in sources]
        precision = np.dtype(dtype).name
        match = metrics.match_contacts(mjm, expected, got, 'contact_assemble', metrics.Tolerances.load(),
                                       precision, precision, params=True)
        assert all(result.ok for result in match.results), [r.line() for r in match.results if not r.ok]
        for env, (source, paired) in enumerate(zip(sources, match.slot_to_mj, strict=True)):
            assert len(paired) == source.ncon == got['ncon'][env]
            used = np.zeros(info.ncon_max, bool)
            hit = np.zeros(info.npair, bool)
            for slot, row in paired.items():
                used[slot] = True
                for field in mjref.CONTACT_FIELDS:
                    value = got['contact_' + field][env, slot]
                    reference = expected[env][field][row].reshape(value.shape).astype(value.dtype)
                    np.testing.assert_array_equal(value, reference)
                cand = got['contact_cand'][env, slot]
                assert cand >= 0
                for field in ('dist', 'pos', 'frame'):
                    np.testing.assert_array_equal(got['cand_' + field][env, cand], got['contact_' + field][env, slot])
                hit |= (info.pair_geom == source.contact.geom[row]).all(axis=1)
            np.testing.assert_array_equal(got['pair_hit'][env], hit)
            np.testing.assert_array_equal(got['broadphase_geom'][env], np.where(hit[:, None], info.pair_geom, -1))
            assert np.all(got['contact_cand'][env, ~used] == -1)
            assert np.all(got['contact_dist'][env, ~used] == collision.CONTACT_INACTIVE_DIST)
