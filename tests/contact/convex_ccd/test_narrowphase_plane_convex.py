# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: C contact-set comparisons.

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import reference as plane_convex
from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import static
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import reference as numpy_ref
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(euler='0 0 0', geom='type="box" size=".5 .5 .5"', asset='', margin=0, plane=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{asset}<worldbody>
        <geom type="plane" size="40 40 40" margin="{margin}" {plane}/>
        <body euler="{euler}"><freejoint/><geom {geom}/></body></worldbody></mujoco>''')


def assert_contacts(result, sources, kind, pair):
    active = (result.contact_cand >= 0) & (result.contact_geom == pair).all(axis=-1)
    matches = []
    for env, source in enumerate(sources):
        contact = source.contact
        reference = np.flatnonzero((contact.geom == pair).all(axis=1) & (contact.dist < contact.includemargin))
        actual = result.contact_pos[env, active[env]]
        assert len(actual) == len(reference)
        if len(actual):
            nearest = np.linalg.norm(actual[:, None] - contact.pos[reference], axis=-1).argmin(axis=-1)
            assert len(np.unique(nearest)) == len(actual)
            reference = reference[nearest]
        matches.append(reference)
    got, want = {}, {}
    for field in ('dist', 'pos', 'frame'):
        name = 'contact_' + field
        got[name] = getattr(result, name)[active]
        values = [getattr(source.contact, field)[rows] for source, rows in zip(sources, matches, strict=True)]
        want[name] = np.concatenate(values).reshape(got[name].shape)
    testing.assert_fields(got, want, 'narrowphase_plane_' + kind, dtype=result.dtype)


def check(mjm, heights, counts, dtype, kind='box'):
    sources = testing.states(mjm, len(heights))
    for source, height in zip(sources, heights, strict=True):
        source.qpos[:] = mjm.qpos0
        source.qpos[2] = height
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    expected = testing.staged(mjm, poses, 'mj_collision')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, poses, model, dtype)
    result = plane_convex.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    np.testing.assert_array_equal(result.ncon, counts)
    assert_contacts(result, expected, kind, (0, 1))
    return result


def test_box_plane(dtype):
    check(scene('45 0 0'), [.7], [2], dtype)


def test_flat_box_plane(dtype):
    check(scene(), [.45], [4], dtype)


def test_corner(dtype):
    check(scene('30 30 0'), [.78], [1], dtype)


def test_duplicate_corner_positions(dtype):
    mjm = scene('30 30 0')
    source = mujoco.MjData(mjm)
    source.qpos[2] = .78
    poses = testing.staged(mjm, [source], 'mj_kinematics')
    reference, = testing.staged(mjm, poses, 'mj_collision')
    assert reference.ncon == 1
    model = loader.put_model(mjm)
    result = plane_convex.candidates(model, loader.put_data(mjm, poses, model, dtype))
    assert np.count_nonzero(result.cand_dist == 1) == 3
    testing.assert_fields({'contact_pos': result.cand_pos[0]},
                          {'contact_pos': np.repeat(reference.contact.pos, 4, axis=0)},
                          'narrowphase_plane_box', dtype=dtype)


def test_deep_tilt(dtype):
    check(scene('10 0 0'), [.3], [4], dtype)


def test_four_environments(dtype):
    result = check(scene('45 0 0'), [1.5, .69, 2., .4], [0, 2, 0, 2], dtype)
    for env, height in ((0, 1.5), (2, 2.)):
        expected = height - np.sqrt(.5)
        testing.assert_fields({'contact_dist': result.cand_dist[env, :1]}, {'contact_dist': [expected]},
                              'narrowphase_plane_box', dtype=dtype)
        np.testing.assert_array_equal(result.cand_dist[env, 1:], 1)


def test_positive_margin(dtype):
    check(scene(margin=.05), [.52], [4], dtype)


def test_reference_tetrahedron(dtype):
    asset = '<asset><mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>'
    check(scene(geom='type="mesh" mesh="tetra"', asset=asset), [-.02, .3], [3, 0], dtype, 'mesh')


def test_polygonal_mesh(dtype):
    angles = np.arange(10) * np.pi / 5
    base = np.stack((1.3 * np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=-1)
    coords = ' '.join(map(str, base.ravel()))
    asset = f'<asset><mesh name="pyramid" vertex="{coords} 0 0 1"/></asset>'
    check(scene(geom='type="mesh" mesh="pyramid"', asset=asset), [-.02, .25], [4, 0], dtype, 'mesh')


def test_gap_is_not_active_margin(dtype):
    mjm = scene(geom='type="box" size=".5 .5 .5" gap=".1"')
    source = mujoco.MjData(mjm)
    source.qpos[2] = .55
    poses = testing.staged(mjm, [source], 'mj_kinematics')
    expected, = testing.staged(mjm, poses, 'mj_collision')
    assert expected.ncon == 4
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, poses, model, dtype)
    result = plane_convex.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    np.testing.assert_array_equal(result.ncon, [0])
    testing.assert_fields({'contact_dist': result.cand_dist[0]}, {'contact_dist': expected.contact.dist},
                          'narrowphase_plane_box', dtype=dtype)


def test_inclined_plane(dtype):
    check(scene(plane='euler="30 0 0" pos="0 .2 .1"'), [.6], [2], dtype)


def test_two_planes_share_mesh(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
        <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset><worldbody>
        <geom type="plane" size="3 3 .1"/><geom type="plane" size="3 3 .1" euler="0 90 0"/>
        <body><freejoint/><geom type="mesh" mesh="tetra"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 3)
    for source, position in zip(sources, [(-.2, 1, .5), (.6, 0, -.25), (-.1, 0, -.4)], strict=True):
        source.qpos[:3] = position
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    result = plane_convex.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    expected = testing.staged(mjm, poses, 'mj_collision')
    for plane in (0, 1):
        assert_contacts(result, expected, 'mesh', (plane, 2))


def test_rotated_mixed_hulls(dtype):
    mjm = testing.model('convex')
    model = loader.put_model(mjm)
    rng = np.random.default_rng(987)
    sources = testing.states(mjm, 129)
    for source in sources:
        for body, pose in enumerate(source.qpos.reshape(-1, 7)):
            pose[:3] = (3 * body, .1, rng.uniform(-.3, .2))
            rotation = rng.normal(size=4)
            pose[3:] = rotation / np.linalg.norm(rotation)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    result = plane_convex.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    expected = testing.staged(mjm, poses, 'mj_collision')
    for geom in range(1, mjm.ngeom):
        kind = 'box' if mjm.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX else 'mesh'
        assert_contacts(result, expected, kind, (0, geom))


def test_family_isolation(dtype):
    mjm = testing.model('boxstack')
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 4), 'mj_kinematics')
    data = loader.put_data(mjm, sources, model, dtype)
    data = data.replace(pair_hit=np.zeros_like(data.pair_hit), **{
        name: np.full_like(getattr(data, name), 19) for name in ('cand_dist', 'cand_pos', 'cand_frame')})
    result = plane_convex.candidates(model, data)
    family = next(fam for fam in make_contact_layout(model).families if fam.name == 'plane_convex')
    other = np.ones(data.cand_dist.shape[1], dtype=bool)
    other[family.slots] = False
    assert other.any()
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(data, name), 19)
        np.testing.assert_array_equal(getattr(result, name)[:, other], 19)
        assert not np.any(getattr(result, name)[:, ~other] == 19)
    assert result.contact_pos is data.contact_pos


def test_reference_empty_family(dtype):
    mjm = scene(geom='type="sphere" size=".5"')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1, dtype)
    assert plane_convex.candidates(model, data) is data
    assert plane_convex.run(model, data) is data


SEGMENT = 'narrowphase_plane_convex'
MODELS = ('boxstack', 'constraints', 'convex')
RAW = ('cand_dist', 'cand_pos', 'cand_frame')
READS = ('geom_xpos', 'geom_xmat', *RAW, 'pair_hit', 'flags', 'overflow_count')
WRITES = (*RAW, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
          'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction',
          'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count')


def _fields(data):
    return {name: getattr(data, name) for name in WRITES}


def _check(model, data, name='*', group=1):
    from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    want = _fields(numpy_ref.run(model, data))
    with _testing.simulator_only():
        actual = kernel.build(model, group).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, name, _fields(actual), want)
    return actual


def _pose(mjm, height):
    source = mujoco.MjData(mjm)
    source.qpos[2] = height
    poses = testing.staged(mjm, [source], 'mj_kinematics')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, poses, model, np.float32)
    return model, broadphase.run(model, data), testing.staged(mjm, poses, 'mj_collision')


@pytest.mark.simulator
def test_binding_and_pair_gate():
    from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is numpy_ref.BINDING is static.BINDING
    assert kernel.BINDING.reads == READS
    assert len(kernel.BINDING.writes) == 17 and set(kernel.BINDING.writes) == set(WRITES)
    model, data = _testing.fixture(SEGMENT, 'boxstack', 1, 2)
    data = broadphase.run(model, data)
    data.flags[:] = 3
    data.overflow_count[:] = 2**25 + 1
    first = _check(model, data, 'boxstack')
    second = _check(model, data.replace(pair_hit=np.zeros_like(data.pair_hit)), 'boxstack')
    assert first.ncon.item() == 2 and second.ncon.item() == 0
    for name in RAW:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


@pytest.mark.simulator
def test_fused_isolation():
    import nki.language as nl

    from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, 'boxstack', 1, 2)
    layout = make_contact_layout(model)
    family = next(item for item in layout.families if item.name == 'plane_convex')
    other = np.ones(layout.ncand, bool)
    other[family.slots] = False
    assert other.any()
    cx = _conv.Context(1)
    for name in dict.fromkeys((*READS, *WRITES)):
        array = getattr(data, name)
        rows = 1 if name in ('flags', 'overflow_count', 'ncon') else array.shape[1]
        cx.fields[name] = cx.temp(rows, array.size // rows, nl.float32 if array.dtype.kind == 'f' else nl.int32)
    kernel.emit(cx, model)
    protected = {tile.slot for key, tile in cx.fields.items() if key not in RAW}
    for _, dest, left, right in cx.ops:
        assert dest[0] not in protected
        assert all(ref[0] != cx.fields['pair_hit'].slot for ref in (left, right) if isinstance(ref, tuple))
    for name in RAW:
        rows = {row for _, dest, _, _ in cx.ops if dest[0] == cx.fields[name].slot for row in range(dest[1], dest[2])}
        assert rows == set(np.flatnonzero(~other))
        getattr(data, name)[:] = 19
    actual = _check(model, data, 'boxstack')
    for name in RAW:
        np.testing.assert_array_equal(getattr(actual, name)[:, other], 19)


@pytest.mark.simulator
@pytest.mark.parametrize('euler,height,count', [('10 0 0', .3, 4), ('30 30 0', .78, 1),
                                                ('45 0 0', .69, 2), ('0 0 0', .49, 4)])
def test_box_features(euler, height, count):
    model, data, refs = _pose(scene(euler), height)
    actual = _check(model, data)
    assert actual.ncon.item() == refs[0].ncon == count
    assert_contacts(actual, refs, 'box', (0, 1))
    if count == 1:
        assert np.count_nonzero(actual.cand_dist == 1) == 3
        np.testing.assert_allclose(actual.cand_pos[0], np.repeat(refs[0].contact.pos, 4, axis=0), atol=1e-6)


@pytest.mark.simulator
def test_kernel_tetrahedron():
    asset = '<asset><mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>'
    model, data, refs = _pose(scene(geom='type="mesh" mesh="tetra"', asset=asset), -.02)
    actual = _check(model, data)
    assert actual.ncon.item() == 3
    assert_contacts(actual, refs, 'mesh', (0, 1))


@pytest.mark.simulator
def test_padded_hulls():
    mjm = testing.model('convex')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 32)
    rng = np.random.default_rng(987)
    for source in sources:
        for body, pose in enumerate(source.qpos.reshape(-1, 7)):
            pose[:3] = (3 * body, .1, rng.uniform(-.3, .2))
            rotation = rng.normal(size=4)
            pose[3:] = rotation / np.linalg.norm(rotation)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, np.float32)
    actual = _check(model, broadphase.run(model, data), 'convex')
    refs = testing.staged(mjm, poses, 'mj_collision')
    hulls = make_convex(model.cast(np.float32))
    assert not hulls.padded.vert_mask.all()
    for geom in range(1, mjm.ngeom):
        kind = 'box' if mjm.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX else 'mesh'
        assert_contacts(actual, refs, kind, (0, geom))


@pytest.mark.simulator
def test_existing_diagnostics():
    model, data, _ = _pose(scene(asset='<custom><numeric name="max_contact_points" data="2"/></custom>'), .3)
    data.flags[:] = 3
    data.overflow_count[:] = 2**25 + 1
    actual = _check(model, data)
    assert actual.ncon.item() == 2
    assert actual.flags.item() == 3 | (1 << flags.bit('CONTACT_OVERFLOW'))
    assert actual.overflow_count[0, flags.counter_index('contact_overflow')] == 2**25 + 3


@pytest.mark.simulator
def test_kernel_empty_family():
    model, data, _ = _pose(scene(geom='type="sphere" size=".5"'), .1)
    for ordinal, value in enumerate(_fields(data).values(), 1):
        value[:] = ordinal
    actual = _check(model, data)
    for name, value in _fields(data).items():
        np.testing.assert_array_equal(getattr(actual, name), value)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_public_model(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 1, 2)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'boxstack')


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(128, 1), (256, 4)])
def test_batches(size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, 'convex', size, group, 11)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_capacity(name):
    from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        _testing.check_capacity(SEGMENT, name, group)
    model, _ = _testing.fixture(SEGMENT, name, 1, 2)
    with pytest.raises(_conv.CapacityError, match='bytes/partition exceeds'):
        kernel.build(model, 128)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_fields(name, tmp_path):
    from neuron_sim.contact.convex_ccd.narrowphase_plane_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 2)
    layout = make_contact_layout(model)
    family = next(item for item in layout.families if item.name == 'plane_convex')
    for plane, solid in layout.pair_geom[family.pairs]:
        normal = data.geom_xmat[-1, plane, :, 2]
        offset = data.geom_xpos[-1, solid] - data.geom_xpos[-1, plane]
        data.geom_xpos[-1, solid] -= (offset @ normal) * normal
    data = broadphase.run(model, data)
    data.flags[:] = 3
    data.overflow_count[:] = 2**25 + 1
    actual = _check(model, data, name)
    assert actual.ncon[-1] > 0
    built = kernel.build(model)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = _fields(numpy_ref.run(model, data))
    got = {key: array.reshape(128, *want[key].shape[1:])[:data.nenv]
           for key, array in zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, name, got, want)
