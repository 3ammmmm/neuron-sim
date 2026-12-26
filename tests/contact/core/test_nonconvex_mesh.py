"""Closed voxel boundaries with independent solid-volume and topology checks.

The contact sets are compared with independent cuboid-mesh C references for each solid and for the
empty channel, and the entire resident assembly is run, including compiled execution and source scatter.
"""

from itertools import product

import mujoco
import numpy as np
import pytest
ConvexHull = pytest.importorskip("scipy.spatial").ConvexHull

from neuron_sim.contact.core.nonconvex_mesh.host import load  # noqa: E402
from neuron_sim.contact.core.nonconvex_mesh.static import decompose  # noqa: E402
from neuron_sim.runtime import flags, launcher, loader  # noqa: E402
from neuron_sim.runtime.layout_contact import make_contact_layout  # noqa: E402
from tests.contact.narrowphase.test_ccd_executor_binding import _launch  # noqa: E402

SHAPES = {'groove': {(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (2, 1), (2, 2)},
          'angle': {(0, 0), (0, 1), (1, 0)}, 'split': {(0, 0), (2, 0)}}


def surface(shape):
    vertices, faces = {}, []
    cells = {(*point, 0) for point in SHAPES[shape]}
    axes = np.eye(3, dtype=int)
    for cell, axis, sign in product(sorted(cells), range(3), (-1, 1)):
        if tuple(cell + sign * axes[axis]) in cells:
            continue
        start = cell + max(sign, 0) * axes[axis]
        first, second = axes[(axis + sign) % 3], axes[(axis - sign) % 3]
        corners = [vertices.setdefault(tuple(point), len(vertices))
                   for point in (start, start + first, start + first + second, start + second)]
        faces.extend([corners[:3], [corners[0], *corners[2:]]])
    return np.array(list(vertices)), np.array(faces)


def text(array):
    return ' '.join(map(str, array.ravel()))


def scene(shape='groove', pose='', cap=-1, filters='', pair='', moving=False):
    vertices, faces = surface(shape)
    mesh = f'<geom name="solid" type="mesh" mesh="part" material="paint" friction=".8 .03 .01" {pose} {filters}/>'
    if moving:
        mesh = f'<body><freejoint/>{mesh}</body>'
    return f'''<mujoco><custom><numeric name="max_contact_points" data="{cap}"/></custom>
    <asset><material name="paint"/><mesh name="part" vertex="{text(vertices)}" face="{text(faces)}"/></asset>
    <worldbody>{mesh}<body><freejoint/><geom name="ball" type="sphere" size=".25"/></body></worldbody>
    <contact>{pair}</contact></mujoco>'''


@pytest.mark.parametrize('shape, count', [('groove', 3), ('angle', 2), ('split', 2)])
def test_parts(shape, count):
    vertices, faces = surface(shape)
    parts = decompose(vertices, faces)
    assert len(parts) == count
    assert sum(ConvexHull(part).volume for part in parts) == pytest.approx(len(SHAPES[shape]), abs=1e-10)
    for first, second in zip(parts, decompose(vertices, faces[::-1]), strict=True):
        np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match='max_parts'):
        load(scene(shape), max_parts=count - 1)


def test_invalid_surface():
    vertices, faces = surface('angle')
    with pytest.raises(ValueError, match='closed'):
        decompose(vertices, faces[:-1])
    with pytest.raises(ValueError, match='indices'):
        decompose(vertices, faces + 1)
    with pytest.raises(ValueError, match='max_vertices'):
        decompose(vertices, faces, max_vertices=7)


@pytest.mark.parametrize('moving', [False, True])
def test_load(tmp_path, moving):
    xml = scene(pose='pos="1 2 3" euler="0 0 90"', moving=moving)
    original = mujoco.MjModel.from_xml_string(xml)
    path = tmp_path / 'scene.xml'
    path.write_text(xml)
    expanded, model = load(path, meshes=['part'])
    np.testing.assert_array_equal(model.geom_source, [0, 0, 0, 1])
    np.testing.assert_array_equal(model.geom_bodyid, original.geom_bodyid[model.geom_source])
    np.testing.assert_array_equal(model.geom_matid, original.geom_matid[model.geom_source])
    np.testing.assert_array_equal(model.geom_friction, original.geom_friction[model.geom_source])
    np.testing.assert_allclose(expanded.body_mass, original.body_mass, rtol=1e-12)
    np.testing.assert_allclose(expanded.body_inertia, original.body_inertia, rtol=1e-12)
    assert not model.geom_source.flags.writeable
    assert make_contact_layout(model).npair == 3
    np.testing.assert_allclose(model.geom_pos[:3, 2], 3.5, atol=1e-12)


def test_filter_and_explicit_pair():
    filters = 'contype="0" conaffinity="0"'
    _, model = load(scene(filters=filters))
    assert not make_contact_layout(model).npair
    pair = '<pair geom1="solid" geom2="ball" condim="4" margin=".02"/>'
    _, model = load(scene(filters=filters, pair=pair))
    assert make_contact_layout(model).npair == 3
    np.testing.assert_array_equal(model.pair_dim, [4] * 3)
    np.testing.assert_array_equal(model.pair_margin, [.02] * 3)


def test_reject_source_self_pair():
    with pytest.raises(ValueError, match='self-pair'):
        load(scene(pair='<pair geom1="solid" geom2="solid"/>'))


def test_contact_sensor_on_a_split_mesh_geom():
    def with_sensor(sensor):
        return scene().replace('</mujoco>', f'<sensor>{sensor}</sensor></mujoco>')

    # by geom on a split mesh the sensor matches every piece through geom_source
    assert load(with_sensor('<contact name="touch" geom1="solid"/>'))[0].nsensor == 1
    assert load(with_sensor('<contact name="touch" geom1="ball" geom2="solid"/>'))[0].nsensor == 1
    # by body, or on a geom that is not split, the sensor sees every piece
    assert load(with_sensor('<contact name="touch" geom1="ball"/>'))[0].nsensor == 1
    assert load(with_sensor('<contact name="touch" body1="world"/>'))[0].nsensor == 1


def test_selection():
    spec = mujoco.MjSpec.from_string(scene('split'))
    with pytest.raises(ValueError, match='unknown'):
        load(spec, meshes='missing')
    assert load(spec)[0].ngeom == 3
    assert spec.compile().ngeom == 2


def test_decompose_failure_names_the_mesh():
    with pytest.raises(ValueError, match="mesh 'part' cannot be decomposed: 3 convex parts, max_parts=2") as caught:
        load(scene('groove'), max_parts=2)
    assert 'meshes' in str(caught.value) and '<entity>/<mesh>' in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


def test_seam_table_is_checked_at_load_and_kept():
    from neuron_sim.contact.core.nonconvex_mesh import host
    from neuron_sim.contact.core.nonconvex_mesh.static import contact_table, seam_counts

    _, model = load(scene('groove'))
    counts = seam_counts(model)
    total = sum(counts.values())
    assert total > 0 and all(0 in key for key in counts)
    table = contact_table(model)
    assert len(table[2]) == total
    assert contact_table(model) is table
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(host, 'SEAM_LIMIT', total - 1)
        with pytest.raises(ValueError, match=f"{total} cross-piece seam comparisons.*mesh 'part' is split into 3 "
                                             'pieces.*max_parts.*contype/conaffinity'):
            load(scene('groove'))


def check(shape, cap, source, model, data, result):
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics

    score(source, model, data, result, shape, cap)
    numpy_ref = launcher.run_segment(model, data, 'nonconvex_contacts', device='reference')
    got = loader.get_data(model, result)
    expected = loader.get_data(model, numpy_ref)
    for name in ('contact_cand', 'contact_geom', 'contact_dim', 'pair_hit', 'broadphase_geom',
                 'ncon', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(got[name], expected[name], err_msg=name)
    for fields in (got, expected):
        fields['contact_geom'] = model.geom_source[fields['contact_geom']]
    original = mujoco.MjModel.from_xml_string(scene(shape))
    refs = kernel_compare._reference_contacts(expected, data.nenv)
    checks = metrics.match_contacts(original, refs, got, KEY, metrics.Tolerances.load(), 'kernel', np.float32,
                                    pointwise=True, ref32=True).results
    failures = [item.line() for item in checks if not item.ok]
    assert not failures, '\n'.join(failures)


@pytest.mark.simulator
@pytest.mark.parametrize('shape,cap,count', [
    ('angle', 1, 1), ('split', -1, 7), ('groove', -1, 129), ('groove', 1, 8), ('groove', 0, 8)])
def test_nki(shape, cap, count):
    from tests.support import kernel_contract_checks as _testing

    source, model, data = batch(shape, count, np.float32, cap, POSE if cap == 1 else '')
    data.geom_xpos[:] = data.geom_xpos[::-1].copy()
    with _testing.simulator_only():
        result = launcher.run_segment(model, data, 'nonconvex_contacts', device='sim')
    check(shape, cap, source, model, data, result)


@pytest.mark.compiled
@pytest.mark.parametrize('shape,cap,count', [('groove', 1, 129), ('angle', -1, 7), ('split', -1, 1), ('groove', 0, 8)])
def test_trn2(shape, cap, count, tmp_path):
    from neuron_sim.contact.convex_ccd.nonconvex_contacts import kernel as nonconvex_contacts

    source, model, data = batch(shape, count, np.float32, cap, POSE)
    data.geom_xpos[:] = data.geom_xpos[::-1].copy()
    plan = nonconvex_contacts.build(model)
    calls = []
    result = plan.run(data, _launch('trn2', tmp_path, calls))
    assert calls == list(plan.steps) * ((count + 127) // 128)
    check(shape, cap, source, model, data, result)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_reordered_sources(device, tmp_path):
    from neuron_sim.contact.convex_ccd.nonconvex_contacts import kernel as nonconvex_contacts
    from tests.support import kernel_contract_checks as _testing

    other = '<geom name="other" type="mesh" mesh="part" pos="0 0 .1" priority="1" friction=".43 .04 .01"/>'
    source, model = load(scene('split', cap=1).replace('<body>', other + '<body>'))
    np.testing.assert_array_equal(model.geom_source, [0, 1, 0, 1, 2])
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    data = loader.make_data(model, 4, np.float32)
    data.geom_xpos[:] = state.geom_xpos
    data.geom_xmat[:] = state.geom_xmat.reshape(-1, 3, 3)
    data.geom_xpos[:, -1] = [[.5, .5, 1.18], [2.5, .5, -.1], [2.5, .5, 1.18], [.5, .5, -.1]]
    data.overflow_count[:] = 7
    data.flags[:] = 1
    if device == 'nki':
        with _testing.simulator_only():
            result = launcher.run_segment(model, data, 'nonconvex_contacts', device='sim')
    else:
        result = nonconvex_contacts.build(model).run(data, _launch('trn2', tmp_path, []))
    for output in (result, launcher.run_segment(model, data, 'nonconvex_contacts', device='reference')):
        np.testing.assert_array_equal(output.contact_cand[:, 0], [3, 0, 1, 2])
        # the step keeps piece ids: the ball (model geom 4) against a piece of source 1 or of source 0
        np.testing.assert_array_equal(output.contact_geom[:, 0, 0], 4)
        np.testing.assert_array_equal(model.geom_source[output.contact_geom[:, 0]],
                                      [[2, 1], [2, 0], [2, 1], [2, 0]])
        np.testing.assert_array_equal(output.contact_friction[:, 0, 0], np.float32([.43, 1., .43, 1.]))
        np.testing.assert_array_equal(output.ncon, 1)
        np.testing.assert_array_equal(output.flags, 1 | (1 << flags.bit('CONTACT_OVERFLOW')))
        np.testing.assert_array_equal(output.overflow_count[:, flags.counter_index('contact_overflow')], 8)


BOUNDS = {'groove': [(2, 3, 0, 3), (0, 2, 0, 1), (0, 1, 1, 3)],
          'angle': [(0, 2, 0, 1), (0, 1, 1, 2)], 'split': [(2, 3, 0, 1), (0, 1, 0, 1)]}
PROBES = np.array([[.5, 1., 1.15], [1.1, 1.15, .45], [1.5, 2., .5], [2.5, .5, 1.18],
                   [.5, .5, 1.15], [.5, 1.5, 1.2], [1.5, .5, 1.18], [1.18, 1.1, .38]])
POSE = 'pos=".25 -.5 1" euler="0 0 90"'
KEY = 'narrowphase_sphere_convex'


@pytest.fixture(autouse=True)
def harness():
    """Nothing to prepare: the MuJoCo comparison helpers are imported from tests.support.mujoco_reference."""


def reference(shape, pose):
    assets, geoms = [], []
    for index, bounds in enumerate(BOUNDS[shape]):
        corners = np.array(list(product(bounds[:2], bounds[2:], (0, 1))))
        assets.append(f'<mesh name="block{index}" vertex="{text(corners)}"/>')
        geoms.append(f'<geom type="mesh" mesh="block{index}" friction=".8 .03 .01" {pose}/>')
    return mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{''.join(assets)}</asset>
        <worldbody>{''.join(geoms)}<body><freejoint/><geom size=".25"/></body></worldbody></mujoco>''')


def batch(shape, count, dtype, cap=-1, pose=''):
    from tests.support.mujoco_reference import mjref

    expanded, model = load(scene(shape, pose, cap))
    model = model.cast(dtype)
    source = reference(shape, pose)
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    state = mujoco.MjData(expanded)
    mujoco.mj_forward(expanded, state)
    data = loader.make_data(model, count, dtype)
    data.geom_xpos[:] = state.geom_xpos
    data.geom_xmat[:] = state.geom_xmat.reshape(-1, 3, 3)
    probes = PROBES[np.arange(count) % len(PROBES)]
    if pose:
        probes = probes[:, [1, 0, 2]] * [-1, 1, 1] + [.25, -.5, 1]
    data.geom_xpos[:, -1] = probes
    return source, model, data


def score(source, model, data, result, shape, cap=-1):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    refs, replay, dropped = [], [], []
    seams = 0
    for point in data.geom_xpos[:, -1]:
        state.qpos[:3] = point
        mujoco.mj_forward(source, state)
        state.geom_xpos[:] = state.geom_xpos.astype(data.dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(data.dtype)
        mujoco.mj_collision(source, state)
        ref = mjref.contacts(source, state)
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(source, state.geom_xpos.copy(), state.geom_xmat.copy(), ref))
        indices = np.flatnonzero(ref['active'])
        if len(indices) == 2:
            first, second = indices
            witnesses = np.column_stack((ref['pos'], ref['frame'][:, :3], ref['dist']))
            if np.linalg.norm(witnesses[first] - witnesses[second]) < 1e-6:
                assert ref['geom'][first, 1] != ref['geom'][second, 1]
                indices = [min(indices, key=ref['geom'][:, 1].__getitem__)]
                seams += 1
        dropped.append(max(0, len(indices) - cap) if cap >= 0 else 0)
        if dropped[-1]:
            indices = sorted(indices, key=ref['dist'].__getitem__)[:cap]
        refs.append({key: value[indices] for key, value in ref.items()})
    assert seams == (0 if shape == 'split' else (data.nenv + len(PROBES) - 1) // len(PROBES))
    got = loader.get_data(model, result)
    np.testing.assert_array_equal(got['ncon'], [len(ref['dist']) for ref in refs])
    np.testing.assert_array_equal(got['overflow_count'][:, flags.counter_index('contact_overflow')], dropped)
    np.testing.assert_array_equal(got['flags'], (np.array(dropped) > 0) << flags.bit('CONTACT_OVERFLOW'))
    active = got['contact_cand'] >= 0
    np.testing.assert_array_equal(active.sum(axis=1), got['ncon'])
    # contact_geom keeps the model ids: the ball (last model geom) against a piece of the mesh
    np.testing.assert_array_equal(got['contact_geom'][active][:, 0], model.ngeom - 1)
    got['contact_geom'] = model.geom_source[got['contact_geom']]
    np.testing.assert_array_equal(got['contact_geom'][active], np.tile([1, 0], (active.sum(), 1)))
    child_pairs = np.column_stack((np.full(active.sum(), source.ngeom - 1), got['contact_cand'][active]))
    got['contact_geom'][active] = child_pairs
    checks = metrics.match_contacts(source, refs, got, KEY, metrics.Tolerances.load(), np.dtype(data.dtype).name,
                                    data.dtype, pointwise=True, replay=replay or None).results
    failures = [item.line() for item in checks if not item.ok]
    assert not failures, '\n'.join(failures)
    for env, ref in enumerate(refs):
        for index, pair in enumerate(ref['geom']):
            slot, = np.flatnonzero(got['contact_cand'][env] == pair[1])
            for field in ('dim', 'friction', 'solref', 'solreffriction', 'solimp', 'includemargin'):
                np.testing.assert_array_equal(got['contact_' + field][env, slot],
                                              ref[field][index].astype(got['contact_' + field].dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('cap,pose', [(-1, ''), (1, POSE)])
def test_contact_set(shape, cap, pose, dtype):
    source, model, data = batch(shape, 8, dtype, cap, pose)
    result = launcher.run_segment(model, data, 'nonconvex_contacts', device='reference')
    score(source, model, data, result, shape, cap)


def test_empty_channel_not_hull():
    original = mujoco.MjModel.from_xml_string(scene())
    state = mujoco.MjData(original)
    state.qpos[:3] = PROBES[2]
    mujoco.mj_forward(original, state)
    assert state.ncon == 1 and state.contact.dist[0] < 0
    _, model, data = batch('groove', 3, np.float64)
    result = launcher.run_segment(model, data, 'nonconvex_contacts', device='reference')
    assert result.ncon[2] == 0
