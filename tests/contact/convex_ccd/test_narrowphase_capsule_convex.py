"""Capsule–box signed candidates, independently checked before and after compaction."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import reference as segment
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import static
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import reference as numpy_ref
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = static.BINDING.segment


def _scene(axis, margin=0, shifts=(0,), dtype=np.float64, extra='', mesh=False):
    asset = '''<asset><mesh name="cube" vertex="-.5 -.5 -.5  .5 -.5 -.5  -.5 .5 -.5  .5 .5 -.5
        -.5 -.5 .5  .5 -.5 .5  -.5 .5 .5  .5 .5 .5"/></asset>''' if mesh else ''
    shape = 'type="mesh" mesh="cube"' if mesh else 'type="box" size=".5 .5 .5"'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{asset}<worldbody>
        <geom {shape} margin="{margin}"/>{extra}
        <body><freejoint/><geom type="capsule" fromto="{axis}" size=".1"/></body>
        </worldbody></mujoco>''')
    sources = [mujoco.MjData(mjm) for _ in shifts]
    for source, shift in zip(sources, shifts, strict=True):
        source.qpos[2] += shift
    refs = testing.staged(mjm, sources, 'mj_kinematics', 'mj_collision')
    model, data = _inputs(mjm, refs, dtype)
    return model, data, refs


def _inputs(mjm, refs, dtype):
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype))
    return model, data


def _check(name, got, want):
    testing.assert_fields({name: got}, {name: want}, 'narrowphase_capsule_box', dtype=got.dtype)


def _check_records(result, prefix, slots, contact, mask):
    for field in ('dist', 'pos', 'frame'):
        want = getattr(contact, field)[mask]
        if field == 'frame':
            want = want.reshape(-1, 3, 3)
        _check('contact_' + field, getattr(result, prefix + '_' + field)[0, slots], want)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_primitives_two_records(dtype, monkeypatch):
    from tests.support.mujoco_reference.runner import contact_state

    mjm = testing.model('primitives')
    source = contact_state('primitives/primitives.xml', mjm, 0, 0, 'capsule_convex')
    refs = testing.staged(mjm, [source], 'mj_kinematics', 'mj_collision')
    contact = refs[0].contact
    mask = (contact.geom == (6, 9)).all(axis=-1)
    assert mask.sum() == 2
    model, data = _inputs(mjm, refs, dtype)
    ((pair, start, width),) = make_contact_layout(model).candidates[6, 9, int(contact.dim[mask][0])]
    assert width == 2
    data.pair_hit[:] = False
    data.pair_hit[:, pair] = True
    slots = np.arange(start, start + width)
    cand = segment.candidates(model, data)
    assert (cand.cand_dist[0, slots] < 0).sum() == 2
    _check_records(cand, 'cand', slots, contact, mask)
    result = segment.run(model, data)
    active = result.contact_cand[0] >= 0
    assert result.ncon.item() == 2
    np.testing.assert_array_equal(result.contact_cand[0, active], slots)
    _check_records(result, 'contact', active, contact, mask)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [.54, .64], ids=['penetrating', 'separated'])
def test_reference_large_margin_edge(dtype, offset):
    model, data, (ref,) = _scene(f'{offset} 0 {offset} 2 0 2', 1.25, dtype=dtype)
    assert ref.ncon == 1
    cand = segment.candidates(model, data)
    _check('contact_dist', cand.cand_dist[0, :1], ref.contact.dist)
    _check('contact_pos', cand.cand_pos[0, :1], ref.contact.pos)
    _check('contact_frame', cand.cand_frame[0, :1], ref.contact.frame.reshape(1, 3, 3))
    for result in (_contact_compact.compact(model, cand), segment.run(model, data)):
        assert result.ncon.item() == 1
        np.testing.assert_array_equal(result.contact_cand, [[0, -1]])
        _check_records(result, 'contact', [0], ref.contact, slice(None))
    assert cand.cand_dist[0, 1] == dtype(1.25)
    assert cand.pair_hit is data.pair_hit and data.pair_hit.all()


@pytest.mark.parametrize('height', [.56, .42, .75], ids=['face', 'deep-face', 'separated-face'])
def test_clipped_face(height):
    model, data, _ = _scene(f'-.4 0 {height} 1 0 {height}')
    result = segment.candidates(model, data)
    order = np.argsort(result.cand_pos[0, :, 0])
    depth = height - .6
    _check('contact_dist', result.cand_dist[0], np.full(2, depth))
    _check('contact_pos', result.cand_pos[0, order], [[-.4, 0., .5 + depth/2], [.5, 0., .5 + depth/2]])
    assert segment.run(model, data).ncon.item() == 2 * (depth < 0)


@pytest.mark.parametrize('axis', ['-.02 0 .72 1.02 0 .12', '.1 0 .55 .15 0 1.3'], ids=['deep-edge', 'shallow-end'])
def test_single_active_record(axis):
    model, data, (ref,) = _scene(axis)
    cand = segment.candidates(model, data)
    active = cand.cand_dist[0] < 0
    assert active.sum() == ref.ncon == 1
    _check_records(cand, 'cand', active, ref.contact, slice(None))


def test_four_environments():
    model, data, refs = _scene('-.2 0 .56 .2 0 .56', shifts=[0, .25, -.02, .5], dtype=np.float32)
    result = segment.run(model, data)
    assert [ref.ncon for ref in refs] == [2, 0, 2, 0]
    np.testing.assert_array_equal(result.ncon, [ref.ncon for ref in refs])
    for env in (0, 2):
        _check('contact_dist', result.contact_dist[env], refs[env].contact.dist)


@pytest.mark.parametrize('mesh_edge', [False, True], ids=['clipped-face', 'closest-edge'])
def test_mesh_signed_candidates(mesh_edge):
    axis = '.64 0 .64 2 0 2' if mesh_edge else '-.4 0 .75 1 0 .75'
    model, data, _ = _scene(axis, margin=1.25, mesh=True)
    cand = segment.candidates(model, data)
    if mesh_edge:
        depth = np.sqrt(2) * .14 - .1
        normal = np.array([-1., 0., -1.]) / np.sqrt(2)
        _check('contact_dist', cand.cand_dist[0], [depth, 1.25])
        _check('contact_pos', cand.cand_pos[0, 0], [.5, 0., .5] - .5 * depth * normal)
        _check('contact_frame', cand.cand_frame[0, 0, 0], normal)
    else:
        _check('contact_dist', cand.cand_dist[0], [.15, .15])
        order = cand.cand_pos[0, :, 0].argsort()
        _check('contact_pos', cand.cand_pos[0, order], [[-.4, 0., .575], [.5, 0., .575]])


def test_reference_pair_mask_and_other_slots():
    model, data, _ = _scene('.54 0 .54 2 0 2', extra='<geom type="plane" size="1 1 .1"/>')
    data.pair_hit[:] = False
    cand = segment.candidates(model, data)
    assert cand.cand_dist[0, 2] < 0 and segment.run(model, data).ncon.item() == 0
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(cand, name)[:, :2], getattr(data, name)[:, :2])


def test_reference_no_family():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 4)
    assert segment.candidates(model, data) is data and segment.run(model, data) is data


def _run(model, data, name='*'):
    from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        result = kernel.build(model).simulate(data)
    want = {key: getattr(expected, key) for key in kernel.BINDING.writes}
    _testing.assert_kernel_fields(SEGMENT, name, {key: getattr(result, key) for key in want}, want)
    return result


@pytest.mark.simulator
def test_kernel_primitives_two_records(monkeypatch):
    from tests.support.mujoco_reference.runner import contact_state

    source = testing.model('primitives')
    state = contact_state('primitives/primitives.xml', source, 0, 0, 'capsule_convex')
    refs = testing.staged(source, [state], 'mj_kinematics', 'mj_collision')
    contact = refs[0].contact
    geoms = (6, 9)
    mask = (contact.geom == geoms).all(axis=-1)
    assert mask.sum() == 2
    (condim,) = np.unique(contact.dim[mask])
    model, data = _inputs(source, refs, np.float32)
    ((pair, start, width),) = make_contact_layout(model).candidates[*geoms, condim]
    assert width == 2
    slots = [start, start + 1]
    data.pair_hit.fill(False)
    data.pair_hit[:, pair] = True
    result = _run(model, data, 'primitives')
    _check_records(result, 'cand', slots, contact, mask)
    active = result.contact_cand[0] >= 0
    assert result.ncon.item() == 2
    np.testing.assert_array_equal(result.contact_cand[0, active], slots)
    _check_records(result, 'contact', active, contact, mask)


@pytest.mark.simulator
@pytest.mark.parametrize('offset', [.54, .64], ids=['penetrating', 'separated'])
def test_kernel_large_margin_edge(offset):
    model, data, (ref,) = _scene(f'{offset} 0 {offset} 2 0 2', 1.25, dtype=np.float32)
    result = _run(model, data)
    assert result.ncon.item() == ref.ncon == 1
    assert result.cand_dist[0, 1] == 1.25
    np.testing.assert_array_equal(result.contact_cand, [[0, -1]])
    for prefix in ('cand', 'contact'):
        _check_records(result, prefix, [0], ref.contact, slice(None))


@pytest.mark.simulator
@pytest.mark.parametrize('pos,angle,axis,radius', [
    ('0 0 .54', 0, '-.4 0 0 1 0 0', .05), ('0 0 .4', 0, '-.4 0 0 1 0 0', .05),
    ('.5 0 .55', 30, '-.6 0 0 .6 0 0', .05), ('.5 0 .42', 30, '-.6 0 0 .6 0 0', .05),
    ('.58 0 .55', 30, '.6 0 .6 -.05 0 0', .1), ('.5 0 .52', 30, '-.6 0 .6 -.05 0 0', .1),
], ids=['face', 'deep-face', 'edge', 'deep-edge', 'tip-edge', 'tip-face'])
def test_mjx_box_features(pos, angle, axis, radius):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <body pos="{pos}" euler="0 {angle} 0"><freejoint/>
        <geom fromto="{axis}" size="{radius}" type="capsule"/></body>
        <body><freejoint/><geom size=".5 .5 .5" type="box"/></body></worldbody></mujoco>''')
    refs = testing.staged(source, [mujoco.MjData(source)], 'mj_kinematics', 'mj_collision')
    model, data = _inputs(source, refs, np.float32)
    result = _run(model, data)
    assert result.ncon.item() == refs[0].ncon > 0
    for prefix, mask in (('cand', result.cand_dist[0] < 0), ('contact', result.contact_cand[0] >= 0)):
        _check_records(result, prefix, mask, refs[0].contact, slice(None))


@pytest.mark.simulator
@pytest.mark.parametrize('axis,count', [('.64 0 .64 2 0 2', 1), ('-.4 0 .75 1 0 .75', 2), ('-.2 0 .56 .2 0 .56', 2)])
def test_mesh(axis, count):
    model, data, _ = _scene(axis, 1.25, mesh=True, dtype=np.float32)
    assert _run(model, data).ncon.item() == count


@pytest.mark.simulator
def test_mesh_mixed_facets():
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset>
        <mesh name="pyramid" vertex="-.5 -.5 0  .5 -.5 0  .5 .5 0  -.5 .5 0  0 0 .6"/></asset>
        <worldbody><geom type="mesh" mesh="pyramid"/><body><freejoint/>
        <geom type="capsule" size=".15 .55"/></body></worldbody></mujoco>''')
    rng = np.random.default_rng(13)
    states = []
    for _ in range(128):
        state = mujoco.MjData(source)
        state.qpos[:3] = rng.uniform(-.5, .5, 3)
        quat = rng.normal(size=4)
        state.qpos[3:7] = quat / np.linalg.norm(quat)
        states.append(state)
    model, data = _inputs(source, testing.staged(source, states, 'mj_kinematics'), np.float32)
    np.testing.assert_array_equal(np.unique(_run(model, data).ncon), [0, 1, 2])


@pytest.mark.simulator
def test_kernel_pair_mask_and_other_slots():
    model, data, _ = _scene('.54 0 .54 2 0 2', dtype=np.float32, extra='<geom type="plane" size="1 1 .1"/>')
    data.pair_hit.fill(False)
    for key in ('cand_dist', 'cand_pos', 'cand_frame'):
        getattr(data, key).fill(17.)
    result = _run(model, data)
    assert result.ncon.item() == 0 and result.cand_dist[0, 2] < 0
    for key in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(result, key)[:, :2], getattr(data, key)[:, :2])


@pytest.mark.simulator
def test_kernel_no_family():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, np.float32)
    data.flags.fill(5)
    _run(model, data)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['primitives', 'sensor'])
def test_binding_and_capacity(name):
    from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING
    for group in (1, 4):
        _testing.check_capacity(SEGMENT, name, group)
    model = loader.put_model(testing.model(name))
    with pytest.raises(_conv.CapacityError, match='212984'):
        kernel.build(model, 128)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['primitives', 'sensor'])
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 4)])
@pytest.mark.parametrize('name', ['primitives', 'sensor'])
def test_complete_writes(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, group, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name,group', [('primitives', 1), ('sensor', 1), ('primitives', 4), ('sensor', 4),
                                        ('mesh', 1)])
def test_compiled(name, group, tmp_path, monkeypatch):
    from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    if name == 'mesh':
        model, data, _ = _scene('.64 0 .64 2 0 2', 1.25, shifts=(0, -.4, .7), mesh=True, dtype=np.float32)
    else:
        from tests.support.mujoco_reference.runner import contact_state

        source = testing.model(name)
        states = [contact_state(f'{name}/{name}.xml', source, 0, index, 'capsule_convex') for index in range(7)]
        model, data = _inputs(source, testing.staged(source, states, 'mj_kinematics'), np.float32)
    built = kernel.build(model, group)
    expected = numpy_ref.run(model, data)
    assert expected.ncon.max() > 0
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = {key: getattr(expected, key) for key in built.writes}
    got = {key: value.reshape(128 * group, *want[key].shape[1:])[:data.nenv] for key, value in
           zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, name, got, want)
