"""Compare raw signed gaps separately from MuJoCo's margin-filtered contacts, then the kernel with the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import reference as collision
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import reference as numpy_ref
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import static
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import compiled
from tests.support import fixtures as testing


def reference_scene(centers, dtype, margin=0, mesh=False, extra='', rotation='0 0 0'):
    asset = '<asset><mesh name="tet" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1"/></asset>' if mesh else ''
    geom = 'type="mesh" mesh="tet"' if mesh else 'type="box" size="1 1 1"'
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco>{asset}<worldbody>{extra}<geom {geom} euler="{rotation}" margin="{margin}"/>'
        '<body><freejoint/><geom size=".25"/></body></worldbody></mujoco>')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, len(centers))
    for source, center in zip(sources, centers, strict=True):
        source.qpos[:] = mjm.qpos0
        source.qpos[:3] = center
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    return model, loader.put_data(mjm, poses, model, dtype), testing.staged(mjm, poses, 'mj_collision')


def check_contacts(result, refs, segment):
    for env, ref in enumerate(refs):
        assert result.ncon[env] == ref.ncon
        count = ref.ncon
        want = dict(contact_dist=ref.contact.dist, contact_pos=ref.contact.pos,
                    contact_frame=ref.contact.frame.reshape(count, 3, 3), contact_geom=ref.contact.geom)
        active = result.contact_cand[env] >= 0
        testing.assert_fields({key: getattr(result, key)[env, active] for key in want}, want, segment,
                              dtype=result.dtype)


@pytest.mark.parametrize('margin,count', [(0, 0), (.05, 1)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_margin(margin, count, dtype):
    model, data, refs = reference_scene([[1.27, 0, 0]], dtype, margin)
    assert not data.pair_hit.any() and refs[0].ncon == count
    result = collision.candidates(model, data)
    testing.assert_fields(dict(contact_dist=result.cand_dist, contact_pos=result.cand_pos,
                               contact_frame=result.cand_frame),
                          dict(contact_dist=[[.02]], contact_pos=[[[1.01, 0., 0.]]],
                               contact_frame=np.diag([-1., 1., -1.])[None, None]),
                          'narrowphase_sphere_box', dtype=dtype)
    check_contacts(collision.run(model, data), refs, 'narrowphase_sphere_box')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('center', [[1.1, 0, .1], [1.1, 1.12, .3], [1.12, 1.1, -1.08], [.4, .8, -.3],
                                     [0., 0., 0.], [1., .2, .3]])
def test_box_features(center, dtype):
    model, data, refs = reference_scene([center], dtype)
    assert refs[0].ncon == 1
    check_contacts(collision.run(model, data), refs, 'narrowphase_sphere_box')


def test_rotated_box():
    model, data, refs = reference_scene([[1.5, .1, 0]], np.float64, rotation='0 0 45')
    assert refs[0].ncon == 1
    check_contacts(collision.run(model, data), refs, 'narrowphase_sphere_box')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tetrahedron(dtype):
    outward = np.array([1., 1., -1.]) / np.sqrt(3.)
    points = np.array([outward / np.sqrt(3.), [1, 0, 0], [1, 1, 1], outward / np.sqrt(3.)])
    normals = np.array([-outward, [-1, 0, 0], -np.ones(3) / np.sqrt(3.), -outward])
    heights = np.array([.11, .15, 2., -.12])
    centers = points - heights[:, None] * normals
    model, data, refs = reference_scene(centers, dtype, mesh=True)
    result = collision.candidates(model, data)
    testing.assert_fields(dict(contact_dist=result.cand_dist[:, 0], contact_pos=result.cand_pos[:, 0],
                               contact_frame=result.cand_frame[:, 0, 0]),
                          dict(contact_dist=heights - .25, contact_pos=(points + centers + .25 * normals) / 2,
                               contact_frame=normals), 'narrowphase_sphere_mesh', dtype=dtype)
    final = collision.run(model, data)
    np.testing.assert_array_equal(final.ncon, [ref.ncon for ref in refs])


def test_family_isolation():
    model, data, refs = reference_scene([[1.27, 0, 0], [3, 0, 0], [-1.1, 0, 0], [.9, 0, 0]], np.float64,
                                        extra='<geom type="plane" size="3 3 1" pos="0 0 -5"/>')
    family = next(f for f in make_contact_layout(model).families if f.name == 'sphere_convex')
    other = np.ones(data.cand_dist.shape[1], bool)
    other[family.slots] = False
    assert other.any() and not data.pair_hit.any()
    result = collision.candidates(model, data)
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(data, name)[:, other], getattr(result, name)[:, other])
    assert result.contact_pos is data.contact_pos and result.pair_hit is data.pair_hit
    testing.assert_fields(dict(contact_dist=result.cand_dist[:, family.slots]),
                          dict(contact_dist=[[.02], [1.75], [-.15], [-.35]]), 'narrowphase_sphere_box')
    final = collision.run(model, data)
    assert final.pair_hit is data.pair_hit
    check_contacts(final, refs, 'narrowphase_sphere_box')


def test_no_family():
    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="1"/></worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1)
    assert collision.candidates(model, data) is data
    assert collision.run(model, data) is data


SEGMENT = static.BINDING.segment
BOX = '<geom type="box" size="1 1 1"/>'
TETRA = '1 1 1  1 -1 -1  -1 1 -1  -1 -1 1'
SKEW = '-2 -1 2  1 3 -2  -2 -3 3  -2 0 -2'


def xml(vertices=None, margin=0, extra=''):
    asset = '' if vertices is None else f'<asset><mesh name="tet" vertex="{vertices}"/></asset>'
    geom = BOX if vertices is None else '<geom type="mesh" mesh="tet"/>'
    return (f'<mujoco>{asset}<worldbody>{extra}{geom}<body><freejoint/><geom size=".25" margin="{margin}"/>'
            '</body></worldbody></mujoco>')


def scene(centers, source_xml=None, **kwargs):
    source = mujoco.MjModel.from_xml_string(source_xml or xml(**kwargs))
    model = loader.put_model(source)
    states = []
    for center in centers:
        state = mujoco.MjData(source)
        state.qpos[:3] = center
        mujoco.mj_kinematics(source, state)
        states.append(state)
    return model, loader.put_data(source, states, model, np.float32)


def compare(actual, expected, names):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(SEGMENT, '*', {key: getattr(actual, key) for key in names},
                                  {key: getattr(expected, key) for key in names})


def simulate(model, data, group=1):
    from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.build(model, group).simulate(data)


@pytest.mark.simulator
@pytest.mark.parametrize('margin', [0, .05])
def test_raw_margin(margin):
    from tests.support import kernel_contract_checks as _testing

    model, data = scene([[1.27, 0., 0.]], margin=margin)
    result = simulate(model, data)
    compare(result, numpy_ref.candidates(model, data), ('cand_dist', 'cand_pos', 'cand_frame'))
    _testing.assert_kernel_fields(SEGMENT, '*', {'cand_dist': result.cand_dist},
                                  {'cand_dist': np.array([[.02]], np.float32)})


@pytest.mark.simulator
@pytest.mark.parametrize(('margin', 'count'), [(0, 0), (.05, 1)])
def test_compacted_margin(margin, count):
    model, data = scene([[1.27, 0., 0.]], margin=margin)
    assert not data.pair_hit.any()
    result = simulate(model, data)
    assert result.ncon.item() == count
    compare(result, numpy_ref.run(model, data), static.BINDING.writes)
    assert not result.pair_hit.any()


@pytest.mark.simulator
@pytest.mark.parametrize('vertices', [None, TETRA, SKEW])
def test_features(vertices):
    from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = scene([[1.1, .1, .2], [1.1, 1.12, .3], [1.12, 1.1, -1.08], [0, 0, 0], [-4, -1, 6]],
                        vertices=vertices, extra='<geom type="plane" size="2 2 .1" pos="0 0 -3"/>')
    assert kernel.BINDING is numpy_ref.BINDING is static.BINDING
    slot = static.tables(model)[0].slots.start
    others = np.arange(data.cand_dist.shape[1]) != slot
    assert others.any()
    for key, value in [('cand_dist', -.125), ('cand_pos', 17.), ('cand_frame', 23.)]:
        getattr(data, key)[:, others] = value
    data.pair_hit[1::2] = True
    result = simulate(model, data)
    compare(result, numpy_ref.run(model, data), static.BINDING.writes)
    if vertices == SKEW:
        nearest = np.array([-2., -2.6, 2.8])
        distance = np.linalg.norm(nearest - [-4, -1, 6])
        _testing.assert_kernel_fields(SEGMENT, '*', {'cand_dist': result.cand_dist[-1:, slot]},
                                      {'cand_dist': np.array([distance - .25], np.float32)})


@pytest.mark.simulator
@pytest.mark.parametrize(('size', 'group'), [(128, 1), (256, 4)])
def test_batches(tmp_path, size, group):
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / 'box.xml'
    path.write_text(xml())
    _testing.check_against_reference(SEGMENT, str(path), size, group, 113)


@pytest.mark.simulator
def test_padding(tmp_path):
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / 'tetra.xml'
    path.write_text(xml(SKEW))
    _testing.check_padding(SEGMENT, str(path))


@pytest.mark.simulator
def test_absent():
    source = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="2 2 .2"/>'
                                            '<body><freejoint/><geom size=".25"/></body></worldbody></mujoco>')
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32)
    for key in static.BINDING.writes:
        getattr(data, key).fill(7)
    compare(simulate(model, data), data, static.BINDING.writes)


MIXED = '''<mujoco><custom><numeric name="max_contact_points" data="1"/></custom><asset>
    <mesh name="oct" vertex="1 0 0 -1 0 0 0 1 0 0 -1 0 0 0 1 0 0 -1"/>
    <mesh name="bip" vertex="1 0 0 -1 1 0 -1 -1 0 0 0 1 0 0 -1"/></asset><worldbody>
    <geom type="mesh" mesh="oct"/><geom type="mesh" mesh="bip" pos=".05 .02 -.03" euler="0 0 30"/>
    <body><freejoint/><geom size=".25"/></body></worldbody></mujoco>'''


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('source_xml', 'group'), [(xml(margin=.05), 1), (xml(SKEW), 4), (MIXED, 4)],
                         ids=['box', 'skew', 'padded-hulls'])
def test_compiled(tmp_path, source_xml, group):
    from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = scene([[1.27, 0., 0.], [-4, -1, 6], [1.12, 1.1, -1.08], [.09, .07, .06]], source_xml)
    built = kernel.build(model, group)
    expected = numpy_ref.run(model, data)
    if source_xml == MIXED:
        assert expected.ncon[-1] == 1 and expected.overflow_count[-1].any()
        assert built.instructions['Tensor'] > 0
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    got = {key: val.reshape((128 * group, *getattr(expected, key).shape[1:]))[:data.nenv]
           for key, val in zip(built.output_names, outputs, strict=True)}
    want = {key: getattr(expected, key) for key in built.writes}
    _testing.assert_kernel_fields(SEGMENT, '*', got, want)
    simulate(model, data, group)
    [kernel.sbuf_bytes(model, size) for size in (1, 4)]
