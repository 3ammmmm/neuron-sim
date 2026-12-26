# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0).
# Changes: C snapshots, batched readout; inline worlds for NKI.
"""CONTACT readout on staged inline worlds and against independent MuJoCo forward passes.
"""

import itertools
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.loader import make_data, put_data, put_model
from neuron_sim.sensors.contact.sensor_contact import reference as sensor_contact
from neuron_sim.sensors.contact.sensor_contact import reference as numpy_ref
from neuron_sim.sensors.contact.sensor_contact.static import BINDING
from tests.support import compiled
from tests.support.fixtures import assert_fields

SEGMENT = BINDING.segment
PLANE = '<geom name="plane" type="plane" size="10 10 .001"/>'
FIELDS = 'found force torque dist pos normal tangent'
GEOMETRIES = {
    'sphere': 'type="sphere" size=".1"', 'margin': 'type="sphere" size=".05" margin=".045"',
    'capsule': 'type="capsule" size=".1 .1" euler="0 89 89"',
    'box': 'type="box" size=".1 .1 .1" euler=".05 .075 .1"',
}
WORLD = PLANE + '''
    <site name="zone" type="box" size=".08 .15 .03" pos=".1 0 0" euler="0 0 15"/>
    <body name="parent" pos="0 0 .09"><freejoint/><geom size=".01" pos="0 0 1"/>
      <body name="child"><geom size=".1" pos="-.1 0 0" condim="6"/>
      <geom size=".1" pos=".1 0 0" condim="6"/></body></body>'''
SENSORS = f'''
    <contact num="1" data="found pos"/>
    <contact site="zone" num="2" data="found dist pos" reduce="mindist"/>
    <contact body1="child" num="2" data="{FIELDS} linvel angvel" reduce="maxforce"/>
    <contact subtree1="parent" geom2="plane" data="{FIELDS}" reduce="netforce"/>'''


def _xml(world, sensors, options=''):
    return f'<mujoco>{options}<worldbody>{world}</worldbody><sensor><clock/>{sensors}</sensor></mujoco>'


def _geometry_xml(geom):
    world = PLANE + f'''
        <body pos="0 0 .08"><geom name="geom1" {geom}/><joint type="slide" axis="0 0 1"/></body>
        <body pos="0 0 1"><geom name="sphere2" size=".1"/><joint type="slide" axis="0 0 1"/></body>'''
    sensors = '''<contact geom1="plane" geom2="geom1" data="found normal" reduce="mindist"/>
        <contact geom1="plane" geom2="geom1" num="5" data="dist pos" reduce="mindist"/>
        <contact geom1="geom1" geom2="plane" num="2" data="force normal" reduce="maxforce"/>'''
    return _xml(world, sensors)


@pytest.fixture(params=('mixed', *GEOMETRIES))
def inline(tmp_path, request):
    path = tmp_path / f'{request.param}.xml'
    path.write_text(_xml(WORLD, SENSORS) if request.param == 'mixed' else _geometry_xml(GEOMETRIES[request.param]))
    return str(path)


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 4), (129, 1)])
def test_against_reference(inline, monkeypatch, nenv, group):
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    compare = _testing.assert_kernel_fields

    def compare_contact(segment, model, got, want):
        assert segment == SEGMENT
        assert np.any(want['sensordata'][:, 1] > 0)
        compare('sensor_acc', model, got, want)

    monkeypatch.setattr(_testing, 'assert_kernel_fields', compare_contact)
    _testing.check_against_reference(SEGMENT, inline, nenv, group, 108)


@pytest.mark.simulator
def test_padding(inline):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, inline)


@pytest.mark.simulator
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(inline, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, inline, group) > 0


@pytest.mark.compiled
def test_compiles(inline):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, inline) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('group', (1, 4))
def test_compiled(inline, tmp_path, group):
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing

    helper = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, inline, 7, 108)
    data.sensordata[:, 1:] = -73
    expected = numpy_ref.run(model, data).sensordata
    leaf = kernel.build(model, group)
    artifacts = tmp_path / 'compiled'
    artifacts.mkdir()
    neff, output = helper.compile_trn2(leaf.function, *next(leaf.batches(data)), artifacts_dir=str(artifacts),
                                       simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    actual = output.reshape(128 * group, -1)[:data.nenv]
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})


def _run(xml, positions, group=1):
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(xml)
    states = []
    for position in positions:
        state = mujoco.MjData(source)
        state.qpos[:] = position
        mujoco.mj_forward(source, state)
        states.append(state)
    model = loader.put_model(source)
    data = loader.put_data(source, states, model, np.float32)
    data.sensordata[:] = -73
    expected = numpy_ref.run(model, data).sensordata
    with _testing.simulator_only():
        actual = kernel.build(model, group).simulate(data).sensordata
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})
    np.testing.assert_array_equal(data.sensordata, -73)
    np.testing.assert_array_equal(actual[:, 0], -73)
    return actual[:, 1:]


@pytest.mark.simulator
@pytest.mark.parametrize('cone', ('elliptic', 'pyramidal'))
def test_empty_overflow_and_site(cone):
    positions = [[offset, 0, height, 1, 0, 0, 0] for offset, height in ((0, .09), (.4, .08), (0, 2))]
    result = _run(_xml(WORLD, SENSORS, f'<option cone="{cone}"/>'), positions, 4)
    np.testing.assert_array_equal(result[:, 0], [2, 2, 0])
    np.testing.assert_array_equal(result[:, 4], [1, 0, 0])
    assert not result[2].any()


@pytest.mark.simulator
def test_stable_ties_and_gap():
    world = PLANE + ''.join(f'<body pos="{offset} 0 .11"><freejoint/><geom size=".1" gap=".02"/></body>'
                            for offset in (-1, 0, 1))
    sensors = ''.join(f'<contact num="2" data="found pos" reduce="{mode}"/>'
                      for mode in ('none', 'mindist', 'maxforce'))
    positions = [[value for offset in (-1, 0, 1) for value in (offset, 0, .11, 1, 0, 0, 0)]]
    result = _run(_xml(world, sensors), positions).reshape(3, 2, 4)
    np.testing.assert_array_equal(result[:, :, 0], 3)
    np.testing.assert_array_equal(result[:, :, 1], [[-1, 0]] * 3)


@pytest.mark.simulator
def test_zero_slots():
    assert not _run(_xml('', f'<contact num="4" data="{FIELDS}"/>'), [[]]).any()


@pytest.mark.simulator
@pytest.mark.parametrize('shape', ('sphere', 'capsule', 'cylinder', 'ellipsoid', 'mesh'))
def test_site_volume(shape):
    asset = '<asset><mesh name="h" vertex="-.2 -.2 -.2 .2 -.2 -.2 0 .2 -.2 0 0 .2"/></asset>'
    attributes = 'mesh="h"' if shape == 'mesh' else 'size=".1 .1 .1"'
    world = PLANE + f'''<site name="s" type="{shape}" {attributes}/>
        <body><freejoint/><geom size=".1"/></body>'''
    xml = _xml(world, '<contact site="s"/>', asset)
    result = _run(xml, [[offset, 0, .09, 1, 0, 0, 0] for offset in (0, .5)])
    np.testing.assert_array_equal(result[:, 0], [1, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('geom', GEOMETRIES.values())
def test_geometry_and_subsets(geom):
    result = _run(_geometry_xml(geom), [[.01, 0], [.92, -.91]])
    assert result[0, 0] > 0 and not result[1].any()


@pytest.mark.simulator
def test_reordered_candidates_and_swapped_geometry():
    from neuron_sim.sensors.contact.sensor_contact import kernel

    world = PLANE + '''<body><freejoint/><geom name="left" pos="-.2 0 0" size=".1"/>
        <geom name="right" pos=".2 0 0" size=".1"/></body>'''
    sensors = '<contact geom1="left" data="found pos normal"/>'
    source = mujoco.MjModel.from_xml_string(_xml(world, sensors))
    model = loader.put_model(source)
    data = loader.make_data(model, 3, np.float32)
    data.contact_cand[:] = [[0, 1], [1, 0], [-1, -1]]
    data.contact_geom[:] = [[[0, 1], [0, 2]], [[2, 0], [1, 0]], [[-1, -1], [-1, -1]]]
    data.contact_pos[:, :, 0] = [4, 9]
    data.contact_frame[:, :, 0, 2] = 1
    data.sensordata[:] = -73
    result = kernel.build(model, 4).simulate(data).sensordata
    np.testing.assert_array_equal(result, numpy_ref.run(model, data).sensordata)
    np.testing.assert_array_equal(result[:, 2], [4, 9, 0])
    np.testing.assert_array_equal(result[:, -1], [-1, 1, 0])


@pytest.mark.simulator
def test_distinct_rankings_and_moment_arm():
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing

    spheres = ''.join(f'<geom pos="{offset} 0 0" size=".1"/>' for offset in (0, 1, 4, 8))
    world = PLANE + f'<body><freejoint/>{spheres}</body>'
    sensors = ''.join(f'<contact num="2" data="pos" reduce="{mode}"/>'
                      for mode in ('none', 'mindist', 'maxforce'))
    sensors += '<contact data="found force torque pos" reduce="netforce"/>'
    xml = _xml(world, sensors, '<default><geom condim="1"/></default>')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 1, np.float32)
    data.contact_cand[:] = [0, 1, 2, -1]
    data.contact_geom[:] = [[0, 1], [0, 2], [0, 3], [-1, -1]]
    data.contact_dist[:] = [0, -1, -2, -10]
    data.contact_pos[:, :, 0] = [0, 1, 4, 8]
    data.contact_frame[:] = np.eye(3)
    data.contact_frame[:, 1] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    data.efc_active[:] = True
    data.efc_force[:] = [1, 2, 1, 100]
    result = kernel.build(model).simulate(data).sensordata[0, 1:]
    np.testing.assert_array_equal(result[:18:3], [0, 1, 4, 1, 1, 0])
    expected = np.array([3, 2, 2, 0, 0, 0, -1, 1.5, 0, 0], dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': result[18:]}, {'sensordata': expected})


REFERENCE_PLANE = '<geom name="plane" type="plane" size="10 10 .001"/>'


def _check(world, sensors, states, dtype=np.float64, options=''):
    source = mujoco.MjModel.from_xml_string(f'''
        <mujoco>{options}<worldbody>{world}</worldbody>
        <sensor><clock/>{sensors}</sensor></mujoco>''')
    snapshots = []
    for position, velocity in states:
        state = mujoco.MjData(source)
        if position is not None:
            state.qpos[:] = position
        if velocity is not None:
            state.qvel[:] = velocity
        mujoco.mj_forward(source, state)
        snapshots.append(state)
    model = put_model(source)
    data = put_data(source, snapshots, model, dtype)
    sentinel = np.full_like(data.sensordata, -73)
    data = data.replace(sensordata=sentinel)
    expected = np.stack([state.sensordata for state in snapshots])
    expected[:, 0] = -73
    result = sensor_contact.run(model, data)
    np.testing.assert_array_equal(data.sensordata, -73)
    assert_fields({'sensordata': result.sensordata}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
    return expected[:, 1:]


@pytest.mark.parametrize('geom', [
    'type="sphere" size=".1"', 'type="sphere" size=".05" margin=".045"',
    'type="capsule" size=".1 .1" euler="0 89 89"', 'type="box" size=".1 .1 .1" euler=".05 .075 .1"',
])
@pytest.mark.parametrize('reduce', ['mindist', 'maxforce'])
def test_sensor_contact(geom, reduce):
    world = REFERENCE_PLANE + f'''
        <body><geom name="geom1" {geom}/><joint type="slide" axis="0 0 1"/></body>
        <body><geom name="sphere2" size=".1"/><joint type="slide" axis="0 0 1"/></body>'''
    matches = ('', 'geom1="plane"', 'geom1="geom1"', 'geom1="sphere2"', 'geom2="plane"',
               'geom2="geom1"', 'geom2="sphere2"', 'geom1="plane" geom2="geom1"',
               'geom1="geom1" geom2="plane"', 'geom1="plane" geom2="sphere2"', 'geom1="geom1" geom2="sphere2"')
    subsets = [' '.join(part) for count in range(8) for part in itertools.combinations(FIELDS.split(), count)]
    sensors = ''.join(f'<contact {match} num="{num}" data="{fields}" reduce="{reduce}"/>'
                      for num, fields, match in itertools.product((1, 2, 4, 5), subsets, matches))
    assert _check(world, sensors, [([.09, 1], None)]).any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sensor_contact_velocity(dtype):
    world = REFERENCE_PLANE + '''
        <body pos="0 0 .09"><freejoint/><geom name="sphere1" size=".1"/></body>
        <body pos=".02 0 .27"><freejoint/><geom name="sphere2" size=".1"/></body>'''
    matches = ('', 'geom1="plane"', 'geom1="sphere1"', 'geom1="sphere1" geom2="sphere2"',
               'geom1="sphere2" geom2="sphere1"')
    fields = ('linvel', 'angvel', 'found linvel angvel', 'dist linvel')
    sensors = ''.join(f'<contact {match} num="2" data="{data}" reduce="{reduce}"/>'
                      for match, data, reduce in itertools.product(matches, fields, ('mindist', 'maxforce')))
    velocity = [.3, -.2, .1, .5, -.4, .7, -.1, .4, -.3, -.6, .2, .8]
    assert _check(world, sensors, [(None, velocity)], dtype).any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_batch_site_subtree_and_netforce(dtype, cone):
    world = REFERENCE_PLANE + '''
        <site name="zone" type="box" size=".08 .15 .03" pos=".1 0 0" euler="0 0 15"/>
        <body name="parent"><freejoint/><geom size=".01" pos="0 0 1"/>
          <body name="child"><geom size=".1" pos="-.1 0 0" condim="6"/>
          <geom size=".1" pos=".1 0 0" condim="6"/></body></body>'''
    sensors = ''.join(f'<contact {match} {reduce} data="{FIELDS}"/>'
                      for match in ('site="zone"', 'body1="parent"', 'body2="child"', 'subtree1="parent"',
                                    'subtree1="parent" geom2="plane"', '')
                      for reduce in ('num="3"', 'reduce="netforce"', 'num="1" reduce="mindist"'))
    states = [([offset, 0, height, 1, 0, 0, 0], [.1, -.2, .3, .2, .4, -.6])
              for offset, height in ((0, .09), (.4, .08), (0, 2))]
    expected = _check(world, sensors, states, dtype, f'<option cone="{cone}"/>')
    assert expected[0, 0] == 1 and expected[1, 0] == 0
    assert not expected[2].any()


def test_no_contact_slots():
    assert not _check('', f'<contact num="4" data="{FIELDS}"/>', [(None, None)]).any()


def test_gap_contacts_and_stable_ties():
    world = REFERENCE_PLANE + ''.join(f'''<body pos="{offset} 0 .11"><freejoint/>
        <geom size=".1" gap=".02"/></body>''' for offset in (-1, 0, 1))
    sensors = ''.join(f'<contact num="2" data="{FIELDS}" reduce="{reduce}"/>'
                      for reduce in ('mindist', 'maxforce', 'netforce'))
    expected = _check(world, sensors, [(None, None)], np.float32)
    assert expected[0, 0] == 3 and expected[0, 8] == -1


@pytest.mark.parametrize('shape', ['sphere', 'capsule', 'cylinder', 'ellipsoid', 'mesh'])
def test_reference_site_volume(shape):
    asset = '<asset><mesh name="h" vertex="-.2 -.2 -.2 .2 -.2 -.2 0 .2 -.2 0 0 .2"/></asset>'
    attributes = 'mesh="h"' if shape == 'mesh' else 'size=".1 .1 .1"'
    world = REFERENCE_PLANE + f'''<site name="s" type="{shape}" {attributes}/>
        <body><freejoint/><geom size=".1"/></body>'''
    states = [([offset, 0, .09, 1, 0, 0, 0], None) for offset in (0, .5)]
    expected = _check(world, '<contact site="s"/>', states, options=asset)
    np.testing.assert_array_equal(expected[:, 0], [1, 0])


def test_empty_batch_and_disabled():
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{REFERENCE_PLANE}
        <body><freejoint/><geom size=".1"/></body></worldbody><sensor><contact/></sensor></mujoco>''')
    model = put_model(source)
    assert sensor_contact.run(model, make_data(model, 0)).sensordata.shape == (0, 1)
    source.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
    disabled = put_model(source)
    data = make_data(disabled, 1)
    assert sensor_contact.run(disabled, data) is data


def _contacts(mjm, model, sources, data):
    from tests.support.mujoco_reference.kernel_compare import metrics, mjref

    refs = [mjref.contacts(mjm, source) for source in sources]
    replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, ref)
              for source, ref in zip(sources, refs, strict=True)] if data.dtype == np.float32 else None
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype,
                                   params=True, replay=replay)
    assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
    assert match.count == sum(source.ncon for source in sources)
