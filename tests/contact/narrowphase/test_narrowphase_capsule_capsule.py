# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Compare fixed capsule slots and compacted contacts with MuJoCo C."""
# _PARALLEL_CAP from mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import static
from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import reference as numpy_ref
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import reference as segment
from tests.support import compiled

SEGMENT = static.BINDING.segment


def _fields(data):
    return {name: getattr(data, name) for name in static.BINDING.writes}


@pytest.mark.simulator
@pytest.mark.parametrize('angle,offset,count', [(0, (.1, 0, 0), 2), (90, (0, .1, 0), 1),
                                                (90, (.6, 0, .6), 1), (90, (0, 0, 0), 1)])
def test_pair(angle, offset, count):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="capsule" size=".1 .5"/>
        <body><freejoint/><geom type="capsule" size=".1 .5" euler="0 {angle} 0"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 2, np.float32)
    state = mujoco.MjData(source)
    state.qpos[:3] = offset
    mujoco.mj_kinematics(source, state)
    data.geom_xpos[:] = state.geom_xpos
    data.geom_xmat[:] = state.geom_xmat.reshape(-1, 3, 3)
    data.pair_hit[0] = True
    data.pair_hit[1] = False
    expected = numpy_ref.run(model, data)
    np.testing.assert_array_equal(expected.ncon, [count, 0])
    assert kernel.BINDING is numpy_ref.BINDING is static.BINDING
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, '*', _fields(actual), _fields(expected))


@pytest.mark.simulator
def test_empty_family():
    from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import kernel

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom size=".2"/>
        <body><freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32)
    for index, field in enumerate(_fields(data).values(), 1):
        field.fill(index)
    assert static.tables(model) is None
    result = kernel.build(model).simulate(data)
    for name, field in _fields(result).items():
        np.testing.assert_array_equal(field, getattr(data, name))


@pytest.mark.simulator
@pytest.mark.parametrize('half1,half2', [(1e-10, .5), (.5, 1e-10), (1e-10, 1e-10)])
def test_point_segments_preserve_other_family(half1, half2):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <geom type="capsule" size=".1 {half1}" margin="2"/>
        <body pos=".15 0 .2"><freejoint/><geom type="capsule" size=".1 {half2}"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(source)
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    data = loader.put_data(source, [state], model, np.float32)
    data.pair_hit[:] = True
    data.cand_dist[:] = -.025
    data.cand_pos[:] = 12
    data.cand_frame[:] = 13
    slots, *_, inactive = static.tables(model)
    assert inactive.item() > 1
    expected = numpy_ref.run(model, data)
    actual = kernel.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, '*', _fields(actual), _fields(expected))
    np.testing.assert_array_equal(actual.cand_dist[:, slots.stop - 1], inactive)
    other = np.ones(actual.cand_dist.shape[1], dtype=bool)
    other[slots] = False
    assert other.any()
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(actual, name)[:, other], getattr(data, name)[:, other])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 2)])
def test_arm(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, 'arm', nenv, group, 110)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'arm')


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, 'arm', group) > 0


@pytest.mark.simulator
def test_capacity_rejects_oversized_group():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    message = rf'ngeom=\d+, npair=\d+, G=4: \d+ bytes/partition exceeds {_conv.CAPACITY}'
    with pytest.raises(_conv.CapacityError, match=message):
        _testing.check_capacity(SEGMENT, 'arm', 4)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, 'arm') > 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_fields(tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, 'arm', 7, 110)
    slots, first, second, *_ = static.tables(model)
    data.geom_xpos[0, first[0]] = data.geom_xpos[0, second[0]]
    data.pair_hit[0] = True
    data.pair_hit[1::2] = True
    expected = numpy_ref.run(model, data)
    assert expected.cand_dist[0, slots.start] < 0 and expected.ncon[0] > 0
    built = kernel.build(model)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = _fields(expected)
    got = {key: value.reshape(128, *want[key].shape[1:])[:data.nenv]
           for key, value in zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, 'arm', got, want)
    _fields(built.simulate(data))


_PARALLEL_CAP = """
    <mujoco>
      <worldbody>
        <body>
          <joint type="free"/>
          <geom fromto="-0.5 0.1 0.25 0.5 0.1 0.25" size="0.1" type="capsule"/>
        </body>
        <body>
          <joint type="free"/>
          <geom fromto="-0.5 0.1 0.1 0.5 0.1 0.1" size="0.1" type="capsule"/>
        </body>
      </worldbody>
    </mujoco>
"""


def _inputs(xml, dtype, offsets=((0, 0, 0),)):
    mjm = mujoco.MjModel.from_xml_string(xml)
    sources = [mujoco.MjData(mjm) for _ in offsets]
    for source, offset in zip(sources, offsets, strict=True):
        source.qpos[-7:-4] += offset
    refs = testing.staged(mjm, sources, 'mj_kinematics', 'mj_collision')
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype))
    return model, data, refs


def _check(result, env, ref):
    assert result.ncon[env] == ref.ncon
    active = np.flatnonzero(result.contact_cand[env] >= 0)
    slots = active[np.argsort(result.contact_pos[env, active, 0])]
    order = np.argsort(ref.contact.pos[:, 0])
    want = dict(contact_dist=ref.contact.dist[order], contact_pos=ref.contact.pos[order],
                contact_frame=ref.contact.frame[order].reshape(-1, 3, 3))
    testing.assert_fields({name: getattr(result, name)[env, slots] for name in want}, want,
                          segment.BINDING.segment, dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_parallel_endpoints(dtype):
    model, data, (ref,) = _inputs(_PARALLEL_CAP, dtype)
    assert ref.ncon == 2
    result = segment.run(model, data)
    _check(result, 0, ref)
    expected = np.array([[-.5, .1, .175], [.5, .1, .175]])
    points = result.cand_pos[0]
    testing.assert_fields({'cand_pos': points[np.argsort(points[:, 0])]}, {'cand_pos': expected},
                          segment.BINDING.segment, dtype=dtype)


def _crossed(margin):
    return f'''<mujoco><default><geom type="capsule" size=".1 .5" margin="{margin}"/></default>
        <worldbody><geom/><body><freejoint/><geom fromto="-.5 0 0 .5 0 0"/></body></worldbody></mujoco>'''


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_crossed_end_to_end_and_separated(dtype):
    model, data, refs = _inputs(_crossed(0), dtype, [(0, .1, 0), (.6, 0, .6), (0, 2, 0), (0, -.15, 0)])
    result = segment.run(model, data)
    np.testing.assert_array_equal(result.ncon, [1, 1, 0, 1])
    for env, ref in enumerate(refs):
        _check(result, env, ref)
    np.testing.assert_array_equal(result.cand_dist[:, 1], 1)
    testing.assert_fields({'cand_dist': result.cand_dist[2, :1], 'cand_pos': result.cand_pos[2, :1]},
                          {'cand_dist': np.array([1.8]), 'cand_pos': np.array([[0., 1., 0.]])},
                          segment.BINDING.segment, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_large_margin_single_candidate(dtype):
    model, data, (ref,) = _inputs(_crossed(.98765432), dtype, [(0, 1, 0)])
    result = segment.run(model, data)
    assert ref.ncon == 1
    _check(result, 0, ref)
    assert result.cand_dist[0, 1] == dtype(2 * .98765432)
    np.testing.assert_array_equal(result.contact_cand, [[0, -1]])


@pytest.mark.parametrize('angle,count', [(.003, 2), (.01, 1), (179.997, 2)])
def test_near_parallel_cutoff(angle, count):
    xml = f'''<mujoco><worldbody><geom type="capsule" size=".1 .4"/><body><freejoint/>
        <geom type="capsule" size=".1 .5" euler="0 {angle} 0"/></body></worldbody></mujoco>'''
    model, data, (ref,) = _inputs(xml, np.float64, [(.15, 0, .2)])
    assert ref.ncon == count
    _check(segment.run(model, data), 0, ref)


@pytest.mark.parametrize('half1,half2', [(1e-10, .4), (.4, 1e-10), (1e-10, 1e-10)])
def test_point_segments(half1, half2):
    xml = f'''<mujoco><worldbody><geom type="capsule" size=".1 {half1}"/><body><freejoint/>
        <geom type="capsule" size=".1 {half2}"/></body></worldbody></mujoco>'''
    model, data, (ref,) = _inputs(xml, np.float64, [(.1, 0, .05)])
    assert ref.ncon == 1
    _check(segment.run(model, data), 0, ref)


def test_mixed_families():
    xml = '''<mujoco><worldbody><geom type="sphere" size=".1"/><geom type="capsule" size=".2 .4"/>
        <geom type="box" size=".1 .1 .1"/><body><freejoint/><geom type="capsule" size=".1 .3"/>
        <geom type="capsule" size=".1 .3" pos="0 1 0"/></body></worldbody></mujoco>'''
    model, data, _ = _inputs(xml, np.float64)
    families = make_contact_layout(model).families
    assert [(fam.name, fam.slots) for fam in families] == [
        ('sphere_capsule', slice(0, 2)), ('capsule_capsule', slice(2, 6)), ('capsule_convex', slice(6, 10))]
    data.pair_hit[:] = False
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        getattr(data, name).fill(37)
    cand = segment.candidates(model, data)
    for name, original in vars(data).items():
        actual = getattr(cand, name)
        if name in ('cand_dist', 'cand_pos', 'cand_frame'):
            np.testing.assert_array_equal(original, 37)
            np.testing.assert_array_equal(actual[:, :2], 37)
            np.testing.assert_array_equal(actual[:, 6:], 37)
        else:
            assert actual is original
    testing.assert_fields({'cand_dist': cand.cand_dist[:, 2:6]}, {'cand_dist': np.array([[-.3, -.3, .7, .7]])},
                          segment.BINDING.segment)
    assert segment.run(model, data).ncon.item() == 0


def test_absent_family():
    model, data, _ = _inputs('<mujoco><worldbody><body><freejoint/><geom size="1"/></body></worldbody></mujoco>',
                             np.float32)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data
