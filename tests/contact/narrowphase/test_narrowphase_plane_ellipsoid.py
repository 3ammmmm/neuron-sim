# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: staged C and analytic checks.
"""Plane–ellipsoid candidates and their compacted contacts: the kernel against the reference, then the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import static
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import reference as numpy_ref
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import reference as segment
from tests.support import compiled

SEGMENT = static.BINDING.segment


@pytest.mark.simulator
def test_binding():
    from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 4), (128, 1), (129, 1), (256, 1)])
def test_fields(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, 'primitives', nenv, group, 72)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'primitives')


@pytest.mark.simulator
@pytest.mark.parametrize(('size', 'angle', 'height', 'radius'), [('.1 .1 .1', 20, .03, .1),
                                                                ('.15 .03 .05', 90, .03, .15),
                                                                ('.15 .03 .05', 0, .3, .05)])
def test_support(size, angle, height, radius):
    from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 {height}" euler="0 {angle} 0"><freejoint/><geom type="ellipsoid" size="{size}"/>
        <geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    model = loader.put_model(source)
    data = loader.put_data(source, [state], model, np.float32)
    data.pair_hit.fill(True)
    data.cand_dist.fill(12)
    data.cand_pos.fill(13)
    data.cand_frame.fill(14)
    actual = kernel.build(model).simulate(data)
    slot = static.tables(model)[0]
    others = np.ones(data.cand_dist.shape[1], bool)
    others[slot] = False
    assert others.any()
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(actual, name)[:, others], getattr(data, name)[:, others])
    distance = height - radius
    expected = {'cand_dist': [[distance]], 'cand_pos': [[[0., 0., distance / 2]]],
                'cand_frame': [[[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]]]}
    _testing.assert_kernel_fields(SEGMENT, 'primitives', {key: getattr(actual, key)[:, slot] for key in expected},
                                  {key: np.asarray(value, np.float32) for key, value in expected.items()})
    assert actual.ncon.item() == int(distance < 0)


@pytest.mark.simulator
def test_kernel_absent_family():
    from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32)
    data.contact_dist.fill(123)
    data.ncon.fill(1)
    actual = kernel.build(model).simulate(data)
    for name in static.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(data, name))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, 'primitives', group) > 0
    model, _ = _testing.fixture(SEGMENT, 'primitives', 1, 1)
    with pytest.raises(_conv.CapacityError, match='npair=.*212984'):
        kernel.build(model, 100000)


@pytest.mark.compiled
def test_compile():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, 'primitives') > 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_fields(tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(SEGMENT, 'primitives', 7, 58)
    _, _, ellipsoids, _ = static.tables(model)
    data.geom_xpos[::2, ellipsoids, 2] = 0.
    data.pair_hit[::2] = True
    expected = numpy_ref.run(model, data)
    assert np.all(expected.ncon[::2] > 0)
    built = kernel.build(model)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size
    want = {name: getattr(expected, name) for name in built.writes}
    got = {name: output.reshape((128, *want[name].shape[1:]))[:data.nenv] for name, output in
           zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, 'primitives', got, want)
    built.simulate(data)


def _model(size='.15 .03 .05', angle='45 0 0', plane='', extra=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom type="plane" size="0 0 .05" {plane}/>
        <body pos="0 0 .03" euler="{angle}"><freejoint/>
          <geom type="ellipsoid" size="{size}"/>{extra}
        </body></worldbody></mujoco>''')


def _inputs(mjm, sources, dtype):
    model = loader.put_model(mjm)
    refs = testing.staged(mjm, sources, 'mj_kinematics', 'mj_collision')
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype),
    )
    return model, data, refs


def _compare(result, prefix, dist, pos, frame):
    names = ('dist', 'pos', 'frame')
    got = {'contact_' + name: getattr(result, prefix + name) for name in names}
    want = dict(zip(got, (dist, pos, frame), strict=True))
    testing.assert_fields(got, want, segment.BINDING.segment, dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 4])
def test_plane_ellipsoid(dtype, nenv):
    mjm = _model() if nenv == 1 else _model(plane='euler="50 20 0" pos=".02 -.01 .01"')
    sources = [mujoco.MjData(mjm)] if nenv == 1 else testing.states(mjm, nenv, seed=19)
    model, data, refs = _inputs(mjm, sources, dtype)
    assert all(ref.ncon == 1 and ref.contact.dist[0] < 0 for ref in refs)
    result = segment.run(model, data)
    np.testing.assert_array_equal(result.ncon, np.ones(nenv))
    np.testing.assert_array_equal(result.contact_geom, np.stack([ref.contact.geom for ref in refs]))
    _compare(result, 'contact_', np.stack([ref.contact.dist for ref in refs]),
             np.stack([ref.contact.pos for ref in refs]),
             np.stack([ref.contact.frame.reshape(1, 3, 3) for ref in refs]))


@pytest.mark.parametrize('size,angle,radius,height', [
    pytest.param('.1 .1 .1', '20 40 30', .1, .03, id='sphere'),
    pytest.param('.15 .03 .05', '0 90 0', .15, .03, id='quarter-turn'),
    pytest.param('.15 .03 .05', '0 0 0', .05, .3, id='separated'),
])
def test_analytic_candidate(size, angle, radius, height):
    mjm = _model(size, angle, plane='pos="0 0 .01"')
    source = mujoco.MjData(mjm)
    source.qpos[:3] = [.2, -.4, height]
    model, data, _ = _inputs(mjm, [source], np.float64)
    distance = height - radius - .01
    result = segment.candidates(model, data)
    _compare(result, 'cand_', [[distance]], [[[.2, -.4, .01 + distance / 2]]],
             [[[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]]])
    assert segment.run(model, data).ncon.item() == int(distance < 0)


def test_family_slots_and_pair_mask():
    mjm = _model(extra='<geom type="sphere" size=".1"/><geom type="ellipsoid" size=".2 .2 .2"/>', angle='0 0 0')
    model, data, _ = _inputs(mjm, [mujoco.MjData(mjm)], np.float32)
    data.pair_hit[:] = False
    slots = next(fam.slots for fam in make_contact_layout(model).families if fam.name == 'plane_ellipsoid')
    result = segment.candidates(model, data)
    testing.assert_fields({'contact_dist': result.cand_dist[:, slots]}, {'contact_dist': [[-.02, -.17]]},
                          segment.BINDING.segment, dtype=data.dtype)
    outside = np.ones(data.cand_dist.shape[1], dtype=bool)
    outside[slots] = False
    assert outside.any()
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        actual, original = getattr(result, name), getattr(data, name)
        assert not np.shares_memory(actual, original)
        np.testing.assert_array_equal(actual[:, outside], original[:, outside])
    assert segment.run(model, data).ncon.item() == 0


def test_reference_absent_family():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1)
    data.cand_dist[:] = -.1
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data
