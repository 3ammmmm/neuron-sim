"""Standalone sphere geometry, composition and resource contract, then MuJoCo C and exact surface midpoints.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.static import tables
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import reference as numpy_ref
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import reference as spheres
from tests.support import compiled

KERNEL_SEGMENT = numpy_ref.BINDING.segment


def _scene(world, size=1):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, [mujoco.MjData(mjm) for _ in range(size)], 'mj_kinematics')
    return mjm, poses, model, loader.put_data(mjm, poses, model, np.float32)


def _compare(model, data):
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is numpy_ref.BINDING
    with _testing.simulator_only():
        result = kernel.build(model).simulate(data)
    reference = numpy_ref.run(model, data)
    fields = kernel.BINDING.writes
    _testing.assert_kernel_fields(KERNEL_SEGMENT, '*', {key: getattr(result, key) for key in fields},
                                  {key: getattr(reference, key) for key in fields})
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('angle', [0, 90])
def test_coincident(angle):
    from tests.support import kernel_contract_checks as _testing

    mjm, poses, model, data = _scene('<body><freejoint/><geom size=".20"/></body>'
                                     f'<body><freejoint/><geom size=".11" euler="0 {angle} 0"/></body>')
    result = _compare(model, data)
    reference, = testing.staged(mjm, poses, 'mj_collision')
    assert result.ncon[0] == reference.ncon == 1
    expected = {f'contact_{key}': getattr(reference.contact, key).astype(np.float32).reshape(
        getattr(result, f'contact_{key}').shape) for key in ('dist', 'pos', 'frame')}
    _testing.assert_kernel_fields(KERNEL_SEGMENT, '*', vars(result), expected)


@pytest.mark.simulator
def test_coincidence_threshold_per_environment():
    _, _, model, data = _scene('<body><freejoint/><geom size=".20"/></body>'
                                '<body><freejoint/><geom size=".11"/></body>', 3)
    _, (_, second) = tables(model)
    data.geom_xpos[:, second[0], 1:] = [(3e-16, 4e-16), (5.9999997e-16, 7.9999996e-16), (6e-15, 8e-15)]
    result = _compare(model, data)
    np.testing.assert_array_equal(result.cand_frame[:, 0, 0, 0], [1, 0, 0])


@pytest.mark.simulator
def test_mixed_family_tangent_and_separated():
    _, _, model, data = _scene('<geom type="plane" size="1 1 .1"/><geom size=".5"/>'
                               '<body><freejoint/><geom size=".25"/></body>', 3)
    family, (first, second) = tables(model)
    data.geom_xpos[:, first[0]] = 0
    data.geom_xpos[:, second[0], 0] = [.5, .75, 1.25]
    other = np.ones(data.cand_dist.shape[1], dtype=bool)
    other[family.slots] = False
    assert other.any()
    data.cand_dist[:, other] = -.25
    data.cand_pos[:, other] = 4
    data.cand_frame[:, other] = 7
    data.pair_hit[1] = True
    result = _compare(model, data)
    np.testing.assert_array_equal(result.cand_dist[:, family.slots].ravel(), [-.25, 0, .5])
    np.testing.assert_array_equal(result.ncon, [1, int(other.sum()), 0])
    for key in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(result, key)[:, other], getattr(data, key)[:, other])
    np.testing.assert_array_equal(result.pair_hit, data.pair_hit)


@pytest.mark.simulator
def test_absent_family_preserves_contacts():
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel

    _, _, model, data = _scene('<geom type="plane" size="1 1 .1"/><body><freejoint/><geom size=".2"/></body>')
    for index, key in enumerate(kernel.BINDING.writes, 1):
        getattr(data, key).fill(index)
    _compare(model, data)


@pytest.mark.simulator
@pytest.mark.parametrize(('model', 'size', 'group', 'seed'), [('arm', 128, 1, 42), ('sensor', 256, 2, 42),
                                                               ('sensor', 129, 1, 0)])
def test_full_model(model, size, group, seed):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(KERNEL_SEGMENT, model, size, group, seed)


@pytest.mark.simulator
@pytest.mark.parametrize('model', ['arm', 'sensor'])
def test_padding_and_capacity(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(KERNEL_SEGMENT, model)
    peak = _testing.check_capacity(KERNEL_SEGMENT, model, 1)
    converted = loader.put_model(testing.model(model))
    if 4 * peak <= _conv.CAPACITY:
        assert _testing.check_capacity(KERNEL_SEGMENT, model, 4) == 4 * peak
    else:
        with pytest.raises(_conv.CapacityError, match='212984'):
            kernel.build(converted, 4)
    with pytest.raises(_conv.CapacityError, match='212984'):
        kernel.build(converted, _conv.CAPACITY // peak + 1)


@pytest.mark.compiled
@pytest.mark.parametrize('model', ['arm', 'sensor'])
def test_compiles(model, tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    converted, data = _testing.fixture(KERNEL_SEGMENT, model, 7, 42)
    built = kernel.build(converted)
    reference = numpy_ref.run(converted, data)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = {name: getattr(reference, name) for name in built.writes}
    got = {name: array[:data.nenv].reshape(want[name].shape) for name, array in zip(built.writes, outputs, strict=True)}
    _testing.assert_kernel_fields(KERNEL_SEGMENT, model, got, want)


REFERENCE_SEGMENT = 'narrowphase_sphere_sphere'


def model_for(world):
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['mjx', 'coincident', 'rotated_coincident'])
def test_c_contact(case, dtype):
    pos = '0 .3 0' if case == 'mjx' else '0 0 0'
    angle = 90 if case == 'rotated_coincident' else 0
    mjm = model_for(f'<body><freejoint/><geom size=".2"/></body>'
                    f'<body><freejoint/><geom pos="{pos}" euler="0 {angle} 0" size=".11"/></body>')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 1)
    sources[0].qpos[:] = mjm.qpos0
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    result = spheres.run(model, data)
    reference, = testing.staged(mjm, poses, 'mj_collision')
    assert result.ncon[0] == reference.ncon == 1
    assert result.pair_hit is data.pair_hit
    contact = reference.contact
    testing.assert_fields(vars(result), dict(contact_dist=contact.dist[None], contact_pos=contact.pos[None],
                                             contact_frame=contact.frame.reshape(1, 1, 3, 3)), REFERENCE_SEGMENT,
                          dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_batched_candidates(dtype):
    mjm = model_for('<geom size=".5"/><geom type="plane" size="3 3 .1"/>'
                    '<body><freejoint/><geom size=".25"/></body>')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 4)
    for source, offset in zip(sources, [.5, .75, 1.25, -.5], strict=True):
        source.qpos[:] = mjm.qpos0
        source.qpos[0] = offset
    data = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_kinematics'), model, dtype)
    layout = make_contact_layout(model)
    slots = next(family.slots for family in layout.families if family.name == 'sphere_sphere')
    other = np.ones(layout.ncand, bool)
    other[slots] = False
    assert other.any() and not data.pair_hit.any()
    names = ('cand_dist', 'cand_pos', 'cand_frame')
    before = {name: getattr(data, name).copy() for name in names}
    result = spheres.candidates(model, data)
    for name in names:
        np.testing.assert_array_equal(getattr(result, name)[:, other], before[name][:, other])
        np.testing.assert_array_equal(getattr(data, name), before[name])
    assert result.contact_dist is data.contact_dist
    frame = np.broadcast_to(np.eye(3), (4, 1, 3, 3)).copy()
    frame[-1] = np.diag([-1., 1., -1.])
    pos = np.zeros((4, 1, 3))
    pos[:, 0, 0] = [.375, .5, .75, -.375]
    want = dict(contact_dist=np.array([[-.25], [0.], [.5], [-.25]]), contact_pos=pos, contact_frame=frame)
    got = {name.replace('cand_', 'contact_'): getattr(result, name)[:, slots] for name in names}
    testing.assert_fields(got, want, REFERENCE_SEGMENT, dtype=dtype)
    np.testing.assert_array_equal(spheres.run(model, data).ncon, [1, 0, 0, 1])


def test_no_sphere_pair():
    mjm = model_for('<geom type="plane" size="1 1 .1"/><body><freejoint/><geom size=".5"/></body>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1)
    assert spheres.candidates(model, data) is data
    assert spheres.run(model, data) is data
