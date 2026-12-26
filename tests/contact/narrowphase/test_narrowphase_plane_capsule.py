# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: batched capsule_plane case.
"""Plane–capsule candidates and packed contacts: the kernel against the reference, then analytic geometry and MuJoCo.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import static
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import reference as numpy_ref
from neuron_sim.runtime import flags
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import reference as segment
from tests.support import compiled

KERNEL_SEGMENT = static.BINDING.segment


@pytest.mark.simulator
def test_binding():
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('model', ['humanoid', 'sensor'])
@pytest.mark.parametrize(('nenv', 'group'), [(128, 1), (256, 4)])
def test_fields(model, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(KERNEL_SEGMENT, model, nenv, group, 72)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(KERNEL_SEGMENT, 'humanoid')


@pytest.mark.simulator
@pytest.mark.parametrize(('direction', 'height', 'depths'), [
    ('0 0 1', -1., (-.25, -2.25)), ('1 0 0', .125, (-.125, -.125)), ('0 0 -1', .5, (-.75, 1.25)),
])
def test_endpoints(direction, height, depths):
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
        <body pos="0 0 {height}"><freejoint/><geom type="capsule" size=".25 1" zaxis="{direction}"/>
        <geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    model = loader.put_model(source)
    data = loader.put_data(source, [state], model, np.float32)
    data.pair_hit.fill(False)
    data.cand_dist.fill(11.)
    data.cand_pos.fill(12.)
    data.cand_frame.fill(13.)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    slots = static.tables(model)[0].slots
    _testing.assert_kernel_fields(KERNEL_SEGMENT, 'humanoid', {'cand_dist': actual.cand_dist[0, slots]},
                                  {'cand_dist': np.asarray(depths, np.float32)})
    assert actual.ncon.item() == sum(value < 0 for value in depths)
    assert not actual.pair_hit.any() and not data.pair_hit.any()
    _testing.assert_kernel_fields(KERNEL_SEGMENT, 'humanoid',
                                  {key: getattr(actual, key) for key in kernel.BINDING.writes},
                                  {key: getattr(expected, key) for key in kernel.BINDING.writes})


@pytest.mark.simulator
def test_kernel_absent_family():
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
        <body><freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32)
    for index, key in enumerate(kernel.BINDING.writes, 1):
        getattr(data, key).fill(index)
    actual = kernel.build(model).simulate(data)
    for key in kernel.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, key), getattr(data, key))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    for model in ('humanoid', 'sensor'):
        for group in (1, 4):
            assert _testing.check_capacity(KERNEL_SEGMENT, model, group) > 0
    model, _ = _testing.fixture(KERNEL_SEGMENT, 'sensor', 1, 0)
    with pytest.raises(_conv.CapacityError, match='npair=.*212984'):
        kernel.build(model, 100000)


@pytest.mark.compiled
def test_compile():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(KERNEL_SEGMENT, 'humanoid') > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', ['humanoid', 'sensor'])
def test_compiled_fields(name, tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(KERNEL_SEGMENT, name, 7, 58)
    _, planes, capsules, _ = static.tables(model)
    data.geom_xpos[::2, capsules[0]] = data.geom_xpos[::2, planes[0]] - data.geom_xmat[::2, planes[0], :, 2]
    expected = numpy_ref.run(model, data)
    assert np.all(expected.ncon[::2] > 0)
    built = kernel.build(model)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size
    want = {key: getattr(expected, key) for key in built.writes}
    got = {key: value.reshape(128, *want[key].shape[1:])[:data.nenv]
           for key, value in zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(KERNEL_SEGMENT, name, got, want)
    built.simulate(data)


REFERENCE_SEGMENT = 'narrowphase_plane_capsule'


def scene(capsule='size=".5 1"', extra=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom type="plane" size="40 40 40"/><body pos="0 0 .4"><freejoint/>
        <geom type="capsule" {capsule}/></body>{extra}</worldbody></mujoco>''')


def inputs(mjm, sources, dtype):
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(poses), dtype)
    return model, data.replace(geom_xpos=np.stack([pose.geom_xpos for pose in poses]).astype(dtype),
                               geom_xmat=np.stack([pose.geom_xmat for pose in poses]).astype(dtype).reshape(
                                   len(poses), mjm.ngeom, 3, 3))


def check_contacts(mjm, sources, dtype, counts):
    model, data = inputs(mjm, sources, dtype)
    data = data.replace(pair_hit=np.zeros_like(data.pair_hit))
    result = segment.run(model, data)
    assert result.pair_hit is data.pair_hit and not data.pair_hit.any()
    np.testing.assert_array_equal(result.ncon, counts)
    for env, ref in enumerate(testing.staged(mjm, sources, 'mj_forward')):
        assert ref.ncon == counts[env]
        active = result.contact_cand[env] >= 0
        want = {f'contact_{field}': getattr(ref.contact, field) for field in ('dist', 'pos', 'frame', 'geom')}
        want['contact_frame'] = want['contact_frame'].reshape(-1, 3, 3)
        testing.assert_fields({name: getattr(result, name)[env, active] for name in want}, want, REFERENCE_SEGMENT,
                              dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capsule_plane(dtype):
    mjm = scene('fromto="-1 0 0 1 0 0" size=".5"')
    check_contacts(mjm, [mujoco.MjData(mjm)], dtype, [2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_four_poses(dtype):
    mjm = scene()
    sources = testing.states(mjm, 4)
    for env, (source, angle, height) in enumerate(zip(sources, (0., .17, np.pi / 2, 1.), (.4, .2, .3, 3.),
                                                       strict=True)):
        source.qpos[:] = (env, -env, height, np.cos(angle / 2), 0., np.sin(angle / 2), 0.)
    check_contacts(mjm, sources, dtype, [1, 1, 2, 0])


@pytest.mark.parametrize('direction', ['1 3 7', '1 0 0'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_on_rotated_plane(direction, dtype):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="plane" size="1 1 .1" zaxis="{direction}"/>
        <body><freejoint/><geom type="capsule" size=".5 1" zaxis="{direction}"/></body></worldbody></mujoco>''')
    check_contacts(mjm, [mujoco.MjData(mjm)], dtype, [1])


def test_nearly_parallel_on_rotated_plane():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 .1" zaxis="3 6 2"/>
        <body><freejoint/><geom type="capsule" size=".5 1" zaxis="3 6 2"/></body></worldbody></mujoco>''')
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source, angle in zip(sources, (1e-9, 1e-12, 1e-15), strict=True):
        source.qpos[3:] = (np.cos(angle / 2), np.sin(angle / 2), 0., 0.)
    check_contacts(mjm, sources, np.float64, [1, 1, 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_candidate_slots(dtype):
    mjm = scene(extra='''<body pos="1 2 3"><freejoint/><geom type="capsule" size=".25 .5"/></body>
                         <body><freejoint/><geom size=".1"/></body>''')
    model, data = inputs(mjm, [mujoco.MjData(mjm)], dtype)
    slots = next(family.slots for family in make_contact_layout(model).families if family.name == 'plane_capsule')
    fields = {f'cand_{name}': np.full_like(getattr(data, f'cand_{name}'), 42) for name in ('dist', 'pos', 'frame')}
    data = data.replace(pair_hit=np.zeros_like(data.pair_hit), **fields)
    result = segment.candidates(model, data)
    want = dict(contact_dist=[[.9, -1.1, 3.25, 2.25]],
                contact_pos=[[[0., 0., .45], [0., 0., -.55], [1., 2., 1.625], [1., 2., 1.125]]],
                contact_frame=np.tile([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], (1, 4, 1, 1)))
    testing.assert_fields({name.replace('cand_', 'contact_'): getattr(result, name)[:, slots] for name in fields},
                          want, REFERENCE_SEGMENT, dtype=dtype)
    for name, original in fields.items():
        np.testing.assert_array_equal(original, 42)
        np.testing.assert_array_equal(getattr(result, name)[:, :slots.start], 42)
        np.testing.assert_array_equal(getattr(result, name)[:, slots.stop:], 42)
    for name in vars(data).keys() - fields.keys():
        assert getattr(result, name) is getattr(data, name)


def test_reference_absent_family():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom size=".5"/></body></worldbody></mujoco>''')
    model, data = inputs(mjm, [mujoco.MjData(mjm)], np.float32)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data


def test_standalone_mask_is_family_local():
    mjm = scene(extra='<body><freejoint/><geom size=".25"/></body>')
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, [mujoco.MjData(mjm)], 'mj_kinematics')
    data = loader.put_data(mjm, poses, model)
    assert not data.pair_hit.any()
    data = data.replace(cand_dist=np.full_like(data.cand_dist, -1.))
    result = segment.run(model, data)
    assert result.pair_hit is data.pair_hit and not result.pair_hit.any()
    np.testing.assert_array_equal(result.ncon, [1])
    np.testing.assert_array_equal(result.contact_geom[result.contact_cand >= 0], [[0, 1]])


def multi_capsules(capacity):
    custom = '' if capacity is None else f'<custom><numeric name="max_contact_points" data="{capacity}"/></custom>'
    body = '''<body><freejoint/><geom type="capsule" size=".25 .375" contype="2" conaffinity="1"/></body>'''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}<worldbody>
        <geom type="plane" size="1 1 .1" margin=".0625" contype="1" conaffinity="2"/>
        {body * 3}</worldbody></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capacity', [None, 2])
def test_multi_pair_contact_set(dtype, capacity, monkeypatch):
    mjm = multi_capsules(capacity)
    heights = ((-.5, .375, 1.), (1., -.5, .65625), (.375, 1., .375), (.6875, 1., 1.))
    sources = []
    for env in range(129):
        source = mujoco.MjData(mjm)
        centers = source.qpos.reshape(3, 7)[:, :3]
        centers[:, 0] = np.arange(3) * 2
        centers[:, 1] = env / 128
        centers[:, 2] = heights[env % len(heights)]
        sources.append(source)

    model, data = inputs(mjm, sources, dtype)
    data = data.replace(pair_hit=np.zeros_like(data.pair_hit))
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, [[0, 1], [0, 2], [0, 3]])
    assert layout.ncon_max == (6 if capacity is None else capacity)
    for pair in range(3):
        assert layout.candidates[(0, pair + 1, 3)] == ((pair, 2 * pair, 2),)

    centers = np.stack([source.qpos.reshape(3, 7)[:, :3] for source in sources]).repeat(2, axis=1)
    distances = centers[..., 2] + np.tile([.125, -.625], 3)
    centers[..., 2] = distances / 2
    compact = segment._contact_compact.compact

    def check_then_compact(model, candidates):
        np.testing.assert_array_equal(candidates.pair_hit, True)
        np.testing.assert_array_equal(make_contact_params(model).includemargin, .0625)
        np.testing.assert_array_equal(candidates.cand_dist, distances)
        np.testing.assert_array_equal(candidates.cand_pos, centers)
        return compact(model, candidates)

    with monkeypatch.context() as patch:
        patch.setattr(segment._contact_compact, 'compact', check_then_compact)
        result = segment.run(model, data)
    assert result.pair_hit is data.pair_hit and not data.pair_hit.any()
    references = testing.staged(mjm, sources, 'mj_forward')
    overflow = flags.counter_index('contact_overflow')
    bit = 1 << flags.bit('CONTACT_OVERFLOW')
    for env, ref in enumerate(references):
        contact = ref.contact
        rows = np.flatnonzero(contact.dist < contact.includemargin)
        assert len(rows) == (3, 3, 2, 0)[env % 4]
        kept = rows[np.argsort(contact.dist[rows], kind='stable')[:capacity]]
        slots = np.flatnonzero(result.contact_cand[env] >= 0)
        assert result.ncon[env] == len(slots) == len(kept), (env, contact.geom[kept], result.contact_geom[env, slots])
        dropped = len(rows) - len(kept)
        assert result.overflow_count[env, overflow] == dropped
        assert bool(result.flags[env] & bit) == bool(dropped)
        kept = kept[np.lexsort((contact.pos[kept, 2], contact.geom[kept, 1]))]
        slots = slots[np.lexsort((result.contact_pos[env, slots, 2], result.contact_geom[env, slots, 1]))]
        pairs = contact.geom[kept, 1] - 1
        negative_end = contact.pos[kept, 2] < centers[env, 2 * pairs, 2]
        np.testing.assert_array_equal(result.contact_cand[env, slots], 2 * pairs + negative_end)
        want = dict(contact_geom=contact.geom[kept], contact_dist=contact.dist[kept], contact_pos=contact.pos[kept],
                    contact_frame=contact.frame[kept].reshape(-1, 3, 3))
        testing.assert_fields({name: getattr(result, name)[env, slots] for name in want}, want, REFERENCE_SEGMENT,
                              dtype=dtype)

    np.testing.assert_array_equal(result.cand_dist, distances)
    np.testing.assert_array_equal(result.cand_pos, centers)
    single_model, single_data = inputs(mjm, sources[-1:], dtype)
    single_data = single_data.replace(pair_hit=np.zeros_like(single_data.pair_hit))
    single = segment.run(single_model, single_data)
    for name in segment.BINDING.writes:
        np.testing.assert_array_equal(getattr(single, name)[0], getattr(result, name)[-1], err_msg=name)
