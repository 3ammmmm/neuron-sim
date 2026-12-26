# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: batched sphere_plane case.
"""Plane–sphere contact geometry: the kernel against the reference, then MuJoCo C and closed-form boundary cases.
"""

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere.static import BINDING, tables
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import reference as numpy_ref
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import reference as segment
from tests.support import compiled


def kernel_scene(nenv, plane=True):
    ground = '<geom type="plane" size="1 1 1"/>' if plane else ''
    model = loader.put_model(mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{ground}
        <body><freejoint/><geom size=".5"/></body><body><freejoint/><geom size=".25"/></body>
        </worldbody></mujoco>'''))
    data = loader.make_data(model, nenv, np.float32)
    data.geom_xmat[:] = np.eye(3)
    if plane:
        data.geom_xmat[2::3, 0] = [[1, 0, 0], [0, .6, .8], [0, -.8, .6]]
        data.geom_xpos[:, 1, 2] = np.resize([2, .5, .1], nenv)
        data.geom_xpos[:, 2, 2] = .15
    data.pair_hit[:] = True
    data.cand_dist[:] = -.125
    data.cand_pos[:] = 19
    data.cand_frame[:] = -7
    return model, data


def compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    want = {field: getattr(expected, field) for field in BINDING.writes}
    _testing.assert_kernel_fields(BINDING.segment, 'arm', actual, want)


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(128, 1), (256, 4)])
def test_contact_geometry(size, group):
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = kernel_scene(size)
    assert kernel.BINDING is BINDING is numpy_ref.BINDING
    with _testing.simulator_only():
        got = kernel.build(model, group).simulate(data)
    compare(vars(got), numpy_ref.run(model, data))
    slots = tables(model)[0]
    np.testing.assert_array_equal(got.cand_dist[:2, slots.start], [1.5, 0])
    np.testing.assert_array_equal(got.cand_pos[:, slots.stop:], 19)
    np.testing.assert_array_equal(data.cand_dist, -.125)


@pytest.mark.simulator
def test_absent_family():
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = kernel_scene(7, False)
    data.ncon[:] = 11
    with _testing.simulator_only():
        got = kernel.build(model).simulate(data)
    compare(vars(got), data)


@pytest.mark.simulator
def test_selection_matrix_block_boundary():
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    count = 65
    spheres = ''.join(f'<body><freejoint/><geom name="s{index}" size=".1"/></body>' for index in range(count))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}"/>' for index in range(count))
    xml = (f'<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>'
           f'<geom name="floor" type="plane" size="1 1 1"/>{spheres}</worldbody><contact>{pairs}</contact></mujoco>')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 7, np.float32)
    data.geom_xpos[:] = np.random.default_rng(105).normal(size=data.geom_xpos.shape)
    data.geom_xmat[:] = np.eye(3)
    data.pair_hit[:] = True
    with _testing.simulator_only():
        got = kernel.build(model).simulate(data)
    compare(vars(got), numpy_ref.run(model, data))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_arm_against_reference(nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(BINDING.segment, 'arm', nenv, 1, 105)


@pytest.mark.simulator
def test_arm_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(BINDING.segment, 'arm')


@pytest.mark.simulator
def test_arm_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(BINDING.segment, 'arm', 1) > 0
    with pytest.raises(_conv.CapacityError, match='212984'):
        _testing.check_capacity(BINDING.segment, 'arm', 1024)


@pytest.fixture
def compiler_scratch(monkeypatch):
    """Keep compiler dumps off a small pytest temp mount; clean up even on failure."""
    parent = os.environ.get('TMPDIR')
    if parent is None and os.access('/var/tmp', os.W_OK | os.X_OK):
        parent = '/var/tmp'
    with tempfile.TemporaryDirectory(prefix='plane-sphere-', dir=parent) as folder:
        monkeypatch.setenv('TMPDIR', folder)
        monkeypatch.setattr(tempfile, 'tempdir', folder)
        yield Path(folder)


@pytest.mark.compiled
def test_empty_layout_compiles(compiler_scratch):
    from tests.support import kernel_contract_checks as _testing

    model = compiler_scratch / 'empty.xml'
    model.write_text('<mujoco><worldbody/></mujoco>')
    assert _testing.check_compiles(BINDING.segment, model) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('arm', [False, True], ids=['mixed', 'arm'])
def test_compiled_outputs(arm, compiler_scratch):
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(BINDING.segment, 'arm', 7, 105) if arm else kernel_scene(7)
    built = kernel.build(model)
    compiler = compiled.fresh()
    artifacts = compiler_scratch / 'artifacts'
    artifacts.mkdir()
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          artifacts_dir=str(artifacts), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    got = {name: output.reshape(128, *getattr(data, name).shape[1:])[:data.nenv]
           for name, output in zip(built.output_names, outputs, strict=True)}
    compare(got, numpy_ref.run(model, data))


SEGMENT = 'narrowphase_plane_sphere'


def reference_scene(plane='<geom type="plane" size="40 40 40"/>', extra=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{plane}
        <body pos="0 0 .4"><freejoint/><geom type="sphere" size=".5"/></body>{extra}
        </worldbody></mujoco>''')


def inputs(mjm, sources, dtype):
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.make_data(model, len(poses), dtype)
    return model, data.replace(geom_xpos=np.stack([pose.geom_xpos for pose in poses]).astype(dtype),
                               geom_xmat=np.stack([pose.geom_xmat for pose in poses]).astype(dtype).reshape(
                                   len(poses), mjm.ngeom, 3, 3))


def check_contacts(mjm, sources, dtype):
    model, data = inputs(mjm, sources, dtype)
    result = segment.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    refs = testing.staged(mjm, sources, 'mj_forward')
    assert all(ref.ncon == 1 for ref in refs)
    np.testing.assert_array_equal(result.ncon, [1] * len(refs))
    want = {f'contact_{field}': np.stack([getattr(ref.contact, field) for ref in refs])
            for field in ('dist', 'pos', 'frame', 'geom')}
    want['contact_frame'] = want['contact_frame'].reshape(-1, 1, 3, 3)
    testing.assert_fields(vars(result), want, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sphere_plane(dtype):
    mjm = reference_scene()
    check_contacts(mjm, [mujoco.MjData(mjm)], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_four_tilted_poses(dtype):
    mjm = reference_scene('<body mocap="true"><geom type="plane" size="1 1 .1"/></body>')
    sources = testing.states(mjm, 4)
    for index, source in enumerate(sources):
        angle = .41 * index
        source.mocap_quat[0] = (np.cos(angle), np.sin(angle), 0, 0)
        source.mocap_pos[0] = (index, .2 * index, -.3 * index)
        source.qpos[:3] = source.mocap_pos[0] + [.1, -.1, .3]
    check_contacts(mjm, sources, dtype)


@pytest.mark.parametrize('height', [.5, 2.0], ids=['tangent', 'separated'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inactive_candidates(height, dtype):
    mjm = reference_scene()
    source = mujoco.MjData(mjm)
    source.qpos[:3] = (1, 2, height)
    model, data = inputs(mjm, [source], dtype)
    data = data.replace(pair_hit=np.zeros_like(data.pair_hit))
    result = segment.candidates(model, data)
    fields = {f'contact_{field}': getattr(result, f'cand_{field}') for field in ('dist', 'pos', 'frame')}
    want = dict(contact_dist=[[height - .5]], contact_pos=[[[1., 2., (height - .5) / 2]]],
                contact_frame=np.array([[[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]]]))
    testing.assert_fields(fields, want, SEGMENT, dtype=dtype)
    packed = segment.run(model, data.replace(pair_hit=np.ones_like(data.pair_hit)))
    assert packed.ncon[0] == 0 and packed.contact_cand[0, 0] == -1


def test_mixed_pairs_and_immutability():
    mjm = reference_scene(extra='<body pos="1 2 3"><freejoint/><geom size=".25"/></body>')
    model, data = inputs(mjm, [mujoco.MjData(mjm)], np.float64)
    family, other = make_contact_layout(model).families
    originals = {name: np.full_like(getattr(data, name), 42) for name in ('cand_dist', 'cand_pos', 'cand_frame')}
    data = data.replace(**originals)
    result = segment.candidates(model, data)
    testing.assert_fields(dict(contact_dist=result.cand_dist[:, family.slots]), dict(contact_dist=[[-.1, 2.75]]),
                          SEGMENT)
    for name, array in originals.items():
        np.testing.assert_array_equal(array, 42)
        np.testing.assert_array_equal(getattr(result, name)[:, other.slots], 42)
    for name in vars(data).keys() - originals.keys():
        assert getattr(result, name) is getattr(data, name)


def test_no_plane_pairs():
    mjm = reference_scene(plane='<geom size=".75"/>')
    model, data = inputs(mjm, [mujoco.MjData(mjm)], np.float32)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data
