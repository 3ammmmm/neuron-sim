"""Plane–cylinder candidates and active contacts: the reference against MuJoCo C, then the kernel against the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import reference as segment
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import reference as numpy_ref
from tests.support import compiled


def _model(geom='<geom type="cylinder" size=".4 .3"/>', plane=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom type="plane" size="1 1 .1" {plane}/>
        <body><freejoint/>{geom}</body></worldbody></mujoco>''')


def _inputs(mjm, poses, dtype):
    sources = []
    for angle, height in poses:
        source = mujoco.MjData(mjm)
        source.qpos[:3] = [.2, -.1, height]
        half_angle = np.deg2rad(angle) / 2
        source.qpos[3:] = [np.cos(half_angle), 0, np.sin(half_angle), 0]
        sources.append(source)
    refs = testing.staged(mjm, sources, 'mj_kinematics', 'mj_collision')
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype))
    return model, data, refs


def _reference_check(result, prefix, env, slots, reference):
    got = {'contact_' + name: getattr(result, prefix + name)[env, slots] for name in ('dist', 'pos', 'frame')}
    want = dict(contact_dist=reference.dist, contact_pos=reference.pos, contact_frame=reference.frame.reshape(-1, 3, 3))
    testing.assert_fields(got, want, segment.BINDING.segment, dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('poses,expected', [
    ([(45, .01)], [[0, 1, 2, 3]]),
    ([(0, .29), (90, .39), (135, .45), (20, 1)], [[0, 2, 3], [0, 1], [0], []]),
])
def test_c_contacts(dtype, poses, expected):
    model, data, refs = _inputs(_model(), poses, dtype)
    assert make_contact_layout(model).ncand == 4
    cand = segment.candidates(model, data)
    result = segment.run(model, data)
    for env, (ref, slots) in enumerate(zip(refs, expected, strict=True)):
        assert ref.ncon == len(np.unique(ref.contact.pos, axis=0)) == len(slots) == result.ncon[env]
        np.testing.assert_array_equal(np.flatnonzero(cand.cand_dist[env] < 0), slots)
        np.testing.assert_array_equal(cand.cand_dist[env, np.setdiff1d(np.arange(4), slots)], CONTACT_INACTIVE_DIST)
        active = result.contact_cand[env] >= 0
        np.testing.assert_array_equal(result.contact_cand[env, active], slots)
        _reference_check(cand, 'cand_', env, slots, ref.contact)
        _reference_check(result, 'contact_', env, active, ref.contact)


@pytest.mark.parametrize('height', [.25, .3125])
def test_reference_detection_boundary(height):
    mjm = _model('<geom type="cylinder" size=".5 .25"/>', plane='gap=".0625"')
    model, data, refs = _inputs(mjm, [(0, height)], np.float64)
    assert refs[0].ncon == 3
    cand = segment.candidates(model, data)
    _reference_check(cand, 'cand_', 0, [0, 2, 3], refs[0].contact)
    assert segment.run(model, data).ncon.item() == 0


def test_mixed_layout_and_mask():
    mjm = _model('<geom type="sphere" size=".1"/><geom type="cylinder" size=".4 .3"/>'
                 '<geom type="cylinder" size=".2 .1"/><geom type="box" size=".1 .1 .1"/>')
    model, data, _ = _inputs(mjm, [(45, .01)], np.float32)
    families = make_contact_layout(model).families
    assert [(fam.name, fam.slots) for fam in families] == [
        ('plane_sphere', slice(0, 1)), ('plane_cylinder', slice(1, 9)), ('plane_convex', slice(9, 13))]
    data.pair_hit[:] = False
    data.cand_dist[:] = 98
    data.cand_pos[:] = 97
    data.cand_frame[:] = 96
    cand = segment.candidates(model, data)
    assert cand.ncon is data.ncon and cand.pair_hit is data.pair_hit
    np.testing.assert_array_equal(np.flatnonzero(cand.cand_dist[0] < 0), [1, 2, 3, 4, 5, 6])
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        actual, original = getattr(cand, name), getattr(data, name)
        assert not np.shares_memory(actual, original)
        np.testing.assert_array_equal(actual[:, :1], original[:, :1])
        np.testing.assert_array_equal(actual[:, 9:], original[:, 9:])
    assert segment.run(model, data).ncon.item() == 0


def test_absent_family():
    model, data, _ = _inputs(_model('<geom type="sphere" size=".1"/>'), [(0, 0)], np.float64)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data


_POSES = [(45, .01), (0, .29), (90, .39), (135, .45), (20, 1.)]
_SLOTS = [[0, 1, 2, 3], [0, 2, 3], [0, 1], [0], []]


def _fields(data, names):
    return {name: getattr(data, name) for name in names}


def _kernel_check(model, data, group=1):
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    assert kernel.BINDING is numpy_ref.BINDING
    with _testing.simulator_only():
        actual = kernel.build(model, group).simulate(data)
    raw = kernel.BINDING.writes[:3]
    compact = kernel.BINDING.writes[3:]
    _testing.assert_kernel_fields(kernel.BINDING.segment, '*', _fields(actual, raw),
                                 _fields(numpy_ref.candidates(model, data), raw))
    _testing.assert_kernel_fields(kernel.BINDING.segment, '*', _fields(actual, compact), _fields(expected, compact))
    return actual


@pytest.mark.simulator
def test_ordered_manifold():
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data, refs = _inputs(_model(), _POSES, np.float32)
    actual = _kernel_check(model, data)
    for env, (slots, ref) in enumerate(zip(_SLOTS, refs, strict=True)):
        assert actual.ncon[env] == ref.ncon == len(slots)
        np.testing.assert_array_equal(np.flatnonzero(actual.cand_dist[env] < 0), slots)
        kept = actual.contact_cand[env] >= 0
        np.testing.assert_array_equal(actual.contact_cand[env, kept], slots)
        for prefix, indexes in [('cand_', slots), ('contact_', kept)]:
            got, want = {}, {}
            for name in ('pos', 'dist', 'frame'):
                key = prefix + name
                got[key] = getattr(actual, key)[env, indexes]
                want[key] = np.asarray(getattr(ref.contact, name), np.float32).reshape(got[key].shape)
            _testing.assert_kernel_fields(kernel.BINDING.segment, '*', got, want)


@pytest.mark.simulator
def test_kernel_detection_boundary():
    model, data, _ = _inputs(_model('<geom type="cylinder" size=".5 .25"/>', plane='gap=".0625"'),
                             [(0, .3125)], np.float32)
    result = _kernel_check(model, data)
    np.testing.assert_array_equal(result.cand_dist[0, [0, 2, 3]], .0625)
    assert result.ncon.item() == 0


@pytest.mark.simulator
def test_mixed_family_and_gate():
    model, data, _ = _inputs(_model('<geom type="sphere" size=".1"/><geom type="cylinder" size=".4 .3"/>'
                                    '<geom type="box" size=".1 .1 .1"/>'), _POSES, np.float32)
    data.cand_dist[:] = -.02
    data.cand_pos[:] = 17
    data.cand_frame[:] = 42
    data.pair_hit[::2] = False
    _kernel_check(model, data)


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(128, 1), (256, 4)])
def test_batches(size, group):
    model, base, _ = _inputs(_model(), _POSES, np.float32)
    indices = np.arange(size) % len(_POSES)
    data = loader.make_data(model, size, np.float32).replace(geom_xpos=base.geom_xpos[indices],
                                                              geom_xmat=base.geom_xmat[indices])
    _kernel_check(model, data, group)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 129])
def test_padding(size):
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel

    model, data, _ = _inputs(_model(), (_POSES * ((size + 4) // 5))[:size], np.float32)
    expected = _kernel_check(model, data)
    padded, valid = layout.pad(data, 1)
    for name in kernel.BINDING.reads:
        getattr(padded, name)[~valid] = 7
    actual = kernel.build(model).simulate(padded)
    for name in kernel.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name)[valid], getattr(expected, name))


@pytest.mark.simulator
def test_absent():
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel

    model, data, _ = _inputs(_model('<geom type="sphere" size=".1"/>'), [(0, 0)], np.float32)
    for index, name in enumerate(kernel.BINDING.writes, 1):
        getattr(data, name)[:] = index
    _kernel_check(model, data)


@pytest.mark.compiled
def test_bir_simulation(tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data, _ = _inputs(_model(), _POSES, np.float32)
    built = kernel.build(model)
    expected = numpy_ref.run(model, data)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = _fields(expected, built.writes)
    got = {name: output.reshape(128, *want[name].shape[1:])[:data.nenv]
           for name, output in zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(kernel.BINDING.segment, '*', got, want)
