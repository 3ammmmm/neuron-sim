# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: C-reference manifold checks.
"""Box contact candidates from geometry alone, checked against live C contacts, then the kernel.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.narrowphase_box_box import reference as segment
from neuron_sim.contact.convex_ccd.narrowphase_box_box import reference as numpy_ref
from neuron_sim.contact.convex_ccd.narrowphase_box_box import static
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import compiled
from tests.support import fixtures as testing


def _boxes(pos1='0 0 0', size1='.2 .2 .2', pos2='0 0 .28', size2='.1 .1 .1', angle='0 0 0', margin=0):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body pos="{pos1}"><freejoint/><geom type="box" size="{size1}" margin="{margin}"/></body>
      <body pos="{pos2}" euler="{angle}"><freejoint/><geom type="box" size="{size2}"/></body>
      </worldbody></mujoco>''')


def _inputs(mjm, refs, dtype):
    for ref in refs:
        mujoco.mj_forward(mjm, ref)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype))
    return model, data


def _compare(result, env, ref, pair):
    got = np.flatnonzero((result.contact_cand[env] >= 0) & np.all(result.contact_geom[env] == pair, axis=-1))
    want = (ref.contact.efc_address >= 0) & np.all(ref.contact.geom == pair, axis=-1)
    assert len(got) == want.sum()
    if result.dtype == np.float32 and len(got):
        offsets = ref.contact.pos[want, None] - result.contact_pos[env, got]
        order = np.linalg.norm(offsets, axis=-1).argmin(axis=1)
        assert len(np.unique(order)) == len(got)
        got = got[order]
    testing.assert_fields(
        {name: getattr(result, name)[env, got] for name in ('contact_pos', 'contact_dist', 'contact_frame')},
        dict(contact_pos=ref.contact.pos[want], contact_dist=ref.contact.dist[want],
             contact_frame=ref.contact.frame[want].reshape(-1, 3, 3)), segment.BINDING.segment, dtype=result.dtype)
    return len(got)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_box_box_edge(dtype):
    mjm = _boxes(pos1='-1 -1 .2', pos2='-1 -1.2 .55', angle='0 45 30')
    ref = mujoco.MjData(mjm)
    model, data = _inputs(mjm, [ref], dtype)
    assert _compare(segment.run(model, data), 0, ref, (0, 1)) == 1


@pytest.mark.parametrize('kwargs,count', [
    pytest.param({}, 4, id='aligned'),
    pytest.param(dict(angle='0 0 45', size2='.2 .2 .1'), 8, id='octagon'),
    pytest.param(dict(angle='20 30 0', pos2='0 0 .35'), 1, id='vertex'),
    pytest.param(dict(pos2='0 0 .6'), 0, id='separated'),
    pytest.param(dict(pos2='0 0 .32', margin=.03), 4, id='positive-distance'),
])
def test_reference_face(kwargs, count):
    mjm = _boxes(**kwargs)
    ref = mujoco.MjData(mjm)
    model, data = _inputs(mjm, [ref], np.float64)
    assert _compare(segment.run(model, data), 0, ref, (0, 1)) == count


def test_off_axis_face():
    mjm = _boxes(pos1='0 0 .025', size1='.025 .025 .025', size2='.048 .01 .01')
    ref = mujoco.MjData(mjm)
    ref.qpos[7:] = [-.00234853, .0112999, .0533649, .474162, .472141, .524886, .526069]
    model, data = _inputs(mjm, [ref], np.float64)
    assert _compare(segment.run(model, data), 0, ref, (0, 1)) == 4


def test_detection_band_and_strict_activation():
    mjm = _boxes(size1='.25 .25 .25', pos2='0 0 .4375', size2='.125 .125 .125', margin=.0625)
    mjm.geom_gap[0] = .03125
    refs = [mujoco.MjData(mjm) for _ in range(2)]
    refs[1].qpos[9] += .015625
    model, data = _inputs(mjm, refs, np.float64)
    cand = segment.candidates(model, data)
    for env, ref in enumerate(refs):
        assert ref.ncon == 4
        np.testing.assert_array_equal(cand.cand_dist[env, :4], ref.contact.dist)
        assert np.all(cand.cand_dist[env, 4:] >= .0625)
    np.testing.assert_array_equal(segment.run(model, data).ncon, [0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_four_environments(dtype):
    mjm = _boxes(pos1='-1 -1 .2', pos2='-1 -1.2 .55', angle='0 45 30')
    refs = [mujoco.MjData(mjm) for _ in range(4)]
    refs[1].qpos[9] += 1
    refs[2].qpos[7:10] = [-1, -1, .48]
    refs[2].qpos[10:14] = [1, 0, 0, 0]
    refs[3].qpos[7:10] = [-1.1, -1, .46]
    model, data = _inputs(mjm, refs, dtype)
    result = segment.run(model, data)
    for env, ref in enumerate(refs):
        assert _compare(result, env, ref, (0, 1)) == result.ncon[env]
    np.testing.assert_array_equal(result.ncon[:3], [1, 0, 4])


@pytest.mark.parametrize('name', ['boxstack', 'boxstack_elliptic'])
def test_fifth_contact(name):
    mjm = testing.model(f'boxstack/{name}.xml')
    ref = mujoco.MjData(mjm)
    for _ in range(13):
        mujoco.mj_step(mjm, ref)
        mujoco.mj_forward(mjm, ref)
    model, data = _inputs(mjm, [ref], np.float64)
    assert _compare(segment.run(model, data), 0, ref, (1, 2)) == 5
    family = next(fam for fam in make_contact_layout(model).families if fam.name == 'box_box')
    data.pair_hit[:] = False
    outside = np.ones(data.cand_dist.shape[1], dtype=bool)
    outside[family.slots] = False
    assert outside.any()
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        getattr(data, name)[:] = -123
    cand = segment.candidates(model, data)
    assert (cand.cand_dist[:, family.slots] < 0).sum() == 5
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(cand, name)[:, outside], -123)
        np.testing.assert_array_equal(getattr(data, name), -123)
    assert segment.run(model, data).ncon.item() == 0


def test_absent_family():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 1)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data


SEGMENT = static.BINDING.segment


def _check(model, data, folder=None, group=1, batch_pairs=None):
    from neuron_sim.contact.convex_ccd.narrowphase_box_box import kernel
    from tests.support import kernel_contract_checks as _testing

    built = kernel.build(model, group, batch_pairs=batch_pairs)
    expected = numpy_ref.run(model, data)
    want = {name: getattr(expected, name) for name in built.writes}
    if folder is None:
        with _testing.simulator_only():
            result = built.simulate(data)
        got = {name: getattr(result, name) for name in built.writes}
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        got = {name: value.reshape((128 * group, *want[name].shape[1:]))[:data.nenv] for name, value in
               zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, 'boxstack', got, want)
    return got


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('size,pos,angle,code', [
    ('2 .1 .1', '0 .19985858 .19985859', '0 .024 .024', 6),
    ('.2 .1 .1', '-.09615367 -.30121204 -.09174106', '5 15 37', 8)])
def test_support_edge(compiled, size, pos, angle, code, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    source = _boxes(size1=size, size2=size, pos2=pos, angle=angle)
    state = mujoco.MjData(source)
    model, data = _inputs(source, [state], np.float32)
    _, _, _, size1, size2, margin, _ = static.tables(model.cast(np.float32))[0]
    rot = data.geom_xmat[:, 1]
    pos21 = data.geom_xpos[:, 1]
    limit = margin + 1e-6 * (size1.sum() + size2.sum())
    separation = numpy_ref._mv(rot.swapaxes(-1, -2), -pos21)
    assert numpy_ref._sat(rot, pos21, separation, size1, size2, limit)[1].item() == code
    got = _check(model, data, tmp_path if compiled else None)
    np.testing.assert_array_equal(np.flatnonzero(got['cand_dist'][0] < 0), [0])
    np.testing.assert_array_equal(got['contact_cand'][0], [0, -1, -1, -1, -1, -1, -1, -1])
    assert state.ncon == 1
    for prefix in ('cand_', 'contact_'):
        want = {prefix + 'frame': state.contact.frame.reshape(1, 3, 3).astype(np.float32),
                prefix + 'dist': state.contact.dist.astype(np.float32)}
        if code == 8:
            want[prefix + 'pos'] = state.contact.pos.astype(np.float32)
        _testing.assert_kernel_fields(SEGMENT, '*', {key: got[key][0, :1] for key in want}, want)


@pytest.mark.simulator
@pytest.mark.parametrize('kwargs,count', [({}, 4), ({'pos2': '.15 -.08 .28'}, 4),
                                         ({'pos2': '0 0 .35', 'angle': '20 30 0'}, 1),
                                         ({'pos2': '0 0 .6'}, 0)])
def test_kernel_face(kwargs, count):
    source = _boxes(**kwargs)
    model, data = _inputs(source, [mujoco.MjData(source)], np.float32)
    assert _check(model, data)['ncon'].item() == count


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('count', [5, 8])
def test_patch(count, compiled, tmp_path):
    source = testing.model('boxstack/boxstack.xml') if count == 5 else _boxes(angle='0 0 45', size2='.2 .2 .1')
    state = mujoco.MjData(source)
    if count == 5:
        for _ in range(13):
            mujoco.mj_step(source, state)
            mujoco.mj_forward(source, state)
    model, data = _inputs(source, [state], np.float32)
    data.cand_dist.fill(15)
    data.cand_pos.fill(16)
    data.cand_frame.fill(17)
    got = _check(model, data, tmp_path if compiled else None)
    pair = (1, 2) if count == 5 else (0, 1)
    entries = static.tables(model)
    slots = next(entry[0] for entry in entries if entry[1:3] == pair)
    active = np.flatnonzero((got['contact_geom'][0] == pair).all(axis=1) & (got['contact_cand'][0] >= 0))
    assert len(active) == count == (got['cand_dist'][0, slots] < 0).sum()
    np.testing.assert_array_equal(got['contact_cand'][0, active], np.arange(slots.start, slots.start + count))
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + field][0, active], got['cand_' + field][0, slots][:count])
    outside = np.ones(data.cand_dist.shape[1], bool)
    for entry in entries:
        outside[entry[0]] = False
    assert outside.any() == (count == 5)
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(got[name][:, outside], getattr(data, name)[:, outside])


@pytest.mark.simulator
def test_binding_and_capacity():
    from neuron_sim.contact.convex_ccd.narrowphase_box_box import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is numpy_ref.BINDING is static.BINDING
    assert static.STAGES == ('mj_kinematics',)
    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, 'boxstack', group) > 0


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(128, 1), (256, 4)])
def test_batch(size, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, 'boxstack', size, group, 42)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'boxstack')


def _many(pairs):
    bodies = ''.join(f'<body pos="0 0 {0.19 - index * .001}"><freejoint/><geom name="g{index}"/></body>'
                     for index in range(pairs))
    contacts = ''.join(f'<pair geom1="base" geom2="g{index}"/>' for index in range(pairs))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><custom><numeric name="max_contact_points" data="4"/></custom>
        <default><geom type="box" size=".1 .1 .1" contype="0" conaffinity="0"/></default>
        <worldbody><geom name="base"/>{bodies}</worldbody><contact>{contacts}</contact></mujoco>''')


@pytest.mark.simulator
@pytest.mark.compiled
def test_global_compaction(tmp_path):
    source = _many(3)
    model, data = _inputs(source, [mujoco.MjData(source)], np.float32)
    ordinary, split = (_check(model, data, batch_pairs=batch) for batch in (None, 1))
    for field in ordinary:
        np.testing.assert_array_equal(ordinary[field], split[field])
    compiled = _check(model, data, tmp_path, batch_pairs=1)
    np.testing.assert_array_equal(compiled['contact_cand'], split['contact_cand'])
    assert split['ncon'].item() == 4
    np.testing.assert_array_equal(split['contact_cand'][0], np.arange(16, 20))
    assert split['overflow_count'].sum() == 8


@pytest.mark.simulator
def test_capacity_rejection():
    from neuron_sim.contact.convex_ccd.narrowphase_box_box import kernel
    from neuron_sim.runtime import conv as _conv

    source = _many(24)
    model, data = _inputs(source, [mujoco.MjData(source)], np.float32)
    with pytest.raises(_conv.CapacityError, match='212984'):
        kernel.build(model, 4, batch_pairs=24)
    assert kernel.build(model, 4).sbuf_peak <= _conv.CAPACITY
    result = _check(model, data, group=4)
    np.testing.assert_array_equal(result['contact_cand'][0], np.arange(184, 188))


@pytest.mark.simulator
def test_pair_hit_gates_only_compaction():
    source = _boxes()
    model, data = _inputs(source, [mujoco.MjData(source)], np.float32)
    data.pair_hit.fill(False)
    result = _check(model, data)
    assert result['ncon'].item() == 0
    assert (result['cand_dist'] < 0.).sum() == 4


@pytest.mark.simulator
@pytest.mark.compiled
def test_rotated_environments(tmp_path):
    source = _boxes()
    rng = np.random.default_rng(123)
    states = []
    for _ in range(256):
        state = mujoco.MjData(source)
        state.qpos[:3] = rng.normal(0., .06, 3)
        state.qpos[7:10] = rng.uniform(-.3, .3, 3)
        for offset in (3, 10):
            quat = rng.normal(size=4)
            state.qpos[offset:offset+4] = quat / np.linalg.norm(quat)
        states.append(state)
    model, data = _inputs(source, states, np.float32)
    for folder in (None, tmp_path):
        result = _check(model, data, folder, group=4)
        assert len(np.unique(result['ncon'])) > 2
