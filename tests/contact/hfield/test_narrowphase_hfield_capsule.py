"""Height-field capsule candidates and compacted contacts against MuJoCo C.

Window-local candidate identities, compiled outputs and C contact sets.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.narrowphase_hfield_capsule import reference as numpy_ref
from neuron_sim.contact.hfield.narrowphase_hfield_capsule import static
from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support import compiled
from tests.support import fixtures as testing

REFERENCE_SEGMENT = 'narrowphase_hfield_capsule'
BOUNDARY = (.03, .18, .53)
INSIDE = (.36, .23, .55)
FAR = (.25, .06, 1.25)


def _scene(dtype, positions, *, cap=None, crowded=False, rotated=False):
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    rows, cols = (14, 18) if crowded else (4, 5)
    size = '.72 .15' if crowded else '.16 .35'
    quat = '.92 .15 -.2 .28' if rotated else '1 0 0 0'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}
      <asset><hfield name="terrain" nrow="{rows}" ncol="{cols}" size="2 1.5 .6 .4"/></asset>
      <worldbody><geom type="plane" pos="0 0 -5" size="1 1 .1"/>
        <geom type="hfield" hfield="terrain" pos=".4 -.2 .1" quat="{quat}"/>
        <body><freejoint/><geom type="capsule" size="{size}"/></body></worldbody></mujoco>''')
    row, col = np.indices((rows, cols))
    mjm.hfield_data[:] = (.1 + .135 * row / (rows-1) + .08 * col / (cols-1) + .018 * ((row + col) % 2)).ravel()
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, mjm.geom_quat[1])
    sources = testing.states(mjm, len(positions))
    axis = np.array([.98, .12, .15, 0])
    for source, point in zip(sources, positions, strict=True):
        source.qpos[:3] = mjm.geom_pos[1] + rotation.reshape(3, 3) @ point
        mujoco.mju_mulQuat(source.qpos[3:], mjm.geom_quat[1], axis / np.linalg.norm(axis))
    for values in (mjm.geom_size, mjm.hfield_size, mjm.geom_rbound):
        values[:] = values.astype(dtype)
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    for pose in poses:
        pose.geom_xpos[:] = pose.geom_xpos.astype(dtype)
        pose.geom_xmat[:] = pose.geom_xmat.astype(dtype)
    refs = testing.staged(mjm, poses, 'mj_collision')
    data = loader.make_data(model, len(poses), dtype)
    data.geom_xpos[:] = [pose.geom_xpos for pose in poses]
    data.geom_xmat[:] = [pose.geom_xmat.reshape(-1, 3, 3) for pose in poses]
    data.cand_dist[:] = 17
    data.cand_pos[:] = 19
    data.cand_frame[:] = 23
    return model, data, refs


def _check(result, env, ref, retained=None):
    indices = 2 + np.flatnonzero(result.cand_dist[env, 2:] < CONTACT_INACTIVE_DIST)
    assert len(indices) == ref.ncon
    inactive = np.ones(result.cand_dist.shape[1], bool)
    inactive[:2] = inactive[indices] = False
    np.testing.assert_array_equal(result.cand_dist[env, inactive], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(result.cand_pos[env, inactive], 0)
    np.testing.assert_array_equal(result.cand_frame[env, inactive], 0)
    rows = np.arange(ref.ncon) if retained is None else retained
    slots = np.flatnonzero(result.contact_cand[env] >= 0)
    assert result.ncon[env] == len(slots) == len(rows)
    np.testing.assert_array_equal(result.contact_cand[env, slots], indices[rows])
    got, want = {}, {}
    for name in ('dist', 'pos', 'frame', 'geom', 'dim', 'includemargin', 'friction', 'solref',
                 'solreffriction', 'solimp'):
        values = getattr(ref.contact, name)
        if name == 'frame':
            values = values.reshape(-1, 3, 3)
        if name in ('dist', 'pos', 'frame'):
            got['cand_' + name] = getattr(result, 'cand_' + name)[env, indices]
            want['cand_' + name] = values
        got['contact_' + name] = getattr(result, 'contact_' + name)[env, slots]
        want['contact_' + name] = values[rows]
    testing.assert_fields(got, want, REFERENCE_SEGMENT, dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    model, data, refs = _scene(dtype, [BOUNDARY, FAR, INSIDE, (1.94, 1.52, .55), BOUNDARY], rotated=True)
    assert static.BINDING is numpy_ref.BINDING and numpy_ref.BINDING.segment == REFERENCE_SEGMENT
    assert make_contact_layout(model).candidates[(1, 2, 3)] == ((1, 2, 18),)
    result = run_segment(model, data, REFERENCE_SEGMENT, device='reference')
    assert refs[0].ncon > 1 and refs[1].ncon == 0 and refs[2].ncon == 1
    for env, ref in enumerate(refs):
        _check(result, env, ref)
    np.testing.assert_array_equal(np.flatnonzero(result.contact_cand[2] >= 0), [2])
    assert not result.overflow_count.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pair_limit(dtype):
    model, data, refs = _scene(dtype, [(.07, .13, .55), FAR], crowded=True)
    assert make_contact_layout(model).candidates[(1, 2, 3)] == ((1, 2, 162),)
    assert refs[0].ncon == mujoco.mjMAXCONPAIR
    result = numpy_ref.run(model, data)
    for env, ref in enumerate(refs):
        _check(result, env, ref)
    assert not result.overflow_count.any()
    assert not (result.flags & (1 << flags.bit('CONTACT_OVERFLOW'))).any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_truncation(dtype):
    model, data, refs = _scene(dtype, [BOUNDARY, INSIDE, FAR], cap=1)
    assert refs[0].ncon > 1 and refs[1].ncon == 1 and not refs[2].ncon
    counter = flags.counter_index('contact_overflow')
    data.overflow_count[:, counter] = 7
    result = numpy_ref.run(model, data)
    for env, ref in enumerate(refs):
        _check(result, env, ref, np.argsort(ref.contact.dist, kind='stable')[:1])
    np.testing.assert_array_equal(result.overflow_count[:, counter], [7 + refs[0].ncon - 1, 7, 7])
    np.testing.assert_array_equal(result.flags & (1 << flags.bit('CONTACT_OVERFLOW')) != 0, [True, False, False])


def test_candidates_and_mask():
    model, data, refs = _scene(np.float32, [BOUNDARY, BOUNDARY])
    data.pair_hit[0, 1] = False
    cand = numpy_ref.candidates(model, data)
    assert cand.pair_hit is data.pair_hit and cand.ncon is data.ncon and cand.flags is data.flags
    assert cand.contact_cand is data.contact_cand and cand.overflow_count is data.overflow_count
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        actual, before = getattr(cand, name), getattr(data, name)
        assert not np.shares_memory(actual, before)
        np.testing.assert_array_equal(actual[:, :2], before[:, :2])
        np.testing.assert_array_equal(actual[0], actual[1])
    result = numpy_ref.run(model, data)
    np.testing.assert_array_equal(result.ncon, [0, refs[1].ncon])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_window_stride_and_gap(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="small" nrow="2" ncol="2" size="1 1 1 .25"/>
      <hfield name="large" nrow="7" ncol="9" size="4 3 1 .25"/></asset>
      <worldbody><geom name="left" type="hfield" hfield="small" pos="-6 0 0"/>
        <geom name="right" type="hfield" hfield="large"/>
        <body><freejoint/><geom name="cap" type="capsule" size=".125 .375"/></body></worldbody>
      <contact><pair geom1="right" geom2="cap" margin=".03125" gap=".0625"/></contact></mujoco>''')
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    assert layout.candidates[(0, 2, 3)] == ((1, 18, 2),)
    assert layout.candidates[(1, 2, 3)] == ((0, 0, 18),)
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source, point in zip(sources, [(1.625, 1.1875, .5), (1.625, 1.1875, .5625), (-5.5, -.5, .4375)], strict=True):
        source.qpos[:3] = point
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    refs = testing.staged(mjm, poses, 'mj_collision')
    data = loader.make_data(model, 3, dtype)
    data.geom_xpos[:] = [pose.geom_xpos for pose in poses]
    data.geom_xmat[:] = [pose.geom_xmat.reshape(-1, 3, 3) for pose in poses]
    result = numpy_ref.run(model, data)
    np.testing.assert_array_equal(result.ncon, [1, 0, 1])
    for env, slot in enumerate((7, 7, 19)):
        ref = refs[env]
        assert ref.ncon == 1
        np.testing.assert_array_equal(np.flatnonzero(result.cand_dist[env] < CONTACT_INACTIVE_DIST), [slot])
        assert result.contact_cand[env, slot] == (-1 if env == 1 else slot)
        got = {name: getattr(result, name)[env, slot] for name in ('cand_dist', 'cand_pos', 'cand_frame')}
        want = dict(cand_dist=ref.contact.dist[0], cand_pos=ref.contact.pos[0],
                    cand_frame=ref.contact.frame[0].reshape(3, 3))
        testing.assert_fields(got, want, REFERENCE_SEGMENT, dtype=dtype)


@pytest.mark.parametrize('field', ['cand_dist', 'cand_pos', 'cand_frame'])
def test_insufficient_candidate_storage(field):
    model, data, _ = _scene(np.float64, [BOUNDARY])
    with pytest.raises(ValueError, match=f'MuJoCo Model: {field}: expected 20 candidate slots, got 6'):
        numpy_ref.candidates(model, data.replace(**{field: getattr(data, field)[:, :6]}))


def test_empty_family():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>'))
    data = loader.make_data(model, 7)
    assert numpy_ref.candidates(model, data) is data
    assert numpy_ref.run(model, data) is data


SEGMENT = static.BINDING.segment


@pytest.fixture
def small(tmp_path):
    path = tmp_path / 'single_cell.xml'
    path.write_text('''<mujoco><asset><hfield name="small" nrow="2" ncol="2" size="1 1 1 .25"/></asset>
      <worldbody><geom type="hfield" hfield="small" pos="-6 0 0"/>
      <body pos="-5.5 -.5 .4375"><freejoint/><geom type="capsule" size=".125 .375"/></body></worldbody></mujoco>''')
    return str(path)


def _compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    reference = {name: getattr(expected, name) for name in static.BINDING.writes}
    _testing.assert_kernel_fields(SEGMENT, '*', actual, reference)


def _contacts(actual, refs, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model = refs[0].model
    expected = [mjref.contacts(model, ref) for ref in refs]
    replay = [metrics.replay32_source(model, ref.geom_xpos, ref.geom_xmat, contacts)
              for ref, contacts in zip(refs, expected, strict=True)]
    match = metrics.match_contacts(model, expected, actual, SEGMENT, metrics.Tolerances.load(), 'kernel', np.float32,
                                   family='hfield_capsule', replay=replay)
    failures = [check.line() for check in match.results if not check.ok]
    assert not failures, '\n'.join(failures)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 2)])
def test_fields(small, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, small, nenv, group, 42)


@pytest.mark.simulator
def test_padding(small):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, small)


@pytest.mark.compiled
def test_compiles(small):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, small) > 0


@pytest.mark.simulator
def test_capacity(small):
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, small, group) > 0
    model, _, _ = _scene(np.float32, [BOUNDARY], crowded=True)
    assert static.tables(model)[1] == ((2, 162),)
    assert kernel.sbuf_bytes(model) <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='ncand=164'):
        kernel.build(model, 4)


@pytest.mark.simulator
def test_empty():
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, np.float32)
    data.flags[:] = np.arange(7)
    actual = kernel.build(model).simulate(data)
    _compare({key: getattr(actual, key) for key in static.BINDING.writes}, data)


def _slope():
    model, data, refs = _scene(np.float32, [BOUNDARY, INSIDE, (1.94, 1.52, .55), FAR, (.03, .18, .25), BOUNDARY],
                               rotated=True)
    mjm = refs[0].model
    source = refs[4]
    mujoco.mju_mulQuat(source.qpos[3:], mjm.geom_quat[1], np.array([1., 0., 1., 0.]) / np.sqrt(2.))
    pose, = testing.staged(mjm, [source], 'mj_kinematics')
    pose.geom_xpos[:] = data.geom_xpos[4] = pose.geom_xpos.astype(np.float32)
    pose.geom_xmat[:] = pose.geom_xmat.astype(np.float32)
    data.geom_xmat[4] = pose.geom_xmat.reshape(-1, 3, 3)
    refs[4], = testing.staged(mjm, [pose], 'mj_collision')
    data.pair_hit[-1, 1] = False
    return model, data, refs


def _check_slope(actual, expected, refs, monkeypatch):
    _compare(actual, expected)
    assert actual['ncon'][0] > 1 and actual['ncon'][4] > 0
    assert not actual['ncon'][3] and not actual['ncon'][-1]
    np.testing.assert_array_equal(actual['cand_dist'][0], actual['cand_dist'][-1])
    _contacts({name: value[:-1] for name, value in actual.items()}, refs[:-1], monkeypatch)


@pytest.mark.simulator
def test_slope(monkeypatch):
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel

    model, data, refs = _slope()
    result = kernel.build(model).simulate(data)
    _check_slope({name: getattr(result, name) for name in static.BINDING.writes}, numpy_ref.run(model, data),
                 refs, monkeypatch)


def _compiled(model, data, tmp_path):
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel

    built = kernel.build(model)
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return {key: value.reshape(128, *getattr(data, key).shape[1:])[:data.nenv]
            for key, value in zip(built.output_names, outputs, strict=True)}


@pytest.mark.compiled
def test_compiled_outputs(tmp_path, monkeypatch):
    model, data, refs = _slope()
    _check_slope(_compiled(model, data, tmp_path), numpy_ref.run(model, data), refs, monkeypatch)


@pytest.mark.compiled
def test_parallel_face(tmp_path, monkeypatch):
    positions = [(.35, .12, .13), (.45, .23, .14), (.2, .1, .14), (.07, .19, .13)]
    _, data, sources = _scene(np.float32, positions)
    mjm = sources[0].model
    mjm.hfield_data[:] = 0
    model = loader.put_model(mjm)
    for source in sources:
        source.qpos[3:] = np.array([1., 0., 1., 0.]) / np.sqrt(2.)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    for env, pose in enumerate(poses):
        pose.geom_xpos[:] = data.geom_xpos[env] = pose.geom_xpos.astype(np.float32)
        pose.geom_xmat[:] = pose.geom_xmat.astype(np.float32)
        data.geom_xmat[env] = pose.geom_xmat.reshape(-1, 3, 3)
    refs = testing.staged(mjm, poses, 'mj_collision')
    actual = _compiled(model, data, tmp_path)
    _compare(actual, numpy_ref.run(model, data))
    np.testing.assert_array_equal(actual['ncon'], [3, 2, 3, 3])
    _contacts(actual, refs, monkeypatch)
