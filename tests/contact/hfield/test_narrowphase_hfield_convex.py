from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.hfield.narrowphase_hfield_convex import static
from neuron_sim.contact.hfield.narrowphase_hfield_convex import reference as numpy_ref
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _prism

REFERENCE_SEGMENT = 'narrowphase_hfield_convex'
FIELDS = ('geom', 'dim', 'dist', 'pos', 'frame', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
CAND = ('cand_dist', 'cand_pos', 'cand_frame')


def scene(dtype, cap=None, cols=3):
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}
      <default><geom contype="0" conaffinity="0"/></default><asset>
      <hfield name="land" nrow="2" ncol="{cols}" size="1 .5 .25 .5"/>
      <mesh name="rock" vertex="-.49 -.32 -.21  .45 -.4 -.24  .52 .39 -.16
                                 -.38 .46 -.19  -.24 -.25 .28  .33 .28 .31"/></asset>
      <worldbody><geom name="hill" type="hfield" hfield="land"/>
      <geom name="plane" type="plane" size="1 1 .1" pos="0 0 -4"/>
      <body><freejoint/><geom name="box" type="box" size=".44 .38 .22" euler="11 17 23"/></body>
      <body><freejoint/><geom name="mesh" type="mesh" mesh="rock" euler="-12 7 31"/></body></worldbody>
      <contact><pair geom1="plane" geom2="box"/>
      <pair geom1="hill" geom2="box" friction=".9 .8 .7 .6 .5"/>
      <pair geom1="hill" geom2="mesh" solref=".03 .9" solreffriction=".02 .8"/></contact></mujoco>''')
    mjm.hfield_data[:] = np.linspace(0, 1, 2 * cols)
    for values in (mjm.geom_size, mjm.hfield_size, mjm.pair_friction, mjm.pair_solref, mjm.pair_solreffriction):
        values[:] = values.astype(dtype)
    return mjm, loader.put_model(mjm)


def simulate(dtype, cap=None, move=False, cols=3):
    mjm, model = scene(dtype, cap, cols)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, [[1, 2], [0, 2], [0, 3]])
    sources = [mujoco.MjData(mjm) for _ in range(4)]
    for state, heights in zip(sources, [(2 if move else .28, .24), (.31, 2), (2, .26), (2, 2)], strict=True):
        state.qpos[:3] = [-.07, .04, heights[0]]
        state.qpos[7:10] = [.12, -.03, heights[1]]
    sources[1].qpos[0] = .68
    sources[2].qpos[7] = .63
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    for pose in poses:
        pose.geom_xpos[:] = pose.geom_xpos.astype(dtype)
        pose.geom_xmat[:] = pose.geom_xmat.astype(dtype)
    refs = testing.staged(mjm, poses, 'mj_collision')
    data = loader.make_data(model, len(poses), dtype)
    tags = np.arange(data.cand_dist.size, dtype=dtype).reshape(data.cand_dist.shape) + 1
    matrices = np.stack([pose.geom_xmat for pose in poses]).astype(dtype)
    data = data.replace(geom_xpos=np.stack([pose.geom_xpos for pose in poses]).astype(dtype),
                        geom_xmat=matrices.reshape(data.geom_xmat.shape),
                        cand_dist=-tags, cand_pos=tags[..., None] + np.arange(3, dtype=dtype),
                        cand_frame=tags[..., None, None] + np.eye(3, dtype=dtype),
                        pair_hit=np.zeros_like(data.pair_hit))
    assert static.BINDING is numpy_ref.BINDING and static.BINDING.segment == REFERENCE_SEGMENT
    for value in vars(data).values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = run_segment(model, data, REFERENCE_SEGMENT, device='reference')
    assert result.pair_hit is data.pair_hit
    for name in CAND:
        np.testing.assert_array_equal(getattr(result, name)[:, :4], getattr(data, name)[:, :4])
    for env, ref in enumerate(refs):
        records = {}
        for solid, start in ((2, 4), (3, 8)):
            local = np.array(list(product((-1, 1), repeat=3))) * mjm.geom_size[2] if solid == 2 else mjm.mesh_vert
            verts = local @ ref.geom_xmat[solid].reshape(3, 3).T + ref.geom_xpos[solid]
            slots = [start + index for index in range(2 * (cols - 1)) if _overlap(_prism(mjm, ref, index), verts)]
            rows = [row for row in ref.contact if tuple(row.geom) == (0, solid)]
            records.update(zip(slots, rows, strict=True))
        assert len(records) == ref.ncon
        assert bool(set(records) & set(range(4, 8))) == (env == 1 or (env == 0 and not move))
        assert bool(set(records) & set(range(8, 12))) == (env in (0, 2))
        check_records(result, env, records, cap)
    return result


def check_records(result, env, records, cap):
    for slot in range(4, 12):
        got = {name: getattr(result, name)[env, slot] for name in CAND}
        if slot not in records:
            np.testing.assert_array_equal(got['cand_dist'], CONTACT_INACTIVE_DIST)
            np.testing.assert_array_equal(got['cand_pos'], 0)
            np.testing.assert_array_equal(got['cand_frame'], 0)
            continue
        row = records[slot]
        want = dict(cand_dist=row.dist, cand_pos=row.pos, cand_frame=row.frame.reshape(3, 3))
        testing.assert_fields(got, want, REFERENCE_SEGMENT, dtype=result.dtype)
    keep = list(records) if cap is None else sorted(records, key=lambda slot: records[slot].dist)[:cap]
    dropped = len(records) - len(keep)
    assert result.ncon[env] == len(keep)
    assert result.overflow_count[env, flags.counter_index('contact_overflow')] == dropped
    assert result.flags[env] == (int(dropped > 0) << flags.bit('CONTACT_OVERFLOW'))
    active = np.flatnonzero(result.contact_cand[env] >= 0)
    np.testing.assert_array_equal(result.contact_cand[env, active], keep)
    inactive = result.contact_cand[env] < 0
    np.testing.assert_array_equal(result.contact_cand[env, inactive], -1)
    np.testing.assert_array_equal(result.contact_dist[env, inactive], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(result.contact_pos[env, inactive], 0)
    np.testing.assert_array_equal(result.contact_frame[env, inactive], 0)
    for index, slot in zip(active, keep, strict=True):
        row = records[slot]
        want = {'contact_' + name: getattr(row, name) for name in FIELDS}
        want['contact_frame'] = row.frame.reshape(3, 3)
        got = {name: getattr(result, name)[env, index] for name in want}
        testing.assert_fields(got, want, REFERENCE_SEGMENT, dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cols', [2, 3])
def test_mixed_isolation(dtype, cols):
    before = simulate(dtype, cols=cols)
    after = simulate(dtype, move=True, cols=cols)
    assert before.ncon[0] > after.ncon[0] > 0
    for name in CAND:
        np.testing.assert_array_equal(getattr(before, name)[0, 8:], getattr(after, name)[0, 8:])
    for name in static.BINDING.writes:
        np.testing.assert_array_equal(getattr(before, name)[1:], getattr(after, name)[1:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cap', [0, 2])
def test_overflow(dtype, cap):
    result = simulate(dtype, cap)
    assert result.ncon[0] == cap
    assert result.overflow_count[0, flags.counter_index('contact_overflow')] > 0


def test_window_layout():
    mjm, model = scene(np.float64, cols=4)
    _, intervals, rows = static.tables(model)
    assert [tuple(row[:2]) for row in rows] == [(0, 2), (0, 3)]
    for (_, width), row in zip(intervals, rows, strict=True):
        window = row[-1]
        assert window is not None and width == 2 * window[0] * window[1]
    source = mujoco.MjData(mjm)
    source.qpos[:3] = [-.07, .04, .28]
    source.qpos[7:10] = [.12, -.03, .24]
    data = loader.put_data(mjm, testing.staged(mjm, [source], 'mj_kinematics'), model)
    result = run_segment(model, data, REFERENCE_SEGMENT, device='reference')
    for name in static.BINDING.writes:
        value = getattr(result, name)
        assert value.shape == getattr(data, name).shape
        if value.dtype.kind == 'f':
            assert np.isfinite(value).all(), name
    layout = make_contact_layout(model)
    assert result.cand_dist.shape == (1, layout.ncand) and result.contact_dist.shape == (1, layout.ncon_max)


def test_nonzero_margin():
    mjm, _ = scene(np.float64)
    mjm.pair_margin[:] = .01
    model = loader.put_model(mjm)
    with pytest.raises(NotImplementedError, match='zero margin'):
        run_segment(model, loader.make_data(model, 1), REFERENCE_SEGMENT, device='reference')


def test_no_family():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 1)
    assert run_segment(model, data, REFERENCE_SEGMENT, device='reference') is data


SEGMENT = static.BINDING.segment
KINDS = ('flat', 'slope', 'tetra')


@pytest.fixture(params=KINDS)
def xml(request, tmp_path):
    kind = request.param
    terrain = ('ncol="2" size="1 1 1 1"' if kind == 'flat' else
               'ncol="3" size="1 .5 .25 .5" elevation=".6 .8 1 0 .2 .4"')
    solid = {'flat': 'type="box" size=".5 .375 .25"',
             'slope': 'type="box" size=".44 .38 .22" euler="11 17 23"',
             'tetra': 'type="mesh" mesh="rock" euler="-12 7 31"'}[kind]
    path = tmp_path / f'{kind}.xml'
    path.write_text(f'''<mujoco><asset><hfield name="land" nrow="2" {terrain}/>
      <mesh name="rock" vertex="-.49 -.32 -.21  .45 -.4 -.24  .52 .39 -.16  -.24 -.25 .28"/>
      </asset><worldbody><geom type="hfield" hfield="land"/>
      <body pos="-.07 .04 {'.125' if kind == 'flat' else '.28'}"><freejoint/><geom {solid}/></body>
      </worldbody></mujoco>''')
    return path


def _poses(mjm, positions):
    sources = []
    for position in positions:
        state = mujoco.MjData(mjm)
        state.qpos[:3] = position
        sources.append(state)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    model = loader.put_model(mjm)
    return model, loader.put_data(mjm, poses, model, np.float32), poses


def _compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    got = {name: getattr(actual, name) for name in static.BINDING.writes}
    want = {name: getattr(expected, name) for name in got}
    _testing.assert_kernel_fields(SEGMENT, '*', got, want)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(128, 1), (256, 2)])
def test_fields(xml, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, str(xml), nenv, group, 42)


@pytest.mark.simulator
def test_padding(xml):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, str(xml))


@pytest.mark.simulator
def test_capacity(xml):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        _testing.check_capacity(SEGMENT, str(xml), group)
    with pytest.raises(_conv.CapacityError, match='ngeom=2'):
        kernel.build(loader.put_model(testing.model(xml)), 256)


@pytest.mark.compiled
def test_compile(xml):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles(SEGMENT, str(xml))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('compiled', [False, True])
def test_contacts(xml, compiled, monkeypatch, tmp_path):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = testing.model(xml)
    positions = [(0, 0, .125), (.125, -.1875, .125), (.1, -.2, .125)] if xml.stem == 'flat' else [
        (-.07, .04, .28), (.68, .04, .31), (.12, -.03, .24)]
    model, data, poses = _poses(mjm, [*positions, (2., 0., .1)])
    expected = numpy_ref.run(model, data)
    program = kernel.build(model)
    _testing.instruction_report(program)
    if compiled:
        from tests.support import compiled

        folder = tmp_path / 'artifacts'
        folder.mkdir()
        args, = program.batches(data)
        neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size
        compiled.instruction_counts(folder)
        actual = data.replace(**{name: value.reshape(128, *getattr(data, name).shape[1:])[:data.nenv]
                                 for name, value in zip(program.output_names, outputs, strict=True)})
    else:
        with _testing.simulator_only():
            actual = program.simulate(data)
    _compare(actual, expected)
    assert actual.ncon[0] > 0 and actual.ncon[-1] == 0
    references = [mjref.contacts(mjm, state) for state in testing.staged(mjm, poses, 'mj_collision')]
    result = metrics.match_contacts(mjm, references, loader.get_data(model, actual), SEGMENT,
                                    metrics.Tolerances.load(), 'kernel', np.float32, family='hfield_convex')
    errors = [item.line() for item in result.results if not item.ok]
    assert not errors, errors


@pytest.mark.simulator
def test_flat_translations(tmp_path):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    path = tmp_path / 'translations.xml'
    path.write_text('''<mujoco><asset><hfield name="land" size="1 1 1 1" nrow="2" ncol="2"/></asset>
      <worldbody><geom type="hfield" hfield="land"/><body><freejoint/>
      <geom type="box" size=".5 .375 .25"/></body></worldbody></mujoco>''')
    positions = np.random.default_rng(1).uniform([-.4, -.4, .04], [.4, .4, .22], size=(128, 3))
    model, data, _ = _poses(testing.model(path), positions)
    _compare(kernel.build(model).simulate(data), numpy_ref.run(model, data))


@pytest.mark.simulator
def test_flat_across_cells():
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="land" size="1 .5 .25 .5" nrow="2" ncol="3"/></asset>
      <worldbody><geom type="hfield" hfield="land"/><body><freejoint/>
      <geom type="box" size=".44 .38 .22"/></body></worldbody></mujoco>''')
    model, data, _ = _poses(mjm, [(0., 0., .1), (.125, -.1875, .125), (.1, -.2, .125), (.45, -.45, .15)])
    expected = numpy_ref.run(model, data)
    assert expected.ncon[2] == 4
    _compare(kernel.build(model).simulate(data), expected)


@pytest.mark.simulator
@pytest.mark.parametrize('cap', [None, 2, 0])
def test_mixed(cap):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm, model = scene(np.float32, cap)
    states = testing.states(mjm, 4, 17)
    for state, heights in zip(states, [(.28, .24), (.31, 2.), (2., .26), (2., 2.)], strict=True):
        state.qpos[:3] = [-.07, .04, heights[0]]
        state.qpos[7:10] = [.12, -.03, heights[1]]
    data = loader.put_data(mjm, testing.staged(mjm, states, 'mj_kinematics'), model, np.float32)
    data.cand_dist[:] = -.5
    data.cand_frame[:] = 17.
    data.cand_pos[:] = 23.
    data.pair_hit[:] = False
    program = kernel.build(model)
    _testing.instruction_report(program)
    kernel.sbuf_bytes(model, 4)
    actual = program.simulate(data)
    _compare(actual, numpy_ref.run(model, data))
    np.testing.assert_array_equal(actual.cand_pos[:, :4], data.cand_pos[:, :4])
    assert actual.pair_hit is data.pair_hit


@pytest.mark.simulator
def test_kernel_no_family():
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 1, np.float32)
    _compare(kernel.build(model).simulate(data), data)


@pytest.mark.simulator
def test_reject_undersized_interval(monkeypatch):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    _, model = scene(np.float32, cols=4)
    monkeypatch.setattr(static, 'hfield_convex_window', lambda *args: (1, 1))
    with pytest.raises(ValueError, match='window 1x1 requires 2 prism slots, layout provides'):
        kernel.build(model)
