"""Reproduce raw candidate frames, not a replacement for level 3.

Check the production segment against same-pose C contacts.
"""

import copy
import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import static
from neuron_sim.contact.core.contact_params import make_contact_params
from tests.support import compiled
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

SEGMENT = static.BINDING.segment
FIELDS = static.BINDING.writes
ENV, SLOT = 105, 156
BACKENDS = ('reference64', 'reference32', 'nki', 'trn2', 'chip')


def _public():
    spec = chip_measure.segments.get(SEGMENT)
    plan, = chip_measure.runner.plan_cases(spec, ['primitives'], nenv=128, seed=0, groups=1)
    assert Path(plan['xml']).name == 'primitives.xml' and plan['group'] == 0
    case = chip_measure.runner.build_case(spec, plan['model'], plan['xml'], variant=plan['variant'],
                                          nenv=plan['nenv'], seed=plan['seed'], group=plan['group'])
    assert not case.extras
    return case


def _identity(model):
    layout = make_contact_layout(model)
    family, = [item for item in layout.families if item.slots.start <= SLOT < item.slots.stop]
    assert 'narrowphase_' + family.name == SEGMENT
    slots, pairs = family.slots, family.pairs
    assert slots.stop - slots.start == pairs.stop - pairs.start
    index = pairs.start + SLOT - slots.start
    geom = layout.pair_geom[index].tolist()
    params = make_contact_params(model)
    np.testing.assert_array_equal(params.geom[slots], layout.pair_geom[pairs])
    same = np.flatnonzero(np.all(params.geom == geom, axis=1)).tolist()
    return dict(family=family.name, slots=[slots.start, slots.stop], pairs=[pairs.start, pairs.stop],
                slot=SLOT, pair=index, geom=geom, same_pair_slots=same, interval=[SLOT, SLOT + 1])


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _neighbors(case, geom):
    base = case.inputs[ENV]
    first, second = geom
    offset = base.geom_xpos[second] - base.geom_xpos[first]
    direction = offset / np.linalg.norm(offset)
    states, sources = [], []
    rng = np.random.default_rng(146)
    for kind, values in [('gap_m', np.linspace(-.01, .03, 21)), ('angle_rad', np.linspace(-.1, .1, 21)),
                         ('common_wxyz', rng.normal(size=(8, 4)))]:
        for value in values:
            state = copy.copy(base)
            matrices = state.geom_xmat.reshape(-1, 3, 3)
            if kind == 'gap_m':
                state.geom_xpos[second] += direction * value
            elif kind == 'angle_rad':
                rotation = _rotation(np.array([np.cos(value / 2), np.sin(value / 2), 0., 0.]))
                matrices[second] = rotation @ matrices[second]
            else:
                value = value / np.linalg.norm(value)
                rotation = _rotation(value)
                state.geom_xpos[second] = state.geom_xpos[first] + rotation @ offset
                matrices[geom] = rotation @ matrices[geom]
            for side in geom:
                body = case.mjm_e.geom_bodyid[side]
                state.xpos[body] = state.geom_xpos[side]
                state.xmat[body] = state.geom_xmat[side]
                state.xipos[body] = state.geom_xpos[side]
                state.ximat[body] = state.geom_xmat[side]
            states.append(state)
            sources.append({'parent_env': ENV, kind: value.tolist()})
    return replace(case, inputs=states, nenv=len(states)), sources, direction.tolist()


def _compiled(adapter, case, model):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import kernel as entry

    data = adapter.put_data(case.mjm_e, case.inputs, model, np.float32)
    kernel = entry.build(model)
    args, = kernel.batches(data)
    compiler = compiled.namespace()
    with TemporaryDirectory() as folder:
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler['instruction_counts'](folder)
    fields = {name: value.reshape(128, *getattr(data, name).shape[1:])[:case.nenv]
              for name, value in zip(kernel.writes, outputs, strict=True)}
    return chip_measure.runner.decode_candidates(fields, adapter.candidate_table(model), case.nenv), counts


class Capture(chip_measure.ResidentAdapter):
    outputs = FIELDS

    def get_data(self, model, data):
        from neuron_sim.runtime import device as _device

        if self.launcher.last_run()['device'] == 'trn':
            assert isinstance(data, _device.DeviceData)
        return super().get_data(model, data)


def _run(adapter, case, model):
    from tests.support import kernel_contract_checks as _testing

    outputs, measurement = {}, {}
    for name, device in [('chip', 'trn'), ('repeat', 'trn'), ('reference64', 'reference'), ('reference32', 'reference'),
                         ('nki', 'sim')]:
        dtype = 'float64' if name == 'reference64' else 'float32'
        if device == 'sim':
            with _testing.simulator_only():
                got, blocked = chip_measure.runner.execute(adapter, case, dtype, device)
        else:
            got, blocked = chip_measure.runner.execute(adapter, case, dtype, device)
        assert not blocked and case.cand_only
        record = adapter.launcher.last_run()
        assert record['execution'] == {'sim': 'simulator', 'trn': 'chip', 'reference': 'reference'}[device]
        measurement[name] = {key: record[key] for key in ('device', 'execution', 'kernel')}
        if device == 'trn':
            launch, = record['launches']
            assert (launch['kernel'], launch['executed'], launch['nenv']) == (SEGMENT, 'chip', case.nenv)
            assert record['uploads'] > 0 and record['bytes_in'] > 0 and launch['seconds'] > 0
            measurement[name].update(uploads=record['uploads'], bytes_in=record['bytes_in'],
                                     launch={key: value for key, value in launch.items() if key != 'seconds'})
        outputs[name] = {key: got[key] for key in got if key in FIELDS or key.startswith('contact_')}
    for field in FIELDS:
        assert outputs['chip'][field].tobytes() == outputs['repeat'][field].tobytes()
    del outputs['repeat']
    outputs['trn2'], counts = _compiled(adapter, case, model)
    measurement['trn2'] = dict(simulate_compiled=True, opcodes=counts, target='trn2')
    for name, got in outputs.items():
        for field in FIELDS:
            assert got[field].dtype == (np.float64 if name == 'reference64' else np.float32)
            assert np.isfinite(got[field]).all()
    return outputs, measurement


def _reference(case, single):
    model = chip_measure.mjref.round_model_f32(case.mjm_e) if single else case.mjm_e
    if single:
        model.opt.ccd_tolerance = float(np.float32(model.opt.ccd_tolerance))
    expected, replay = [], []
    for original in case.inputs:
        state = copy.copy(original)
        if single:
            chip_measure.mjref.round_data_f32(state)
        mujoco.mj_collision(model, state)
        contacts = chip_measure.mjref.contacts(model, state)
        expected.append(contacts)
        if single:
            replay.append(chip_measure.metrics.replay32_source(model, state.geom_xpos.copy(), state.geom_xmat.copy(),
                                                               contacts))
    return model, expected, replay


def _match(case, reference, got, tols):
    model, expected, replay = reference
    dtype = got['cand_dist'].dtype
    return chip_measure.metrics.match_contacts(model, expected, got, case.key, tols, dtype.name, dtype,
                                               family=case.seg.contact, pointwise=True, replay=replay or None)


def _record(geom, dist, pos, frame, valid, **source):
    axes = frame.reshape(3, 3)
    return dict(geom=geom.tolist(), dist=float(dist), pos=pos.tolist(), frame=axes.tolist(), valid=bool(valid),
                seed=chip_measure.metrics.frame_seed(axes[0]) if valid else None, **source)


def _candidate(got, env, slot):
    dist = got['cand_dist'][env, slot]
    return _record(got['contact_geom'][env, slot], dist, got['cand_pos'][env, slot], got['cand_frame'][env, slot],
                   dist < CONTACT_INACTIVE_DIST, slot=slot)


def _contacts(contacts, geom):
    return [_record(pair, contacts['dist'][index], contacts['pos'][index], contacts['frame'][index],
                    contacts['active'][index], c_index=index)
            for index, pair in enumerate(contacts['geom']) if set(pair) == set(geom)]


def _compare(left, right):
    if not left or not right or not left['valid'] or not right['valid']:
        return {'kind': 'validity_change' if bool(left and left['valid']) != bool(right and right['valid'])
                else 'inactive'}
    axes = np.asarray(left['frame']), np.asarray(right['frame'])
    dots = np.sum(axes[0] * axes[1], axis=1)
    if left['geom'] != right['geom'] or left.get('slot', SLOT) != right.get('slot', SLOT):
        kind = 'identity_change'
    elif dots[0] < 0:
        kind = 'normal_reversed'
    elif left['seed'] != right['seed'] or np.any(dots[1:] < 0):
        kind = 'tangent_basis_change'
    elif any(left[key] != right[key] for key in ('dist', 'pos', 'frame')):
        kind = 'other_difference'
    else:
        kind = 'identical'
    return dict(kind=kind, dots=dots.tolist())


def _configuration(model, geom, dtype):
    cast = model.cast(dtype)
    params = make_contact_params(cast)
    opt = cast.opt
    return dict(size=cast.geom_size[geom].tolist(), margin=float(params.margin[SLOT]), gap=float(params.gap[SLOT]),
                includemargin=float(params.includemargin[SLOT]), ccd_tolerance=float(dtype(opt.ccd_tolerance)),
                ccd_iterations=int(opt.ccd_iterations), disableflags=int(opt.disableflags),
                enableflags=int(opt.enableflags))


def _pose(state, geom, dtype):
    return dict(xpos=state.geom_xpos[geom].astype(dtype).tolist(),
                xmat=state.geom_xmat[geom].reshape(2, 3, 3).astype(dtype).tolist())


def _summary(match):
    return dict(ok=all(item.ok for item in match.results), fields=[item.line() for item in match.results],
                replay=match.replay, seed_slots=[(env, slot) for env, _, slot, _ in match.seed],
                boundary=match.boundary, shallow=match.shallow)


def _one(case, reference, got, env, tols):
    model, contacts, replay = reference
    fields = {key: value[env:env + 1] for key, value in got.items()}
    match = _match(case, (model, [contacts[env]], replay[env:env + 1]), fields, tols)
    return dict(failures=[item.line() for item in match.results if not item.ok],
                c_index=match.slot_to_mj[0].get(SLOT), replay_pairs=[pair for _, pair in match.replay],
                seed_rule=any(slot == SLOT for _, _, slot, _ in match.seed))


def _frame(case, identity, outputs, refs, env, source, tols):
    geom = identity['geom']
    state = case.inputs[env]
    records, judgments, comparisons = {}, {}, {}
    contacts = {name: _contacts(ref[1][env], geom) for name, ref in refs.items()}
    for name in BACKENDS:
        got = outputs[name]
        record = _candidate(got, env, SLOT)
        records[name] = record
        record['other_valid'] = [row for slot in identity['same_pair_slots'] if slot != SLOT
                                 if (row := _candidate(got, env, slot))['valid']]
        ref = 'C64' if name == 'reference64' else 'C32'
        judgments[name] = _one(case, refs[ref], got, env, tols)
        active = [row for row in contacts[ref] if row['valid']]
        assert len(active) <= 1
        comparisons[ref + ':' + name] = _compare(active[0] if active else None, record)
    for left, right in [('reference32', 'nki'), ('nki', 'trn2'), ('trn2', 'chip'), ('reference32', 'chip')]:
        comparisons[left + ':' + right] = _compare(records[left], records[right])
    steps = ['reference32:nki', 'nki:trn2', 'trn2:chip']
    first = next((step for step in steps if comparisons[step]['kind'] not in
                  ('identical', 'inactive', 'other_difference')), None)
    return dict(env=env, source=source, pose64=_pose(state, geom, np.float64), pose32=_pose(state, geom, np.float32),
                candidates=records, contacts=contacts, match=judgments, comparisons=comparisons,
                first_branch_change=first)


def _batch(adapter, case, model, identity, sources, tols):
    outputs, execution = _run(adapter, case, model)
    start, stop = identity['slots']
    for name, got in outputs.items():
        original = adapter.put_data(case.mjm_e, case.inputs, model, got['cand_dist'].dtype)
        for field in FIELDS:
            for region in (slice(None, start), slice(stop, None)):
                np.testing.assert_array_equal(got[field][:, region], getattr(original, field)[:, region],
                                              err_msg=f'{name}: outside family {field}')
    refs = {'C64': _reference(case, False), 'C32': _reference(case, True)}
    matches = {name: _summary(_match(case, refs['C64' if name == 'reference64' else 'C32'], got, tols))
               for name, got in outputs.items()}
    assert matches['reference64']['ok'], matches['reference64']
    fields = chip_measure.kernel_compare.kernel_vs_reference(case, outputs['chip'], outputs['reference32'], tols,
                                                             'chip')
    frames = [_frame(case, identity, outputs, refs, env, source, tols) for env, source in sources.items()]
    return dict(nenv=case.nenv, execution=execution, match_contacts=matches, frames=frames,
                chip_vs_reference32=[dict(field=item.field, ok=item.ok, worst=item.worst, result=item.line())
                                     for item in fields]), outputs, refs


@cache
def _collect():
    chip_measure.adapters.need_chip()
    adapter = Capture(str(chip_measure.ROOT))
    case = _public()
    model = adapter.put_model(case.mjm_e)
    identity = _identity(model)
    geom = identity['geom']
    tols = chip_measure.metrics.Tolerances.load()
    public, outputs, refs = _batch(adapter, case, model, identity, {ENV: {'public_env': ENV}}, tols)
    neighbors, sources, direction = _neighbors(case, geom)
    sweep, _, _ = _batch(adapter, neighbors, model, identity, dict(enumerate(sources)), tols)
    direct = chip_measure.kernel_compare.direct_fields(case.seg, case.cand_only, case.undeclared)
    report = dict(segment=SEGMENT, input=case.label(), identity=identity,
                  order=[case.mjm_e.geom(side).name for side in geom], axes=['normal', 'tangent1', 'tangent2'],
                  config64=_configuration(model, geom, np.float64), config32=_configuration(model, geom, np.float32),
                  construction=dict(direction=direction, angle_axis_world=[1, 0, 0], moving_geom=geom[1],
                                    common_pivot_geom=geom[0], seed=146, quaternion='normalized iid standard normals'),
                  rule=dict(signed=tols.has_chip(), fields=direct, seed_threshold=chip_measure.segments.FRAME_SEED_Y,
                            chip_seed_exception='chip' in chip_measure.segments.BOUNDARY_LEVELS,
                            frame_floor_tol=tols.for_model(case.model).lookup(case.key, 'cand_frame', 'chip')),
                  public=public, neighborhood=sweep,
                  status='The contact-set comparison does not replace the formal kernel comparison.')
    return json.loads(json.dumps(report, default=lambda value: value.tolist(), allow_nan=False)), case, outputs, refs


@pytest.fixture(scope='module')
def capture():
    with chip_measure.harness_path():
        yield _collect()


def _check_identity(record, identity):
    assert (record['slot'], record['geom']) == (identity['slot'], identity['geom']), 'candidate source'


@pytest.mark.simulator
@pytest.mark.compiled
def test_source(capture):
    report, case, _, _ = capture
    identity = report['identity']
    assert [case.mjm_e.geom_type[index] for index in identity['geom']] == [mujoco.mjtGeom.mjGEOM_CAPSULE,
                                                                         mujoco.mjtGeom.mjGEOM_ELLIPSOID]
    assert identity['same_pair_slots'] == [SLOT]
    for batch in ('public', 'neighborhood'):
        for frame in report[batch]['frames']:
            for record in frame['candidates'].values():
                _check_identity(record, identity)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('batch', ['public', 'neighborhood'])
def test_execution_and_reference(capture, batch):
    result = capture[0][batch]
    assert result['execution']['chip'] == result['execution']['repeat']
    assert result['execution']['trn2']['opcodes']
    assert result['match_contacts']['reference64']['ok']
    assert {row['field'].split(':')[-1] for row in result['chip_vs_reference32']} == set(FIELDS)
    for frame in result['frames']:
        assert not frame['match']['reference64']['failures']
        assert set(frame['match']) == set(BACKENDS)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('key', ['gap_m', 'angle_rad', 'common_wxyz'])
def test_coverage(capture, key):
    frames = capture[0]['neighborhood']['frames']
    rows = [frame for frame in frames if key in frame['source']]
    values = np.array([frame['source'][key] for frame in rows])
    assert len(np.unique(values, axis=0)) >= (8 if key == 'common_wxyz' else 21)
    assert len({json.dumps(frame['pose32']) for frame in rows}) == len(rows)
    if key == 'common_wxyz':
        draws = np.random.default_rng(146).normal(size=values.shape)
        np.testing.assert_array_equal(values, [row / np.linalg.norm(row) for row in draws])
    if key == 'gap_m':
        assert {bool(frame['contacts']['C64']) for frame in rows} == {False, True}


@pytest.mark.simulator
@pytest.mark.compiled
def test_swapped_source(capture):
    report, _, outputs, _ = capture
    record = copy.deepcopy(report['public']['frames'][0]['candidates']['chip'])
    record['geom'] = _candidate(outputs['chip'], ENV, SLOT + 1)['geom']
    with pytest.raises(AssertionError, match='candidate source'):
        _check_identity(record, report['identity'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_deleted_contact(capture):
    _, case, outputs, refs = capture
    got = copy.deepcopy(outputs['reference64'])
    tols = chip_measure.metrics.Tolerances.load()
    assert not _one(case, refs['C64'], got, ENV, tols)['failures']
    got['cand_dist'][ENV, SLOT] = CONTACT_INACTIVE_DIST
    failures = _one(case, refs['C64'], got, ENV, tols)['failures']
    assert any('contact_set' in line for line in failures), failures


def _check_frame(record, rule):
    axes = np.array(record['frame'], dtype=np.float32)
    gram = axes @ axes.T
    actual = np.vstack([gram, np.cross(axes[0], axes[1])])
    expected = np.vstack([np.eye(3), axes[2]])
    result = chip_measure.metrics.check_array('cand_frame', actual, expected, *rule['frame_floor_tol'], np.float32)
    assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.compiled
def test_complete_frames(capture):
    report = capture[0]
    for batch in ('public', 'neighborhood'):
        for frame in report[batch]['frames']:
            for record in frame['candidates'].values():
                if record['valid']:
                    _check_frame(record, report['rule'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_damaged_frame(capture):
    report = capture[0]
    record = copy.deepcopy(report['public']['frames'][0]['candidates']['chip'])
    record['frame'][1] = record['frame'][2].copy()
    with pytest.raises(AssertionError, match='cand_frame'):
        _check_frame(record, report['rule'])


@pytest.fixture(scope='module')
def report():
    with chip_measure.harness_path():
        return _collect()[0]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('batch', ['public', 'neighborhood'])
@pytest.mark.parametrize('backend', BACKENDS)
def test_same_pose_contacts(report, batch, backend):
    result = report[batch]
    match = result['match_contacts'][backend]
    assert match['ok'], match['fields']
    reference = 'C64' if backend == 'reference64' else 'C32'
    for frame in result['frames']:
        judgment = frame['match'][backend]
        assert not judgment['failures'], (frame['source'], judgment)
        candidate = frame['candidates'][backend]
        _check_identity(candidate, report['identity'])
        assert not candidate['other_valid']
        expected = [row for row in frame['contacts'][reference] if row['valid']]
        assert candidate['valid'] == bool(expected), frame['source']
        if expected:
            assert judgment['c_index'] == expected[0]['c_index']
            _check_frame(candidate, report['rule'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_public_witness(report):
    assert report['public']['nenv'] == 128
    witness, = report['public']['frames']
    assert witness['env'] == ENV
    for reference in ('C64', 'C32'):
        contact, = witness['contacts'][reference]
        assert contact['valid'] and contact['geom'] == report['identity']['geom']
    for backend in ('nki', 'trn2', 'chip'):
        record = witness['candidates'][backend]
        normal, tangent, third = np.asarray(record['frame'], dtype=np.float32)
        seed = np.eye(3)[1 if chip_measure.metrics.frame_seed(normal) == 'y' else 2]
        expected = seed - normal * np.dot(seed, normal)
        expected /= np.linalg.norm(expected)
        result = chip_measure.metrics.check_array('cand_frame', np.stack((tangent, third)),
                                                  np.stack((expected, np.cross(normal, expected))),
                                                  *report['rule']['frame_floor_tol'], np.float32)
        assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('axis', ['gap_m', 'angle_rad'])
def test_boundary_coverage(report, axis):
    rows = [row for row in report['neighborhood']['frames'] if axis in row['source']]
    zero, = [row for row in rows if row['source'][axis] == 0]
    assert zero['pose32'] == report['public']['frames'][0]['pose32']
    assert {contact['seed'] for row in rows for contact in row['contacts']['C32'] if contact['valid']} == {'y', 'z'}
