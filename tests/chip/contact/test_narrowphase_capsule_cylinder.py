"""Check trn2 SBUF allocations against the binaries launched on chip.

Capture both sides of the standalone writer without re-packing contacts.
"""

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support.chip_probe import resources
from tests.solver.linesearch.test_sbuf_declared_from_compile import _address_count, _check
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import static
from neuron_sim.contact.core.contact_params import make_contact_params
from tests.support import segment_chip_measure as measure
from tests.support.segment_chip_measure import kernel_compare, metrics, mjref, runner

pytestmark = pytest.mark.chip


def _check_launch(record, segment, used):
    from neuron_sim.runtime import device as _device

    launch, = record['launches']
    assert record['executed'] == launch['executed'] == 'chip'
    assert 'sbuf_allocated' not in record and 'sbuf_allocated' not in launch
    assert _device.last_allocations() == [dict(kernel=segment, nenv=1, sbuf_allocated=used)]


def test_chip_register_allocation(monkeypatch):
    from nki.compiler import driver

    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import kernel as narrowphase_capsule_cylinder

    segment = narrowphase_capsule_cylinder.BINDING.segment
    model, data = _testing.fixture(segment, 'primitives', 1, 41)
    kernel = narrowphase_capsule_cylinder.build(model)
    readings = []
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        compiled = compile_neff(graph, options, inputs)
        folder = Path(options.artifacts_dir)
        path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        records = function['allocations']
        registers = [item for item in records if 'memorylocations' not in item]
        assert registers and all(item['Skind'] == 'register' for item in registers)
        readings.append(_address_count(records))
        return compiled

    monkeypatch.setattr(driver, '_compile_bir_to_neff', observe)
    assert kernel.sbuf_allocated is None
    peak = kernel.sbuf_peak
    for _ in range(2):
        result, record = _device.run_segment(model, data, segment)
        launch, = record['launches']
        assert readings == [kernel.sbuf_allocated]
        _check_launch(record, segment, readings[0])
        assert 0 < readings[0] <= _conv.CAPACITY
        assert narrowphase_capsule_cylinder.sbuf_bytes(model) == launch['sbuf_peak'] == record['sbuf_peak'] == peak
        np.testing.assert_array_equal(_device.read_field(result, 'ncon'),
                                      (_device.read_field(result, 'contact_cand') >= 0).sum(axis=1))


def _motion(name):
    from nki.compiler import driver

    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.com_pos import kernel as com_pos

    with patch.dict(_testing.STAGES, com_pos=('mj_kinematics',)):
        model, data = _testing.fixture('com_pos', name, 1, 41)
    kernel = com_pos.build(model)
    assert kernel.sbuf_allocated is None
    readings = []
    compile_neff = driver._compile_bir_to_neff
    def observe(graph, options, inputs):
        compiled = compile_neff(graph, options, inputs)
        readings.append(resources(Path(options.artifacts_dir)))
        return compiled
    with patch.object(driver, '_compile_bir_to_neff', observe):
        data, record = _device.run_segment(model, data, 'com_pos')
    stats, = readings
    _check_launch(record, 'com_pos', stats['sbuf_bytes_per_partition'])
    assert model._tables[(_device.__name__, 'com_pos', data.nenv, kernel.G)][0] is not None
    _check(kernel, stats)
    return model, data, kernel, stats


@pytest.mark.parametrize('order', [('pendula', 'humanoid'), ('humanoid', 'pendula')])
def test_reverse_and_repeat(order):
    from nki import _config

    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.rigid.core.com_pos import kernel as com_pos

    builds = [_motion(name) for name in order]
    first, other = (item[2] for item in builds)
    assert first.shapes != other.shapes and first.sbuf_peak != other.sbuf_peak
    assert replace(first, shapes=other.shapes).sbuf_allocated is None
    assert replace(first, function=other.function).sbuf_allocated is None
    assert replace(first).sbuf_estimate == first.sbuf_estimate
    assert replace(first).sbuf_allocated == first.sbuf_allocated
    with _config.neuron_cc_flags('--optlevel=1'):
        assert first.sbuf_allocated is None
    with (patch.object(_conv, '_allocated_bytes', side_effect=AssertionError),
          patch.object(_device, '_compile', side_effect=AssertionError)):
        for model, data, kernel, stats in (*reversed(builds), builds[0]):
            _check(kernel, stats)
            result, record = _device.run_segment(model, data, 'com_pos')
            assert result is data and record['executed'] == 'chip'
            _check_launch(record, 'com_pos', stats['sbuf_bytes_per_partition'])
            assert record['sbuf_peak'] == com_pos.sbuf_bytes(model)


NAME = static.BINDING.segment
FIELDS = ('dist', 'pos', 'frame')
ENVIRONMENTS = (32, 91)
TOLS = metrics.Tolerances.load().for_model('primitives')


def _compiled(model, data, folder):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import kernel as entry

    with pytest.MonkeyPatch.context():
        from tests.support import compiled
    kernel = entry.build(model)
    args, = kernel.batches(data)
    neff, arrays = compiled.compile_trn2(kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    updates = {}
    for name, array in zip(kernel.writes, arrays, strict=True):
        host = getattr(data, name)
        updates[name] = array.reshape(128, *host.shape[1:])[:data.nenv].astype(host.dtype)
    return loader.get_data(model, data.replace(**updates)), dict(neff_bytes=size, ops=compiled.instruction_counts(folder))


def _execute(case, adapter):
    runs, log = {}, {}
    for label, device in [('reference64', 'reference'), ('reference32', 'reference'), ('nki', 'sim'), ('chip', 'trn'),
                          ('repeat', 'trn')]:
        got, blocked = runner.execute(adapter, case, 'float64' if label == 'reference64' else 'float32', device)
        assert not blocked
        launch = copy.deepcopy(adapter.launcher.last_run())
        assert launch['execution'] == {'trn': 'chip', 'sim': 'simulator', 'reference': 'reference'}[device]
        if device == 'trn':
            assert launch['uploads'] and launch['launches']
            assert all(row['executed'] == 'chip' for row in launch['launches'])
            launch['sha256'] = {key: hashlib.sha256(got[key].tobytes()).hexdigest() for key in adapter.outputs}
        log[label] = launch
        runs[label] = {key: got[key] for key in adapter.outputs}
    assert log['chip']['sha256'] == log['repeat']['sha256']
    runs.pop('repeat')
    model = adapter.put_model(case.mjm_e)
    data = adapter.put_data(case.mjm_e, case.inputs, model, np.dtype('float32'))
    with TemporaryDirectory() as folder:
        runs['trn2'], log['trn2'] = _compiled(model, data, folder)
    geom = make_contact_params(model).geom
    for output in runs.values():
        np.testing.assert_array_equal(output['ncon'], (output['contact_cand'] >= 0).sum(axis=1))
        env, slot = np.nonzero(output['contact_cand'] >= 0)
        source = output['contact_cand'][env, slot]
        np.testing.assert_array_equal(output['contact_geom'][env, slot], geom[source])
        for key in FIELDS:
            np.testing.assert_array_equal(output['contact_' + key][env, slot], output['cand_' + key][env, source])
        for name in adapter.outputs:
            assert np.isfinite(output[name]).all(), name
    return runs, log, data


def _layout(model):
    layout = make_contact_layout(model)
    group = next(item for item in layout.families if item.name == 'capsule_cylinder')
    params = make_contact_params(model)
    pairs = layout.pair_geom[group.pairs]
    width, rest = divmod(group.slots.stop - group.slots.start, len(pairs))
    assert not rest
    table = {}
    for index, pair in enumerate(pairs):
        start = group.slots.start + index * width
        for slot in range(start, start + width):
            table[slot] = dict(pair=group.pairs.start + index, geom=pair.tolist(), interval=[start, start + width],
                               **{key: getattr(params, key)[slot] for key in ('margin', 'gap', 'includemargin', 'dim')})
    return table


def _snapshot(output, env, table):
    def record(prefix, slot, source, geom, valid):
        return dict(slot=slot, source=source, geom=geom, valid=bool(valid),
                    **{key: output[prefix + key][env, slot].tolist() for key in FIELDS})

    before = [record('cand_', slot, slot, info['geom'], output['cand_dist'][env, slot] != CONTACT_INACTIVE_DIST)
              for slot, info in table.items()]
    after = []
    for slot, source in enumerate(output['contact_cand'][env]):
        geom = output['contact_geom'][env, slot].tolist()
        if source in table or slot in table or any(geom == info['geom'] for info in table.values()):
            after.append(record('contact_', slot, int(source), geom, source >= 0))
    status = {key: output[key][env].tolist() for key in ('ncon', 'flags', 'overflow_count')}
    return dict(before=before, after=after, **status)


def _active(rows):
    return [row for row in rows if row['valid']]


def _same(left, right):
    for key in FIELDS:
        floor, tol = TOLS.lookup(NAME, 'contact_' + key, 'chip')
        if not np.all(metrics.scaled(right[key], left[key], floor) <= tol):
            return False
    return True


def _compare(reference, observed):
    left, right = _active(reference), _active(observed)

    def identity(row):
        return tuple(row['geom'])

    counts = Counter(map(identity, left)) != Counter(map(identity, right))
    sources = Counter((identity(row), row['source']) for row in left) != Counter(
        (identity(row), row['source']) for row in right)
    mapping, failed, ambiguous = [], False, False
    for pair in sorted(set(map(identity, left + right))):
        expected = [row for row in left if identity(row) == pair]
        actual = [row for row in right if identity(row) == pair]
        matches = [order for order in permutations(actual) if len(expected) == len(actual)
                   and all(_same(first, second) for first, second in zip(expected, order, strict=True))]
        failed |= not matches
        ambiguous |= len(matches) > 1
        mapping.append(dict(geom=pair, reference=[row['slot'] for row in expected],
                            alternatives=[[row['slot'] for row in order] for order in matches]))
    reordered = any(item['alternatives'] and item['reference'] != item['alternatives'][0] for item in mapping)
    return dict(count_changed=len(left) != len(right), pair_counts_changed=counts, source_changed=sources,
                set_failed=failed, ambiguous=ambiguous, mapping=mapping,
                order_only=bool(reordered and not (failed or ambiguous or sources or counts)))


def _trace(reference, observed):
    comparisons = {stage: _compare(reference[stage], observed[stage]) for stage in ('before', 'after')}
    for stage, result in comparisons.items():
        left = {row['slot']: row for row in reference[stage]}
        right = {row['slot']: row for row in observed[stage]}
        slots = left.keys() | right.keys()
        result['different_slots'] = sorted(slot for slot in slots if left.get(slot) != right.get(slot))
    comparisons['first_difference'] = next((stage for stage in ('before', 'after')
                                            if comparisons[stage]['different_slots']), None)
    return comparisons


def _rotation(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def _scan(case, targets):
    rng = np.random.default_rng(147)
    states, labels = [], []
    for env, pair in targets.items():
        first, second = pair
        base = case.inputs[env]
        delta = base.geom_xpos[second] - base.geom_xpos[first]
        direction = delta / np.linalg.norm(delta)
        axis = np.cross(direction, base.geom_xmat[first].reshape(3, 3)[:, 2])
        axis /= np.linalg.norm(axis)
        rotations = rng.normal(size=(8, 4))
        rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
        variants = [('gap', shift) for shift in np.linspace(-.01, .01, 21)]
        variants += [('angle', angle) for angle in np.linspace(-.15, .15, 21)]
        variants += [('common', quat) for quat in rotations]
        for kind, value in variants:
            state = copy.copy(base)
            if kind == 'gap':
                state.geom_xpos[second] += value * direction
            elif kind == 'angle':
                quat = np.empty(4)
                mujoco.mju_axisAngle2Quat(quat, axis, value)
                state.geom_xmat[first] = (_rotation(quat) @ base.geom_xmat[first].reshape(3, 3)).ravel()
            else:
                rotation = _rotation(value)
                state.geom_xpos[second] = state.geom_xpos[first] + rotation @ delta
                for geom in pair:
                    state.geom_xmat[geom] = (rotation @ base.geom_xmat[geom].reshape(3, 3)).ravel()
            mujoco.mj_collision(case.mjm_e, state)
            states.append(state)
            labels.append(dict(env=env, geom=pair, kind=kind, value=value))
    return replace(case, inputs=states, nenv=len(states)), labels


def _reference(model, state, single, runs, index, table):
    state = copy.copy(state)
    if single:
        mjref.round_data_f32(state)
    mujoco.mj_collision(model, state)
    contacts = mjref.contacts(model, state)
    pairs = sorted({tuple(info['geom']) for info in table.values()})
    keep = [idx for idx, pair in enumerate(contacts['geom']) if tuple(pair) in pairs]
    result = {'indices': keep, 'contacts': {key: contacts[key][keep] for key in (*FIELDS, 'geom', 'includemargin')}}
    replay = None
    if single:
        source = metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts)
        replay = [source]
        result['replay'] = []
        for pair in pairs:
            alternative = source(*pair)
            if alternative is not None:
                alternative = {key: alternative[key] for key in (*FIELDS, 'geom', 'includemargin')}
            result['replay'].append(dict(geom=pair, records=alternative))
    for label, output in runs.items():
        if single == (label == 'reference64'):
            continue
        names = ['contact_' + name for name in (*FIELDS, 'geom', 'includemargin')]
        got = {key: output[key][index:index + 1] for key in names}
        dtype = got['contact_dist'].dtype
        match = metrics.match_contacts(model, [contacts], got, NAME, TOLS, dtype.name, dtype,
                                       family='capsule_cylinder', pointwise=True, replay=replay)
        result[label] = dict(ok=all(item.ok for item in match.results), lines=[item.line() for item in match.results],
                             replay=match.replay, boundary=match.boundary, slots=list(match.slot_to_mj[0].items()))
    return result


def _batch(case, adapter, labels, table):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import kernel as entry

    runs, log, data = _execute(case, adapter)
    rounded = mjref.round_model_f32(case.mjm_e)
    rounded.opt.ccd_tolerance = float(np.float32(rounded.opt.ccd_tolerance))
    rows = []
    for index, label in labels:
        state = case.inputs[index]
        snapshots = {key: _snapshot(output, index, table) for key, output in runs.items()}
        traces = {key: _trace(snapshots['reference32'], snapshots[key]) for key in ('chip', 'nki', 'trn2')}
        inputs = {key: getattr(data, key)[index] for key in entry.BINDING.reads if not key.startswith('geom_')}
        rows.append(dict(**label, index=index, xpos=state.geom_xpos, xmat=state.geom_xmat, inputs32=inputs,
                         outputs=snapshots,
                         vs_reference32=traces, c64=_reference(case.mjm_e, state, False, runs, index, table),
                         c32=_reference(rounded, state, True, runs, index, table)))
    integers = {}
    for label in ('chip', 'nki', 'trn2'):
        integers[label] = {key: np.argwhere(runs[label][key] != runs['reference32'][key]) for key in adapter.outputs
                           if runs['reference32'][key].dtype.kind in 'iub'}
    return dict(launches=log, samples=rows, integer_mismatches=integers), runs


def _generate():
    from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import kernel as entry

    seg = measure.reference_segment(NAME)
    plan = next(measure.plans(seg, 'primitives', 128, 0))
    case = runner.build_case(seg, plan['model'], plan['xml'], variant=plan['variant'], nenv=128, seed=0, group=0)
    adapter = measure.ResidentAdapter(str(measure.ROOT))
    adapter.outputs = list(entry.BINDING.writes)
    model = adapter.put_model(case.mjm_e)
    table = _layout(model)
    base, runs = _batch(case, adapter, [(env, dict(env=env)) for env in ENVIRONMENTS], table)
    targets = {}
    for row in base['samples']:
        pairs = {tuple(item['geom']) for item in _active(row['outputs']['reference32']['before'])}
        pair, = pairs
        targets[row['env']] = list(pair)
        row['geom'] = list(pair)
    rules, raw = {}, {}
    for prefix in ('cand_', 'contact_'):
        for suffix in FIELDS:
            name = prefix + suffix
            signed = TOLS._entry(case.key, name, 'chip')
            rules[name] = dict(chip=signed, effective=TOLS.lookup(case.key, name, 'chip'),
                               origin='chip' if signed else 'kernel fallback; pending review')
            actual, numpy_ref = runs['chip'][name], runs['reference32'][name]
            raw[name] = [[idx, actual[idx], numpy_ref[idx]]
                         for idx in zip(*np.nonzero(actual != numpy_ref), strict=True)]
    official = kernel_compare.kernel_vs_reference(case, runs['chip'], runs['reference32'], TOLS, 'chip')
    scan_case, labels = _scan(case, targets)
    scan, _ = _batch(scan_case, adapter, enumerate(labels), table)
    mjm = case.mjm_e
    return dict(plan=plan, segment=NAME, key=case.key, table=table, geom_size=mjm.geom_size, geom_type=mjm.geom_type,
                geom_names=[mjm.geom(index).name for index in range(mjm.ngeom)],
                c32_rounding='mjref.round_model_f32 + float32 ccd_tolerance; mjref.round_data_f32 before mj_collision',
                scan_axes=('gap: cylinder shift along centers (m); angle: capsule about centerline cross capsule Z '
                           '(rad); common: unit wxyz about capsule center'),
                geom_rbound=mjm.geom_rbound, geom_margin=mjm.geom_margin, geom_gap=mjm.geom_gap,
                options={name: getattr(mjm.opt, name) for name in ('ccd_iterations', 'ccd_tolerance', 'disableflags',
                                                                    'enableflags')},
                rules=rules, raw_index_chip_reference=raw, official=[vars(item) for item in official],
                official_fields=kernel_compare.direct_fields(seg, case.cand_only, case.undeclared),
                base=base, scan_seed=147, scan=scan)


def _json(value):
    return json.dumps(value, default=lambda item: item.tolist(), allow_nan=False, ensure_ascii=False, indent=1)


def capture_current():
    """Share only serialized records within one test module, never a live adapter."""
    with pytest.MonkeyPatch.context() as monkeypatch, measure.harness_path():
        monkeypatch.setattr(launcher, '_last_run', None)
        return json.loads(_json(_generate()))


@pytest.fixture(scope='module')
def record():
    return capture_current()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('batch', ['base', 'scan'])
def test_integer_fields(record, batch):
    for mismatches in record[batch]['integer_mismatches'].values():
        assert 'contact_cand' in mismatches and 'ncon' in mismatches
        assert not any(mismatches.values()), mismatches


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('batch', ['base', 'scan'])
def test_mapping(record, batch):
    for row in record[batch]['samples']:
        for output in row['outputs'].values():
            sources = {item['slot']: item for item in _active(output['before'])}
            assert output['ncon'] >= len(sources)
            assert sorted(item['source'] for item in _active(output['after'])) == sorted(sources)
            for item in _active(output['after']):
                assert all(item[key] == sources[item['source']][key] for key in (*FIELDS, 'geom'))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('batch', ['base', 'scan'])
def test_reference(record, batch):
    for row in record[batch]['samples']:
        assert row['c64']['reference64']['ok'], (row['index'], row['c64'])
        for label in ('reference32', 'chip', 'trn2', 'nki'):
            result = row['c32'][label]
            assert result['lines'] and result['ok'], (row['index'], label, result)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('env', ENVIRONMENTS)
def test_neighborhood(record, env):
    rows = [item for item in record['scan']['samples'] if item['env'] == env]
    for kind in ('gap', 'angle'):
        assert len({item['value'] for item in rows if item['kind'] == kind}) >= 21
    rotations = [item['value'] for item in rows if item['kind'] == 'common']
    assert len(rotations) >= 8
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1)
    assert {sum(pair == row['geom'] for pair in row['c64']['contacts']['geom']) for row in rows} >= {0, 1, 2}


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('mutation', ['swap', 'position', 'delete', 'neighbor', 'duplicate'])
def test_isolated_mutations(record, mutation):
    original = _active(record['base']['samples'][0]['outputs']['reference32']['before'])
    changed = copy.deepcopy(original)
    first, second = changed
    if mutation == 'swap':
        for key in FIELDS:
            first[key], second[key] = second[key], first[key]
    elif mutation == 'position':
        first['pos'], second['pos'] = second['pos'], first['pos']
    elif mutation == 'delete':
        second['valid'] = False
    elif mutation == 'neighbor':
        second['geom'] = record['table'][str(second['source'] + 1)]['geom']
    else:
        for key in FIELDS:
            second[key] = first[key]
        original = copy.deepcopy(changed)
    result = _compare(original, changed)
    assert result['order_only'] == (mutation == 'swap')
    assert result['count_changed'] == (mutation == 'delete')
    assert result['source_changed'] == (mutation in ('delete', 'neighbor'))
    assert result['set_failed'] == (mutation in ('position', 'delete', 'neighbor'))
    assert result['ambiguous'] == (mutation == 'duplicate')
