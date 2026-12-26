"""Shared-center contact transitions. Resident wall/floor contacts of one ball."""

from copy import copy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.chip_probe import ENGINES, SIZES, resources
from tests.contact.core.test_contact_assemble import MODELS, _plane
from tests.contact.core.test_resident_contact_assemble_kernel import check, check_candidates, frames, scene
from tests.support.segment_chip_measure import harness_path, mjref, segments
from tests.support.cases.contact_assembly_chip_reference import build_reference, metrics
from tests.runtime.test_rk4_contact_frame_transport import _tied_contacts
from tests.chip.contact import test_narrowphase_sphere_sphere as chain
from tests.support import extension_case_runner
from tests.support.cases import convex_sequence as case

pytestmark = pytest.mark.chip

CASES = (*MODELS, 'split')


def inputs(name):
    if name == 'split':
        return _plane(129)
    return scene(name)[1], frames(name, 'sequence')[0]


def launch(view):
    view._data = launcher.run_segment(view._model, view._data, SEGMENT, device='trn')
    record = launcher.last_run()
    assert record['execution'] == 'chip' and not record['uploads']
    return record['launches']


def run(name, baseline=None):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    model, sample = inputs(name)
    layout = make_contact_layout(model)
    leaves = []
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        start = perf_counter()
        result = compile_neff(kernel, folder)
        seconds = perf_counter() - start
        with patch.dict(ENGINES, Unassigned='Unassigned'):
            stats = resources(Path(folder))
        assert stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated
        leaves.append(dict(kernel=kernel.segment, compile_s=seconds, emitted=kernel.instructions,
                           live_peak=kernel.live_peak, slot_bytes=kernel.sbuf_estimate,
                           build_sbuf_bytes_per_partition=kernel.sbuf_peak, **stats))
        return result

    runs = {}
    for size in SIZES:
        data = loader.make_data(model, size, np.float32)
        pose = {key: np.tile(getattr(sample, key), (size // sample.nenv,) + (1,) * (getattr(sample, key).ndim - 1))
                for key in ('geom_xpos', 'geom_xmat')}
        data = data.replace(**pose)
        view = _testing.resident_view(model, data)
        with patch.object(_device, '_compile_neff', observe):
            view._data = launcher.run_segment(model, view._data, SEGMENT, device='trn')
        first = view.read(*contact_assemble.BINDING.writes)
        check_candidates(model, first)
        if name == 'split':
            assert len(leaves) == 2 and leaves[-1]['kernel'] == '_contact_compact'
            np.testing.assert_array_equal(first['ncon'], layout.npair)
        else:
            assert len(leaves) == 1 and first['ncon'].max() > 0
            if size == 128:
                check(name, data, first)
        batches = size // 128
        order = [(leaf['kernel'], batch) for leaf in leaves for batch in range(batches)]
        times = []
        for _ in range(1000 // batches if baseline is not None else 1):
            events = launch(view)
            assert [(event['kernel'], event['batch']) for event in events] == order
            times.append([event['seconds'] * 1e6 for event in events])
        for key, value in view.read(*first).items():
            assert np.isfinite(value).all() and value.tobytes() == first[key].tobytes(), key
        if baseline is not None:
            samples = np.array(times).reshape(-1, len(leaves), batches)
            durations = np.median(samples, axis=(0, 2)).tolist()
            runs[size] = dict(launches_per_step=len(order), samples_per_leaf=len(times) * batches,
                              median_launch_us=durations, fixed_us=baseline,
                              fixed_fraction=[baseline / duration for duration in durations],
                              us_per_env_step=median(map(sum, times)) / size)
    return dict(pairs=layout.npair, candidates=layout.ncand, leaves=leaves, runs=runs)


XML = '''<mujoco>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body><freejoint/><geom type="sphere" size=".125"/></body>
    <body><freejoint/><geom type="sphere" size=".125"/></body>
  </worldbody>
</mujoco>'''
SCENES = {
    'plane_deepest': (.04, .11, .21875),
    'sphere_deepest': (.04, .11, .125),
    'planes_only': (.1, .065, .5),
    'spheres_only': (.4, .42, .18),
    'both_fit': (.08, .15, .18),
    'swap_heights': (.11, .04, .125),
    'cutoff_tie': (.09375, .09375, .1875),
    'cross_family_tie': (0, 5 / 64, 12 / 64),
    'empty': (.3, .4, .6),
    'one_plane': (.35, .075, .5),
}
SEGMENT = 'contact_assemble'
REGIONS = ['broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere', 'contact_compact']


def mixed_candidate_compaction_inputs(source, model, dtype, names):
    states = []
    for name in names:
        first, second, offset = SCENES[name]
        state = mujoco.MjData(source)
        state.qpos[:3] = (0, 0, first)
        state.qpos[7:10] = (offset, 0, second)
        mujoco.mj_kinematics(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, dtype)
    expected = []
    for index, state in enumerate(states):
        state.geom_xpos[:] = data.geom_xpos[index]
        state.geom_xmat[:] = data.geom_xmat[index].reshape(-1, 9)
        mujoco.mj_collision(source, state)
        expected.append(mjref.contacts(source, state))
    return data, expected


@harness_path()
def check_contacts(source, data, expected, got):
    chip = data.dtype == np.float32
    replay = [metrics.replay32_source(source, data.geom_xpos[index], data.geom_xmat[index].reshape(-1, 9), ref)
              for index, ref in enumerate(expected)] if chip else None
    key = segments.tolerance_key(segments.get(SEGMENT), mjm=source)
    match = metrics.match_contacts(source, expected, got, key, metrics.Tolerances.load(),
                                   'kernel' if chip else 'float64', data.dtype, params=True, replay=replay)
    failures = [result.line() for result in match.results if not result.ok]
    assert not failures, '\n'.join(failures)


def check_sources(layout, expected, got):
    valid = got['pair_hit'].astype(bool) & (got['cand_dist'] < 0)
    active = got['contact_dist'] < got['contact_includemargin']
    for index, ref in enumerate(expected):
        pairs = {tuple(pair) for pair in ref['geom'][ref['active']]}
        assert {tuple(pair) for pair in layout.pair_geom[valid[index]]} == pairs
        kept = min(len(pairs), layout.ncon_max)
        assert got['ncon'][index] == active[index].sum() == kept
        dropped = len(pairs) - kept
        assert got['flags'][index] == (int(dropped > 0) << flags.bit('CONTACT_OVERFLOW'))
        counts = np.zeros_like(got['overflow_count'][index])
        counts[flags.counter_index('contact_overflow')] = dropped
        np.testing.assert_array_equal(got['overflow_count'][index], counts)
        ids = got['contact_cand'][index, active[index]]
        assert np.all(got['contact_cand'][index, ~active[index]] == -1)
        assert len(set(ids)) == kept and np.all((0 <= ids) & (ids < layout.ncand))
        assert valid[index, ids].all()
        assert np.array_equal(layout.pair_geom[ids], got['contact_geom'][index, active[index]]), 'wrong source'
        for field in ('dist', 'pos', 'frame'):
            np.testing.assert_array_equal(got['contact_' + field][index, active[index]],
                                          got['cand_' + field][index, ids])
    return {family.name: valid[:, family.slots].sum(axis=1) for family in layout.families}


def mixed_candidate_compaction_run(source, model, dtype, names):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    layout = make_contact_layout(model)
    assert layout.npair == layout.ncand == 3
    assert layout.ncon_max == min(int(source.numeric('max_contact_points').data[0]), layout.ncand)
    data, expected = mixed_candidate_compaction_inputs(source, model, dtype, names)
    launches = []
    if dtype == np.float32:
        plan = contact_assemble.build(model, G=1)
        assert [region for leaf in plan.steps for region in leaf.regions] == REGIONS
        view = _testing.resident_view(model, data)
        for leaf in plan.steps:
            _device._launch(model, view._data, leaf, launches)
        assert len(launches) == len(plan.steps) * ((len(names) + 127) // 128)
        assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
        got = view.read(*plan.writes)
    else:
        result = launcher.run_segment(model, data, SEGMENT, device='reference')
        got = {key: getattr(result, key) for key in contact_assemble.BINDING.writes}
    check_contacts(source, data, expected, got)
    counts = check_sources(layout, expected, got)
    return got, expected, counts, launches


@pytest.fixture(scope='module')
def mixed_candidate_compaction_scene():
    source = mujoco.MjModel.from_xml_string(XML)
    return source, loader.put_model(source)


@pytest.mark.parametrize('name', SCENES)
def test_mixed(mixed_candidate_compaction_scene, name):
    for dtype in (np.float64, np.float32):
        _, (ref,), _, _ = mixed_candidate_compaction_run(*mixed_candidate_compaction_scene, dtype, [name])
        if name.endswith('_tie'):
            deepest, cutoff, other = np.argsort(ref['dist'])
            assert ref['dist'][deepest] < ref['dist'][cutoff] == ref['dist'][other]
            if name == 'cross_family_tie':
                assert set(ref['geom'][[cutoff, other], 0]) == {0, 1}


def test_tail_batch(mixed_candidate_compaction_scene):
    names = np.resize(list(SCENES), 129)
    mixed_candidate_compaction_run(*mixed_candidate_compaction_scene, np.float32, names)


def test_swapped_sources(mixed_candidate_compaction_scene):
    got, expected, _, _ = mixed_candidate_compaction_run(*mixed_candidate_compaction_scene, np.float32, ['both_fit'])
    layout = make_contact_layout(mixed_candidate_compaction_scene[1])
    ids = got['contact_cand'][0]
    assert set(layout.pair_family[ids]) == {0, 1}
    ids[:] = ids[::-1].copy()
    with pytest.raises(AssertionError, match='wrong source'):
        check_sources(layout, expected, got)


PAIRS = ((0, 1), (0, 2), (1, 2))
CONTACT_MATERIAL_SOURCE_REGIONS = ('broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere',
                                   'contact_compact')
POSES = {
    'full': (.081234567, .103456789, .18654321),
    'planes': (.09375, .09375, .5),
    'spheres': (.4, .42, .18),
    'left': (.08, .42, .5),
    'right': (.42, .08, .5),
    'positive': (.126, .126, .251),
    'empty': (.4, .4, .5),
    'tie': (.09375, .09375, .21875),
    'sphere_deeper': (.09375, .09375, .1875),
    'plane_deeper': (.0625, .0625, .21875),
}
ORDER = ('explicit', 'ordinary', 'mixed', 'explicit_swap', 'ordinary_swap', 'mixed_swap',
         'ordinary', 'explicit', 'capped')
TABLE = metrics.Tolerances.load().for_model('*')


def _reference(name, dtype, count):
    materials = ['condim="3" margin=".004" friction=".73 .003 .001"',
                 'condim="4" margin=".008" friction=".41 .009 .002"']
    overrides = ['margin=".017" friction=".91 .62 .05 .021 .012"',
                 'margin=".025" friction=".84 .52 .03 .014 .007"']
    if name.endswith('_swap'):
        materials.reverse()
        overrides.reverse()
    pairs = ''
    if not name.startswith('ordinary'):
        pairs = f'''<pair geom1="floor" geom2="a" condim="6" gap=".011" {overrides[0]}/>
                    <pair geom1="a" geom2="b" condim="6" gap=".013" {overrides[1]}/>'''
        if name.startswith('explicit'):
            pairs += '<pair geom1="floor" geom2="b" condim="6" margin=".019" friction=".81 .53 .02 .01 .006"/>'
    cap = '<custom><numeric name="max_contact_points" data="1"/></custom>' if name == 'capped' else ''
    mj_scene = mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" margin=".002" gap=".003" friction=".32 .005 .003"/>
        <body><freejoint/><geom name="a" size=".125" {materials[0]}/></body>
        <body><freejoint/><geom name="b" size=".125" {materials[1]}/></body>
      </worldbody><contact>{pairs}</contact></mujoco>''')
    states = []
    for lane in range(count):
        left, right, offset = list(POSES.values())[lane % len(POSES)]
        state = mujoco.MjData(mj_scene)
        state.qpos[:3] = (0, lane * .00123, left)
        state.qpos[7:10] = (offset, lane * .00123, right)
        states.append(state)
    return build_reference(mj_scene, states, dtype)


def _run(ref):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    if ref.entry.dtype == np.float64:
        result = numpy_ref.run(ref.model, ref.entry)
        return {key: getattr(result, key) for key in contact_assemble.BINDING.writes}, []
    plan = contact_assemble.build(ref.model, G=1)
    assert tuple(stage for leaf in plan.steps for stage in leaf.regions) == CONTACT_MATERIAL_SOURCE_REGIONS
    view = _testing.resident_view(ref.model, ref.entry)
    launches = []
    for leaf in plan.steps:
        _device._launch(ref.model, view._data, leaf, launches)
    assert len(launches) == len(plan.steps) * ((ref.entry.nenv + 127) // 128)
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
    return view.read(*plan.writes), launches


def _check(ref, got):
    layout = make_contact_layout(ref.model)
    assert layout.ncand == layout.npair == 3 and set(map(tuple, layout.pair_geom)) == set(PAIRS)
    declared = {pair: index for index, pair in enumerate(zip(ref.mjm.pair_geom1, ref.mjm.pair_geom2, strict=True))}
    np.testing.assert_array_equal(layout.pair_id, [declared.get(tuple(pair), -1) for pair in layout.pair_geom])
    margins = np.array([ref.mjm.pair_margin[declared[tuple(pair)]] if tuple(pair) in declared
                        else ref.mjm.geom_margin[pair].sum() for pair in layout.pair_geom])
    valid = got['pair_hit'] & (got['cand_dist'] < margins)
    np.testing.assert_array_equal(got['broadphase_geom'], np.where(got['pair_hit'][..., None], layout.pair_geom, -1))
    active = got['contact_dist'] < got['contact_includemargin']
    np.testing.assert_array_equal(got['ncon'], active.sum(axis=1))
    assert np.all(got['contact_cand'][~active] == -1)
    rows, slots = np.nonzero(active)
    ids = got['contact_cand'][rows, slots]
    assert np.all((0 <= ids) & (ids < layout.ncand))
    assert valid[rows, ids].all()
    for env, record in enumerate(ref.contacts):
        pairs = list(map(tuple, got['contact_geom'][env, active[env]]))
        assert len(set(pairs)) == len(pairs), 'duplicate pair'
        expected = set(map(tuple, record['geom'][record['active']]))
        assert set(map(tuple, layout.pair_geom[valid[env]])) == expected
        assert set(pairs) <= expected and len(pairs) == min(len(expected), layout.ncon_max)
        if ref.entry.dtype == np.float64 and len(expected) > layout.ncon_max:
            order = np.argsort(record['dist'], kind='stable')
            for dim in np.unique(record['dim']):
                selected = order[record['dim'][order] == dim][:np.count_nonzero(layout.contact_dim == dim)]
                assert set(map(tuple, record['geom'][selected])) <= set(pairs)
    np.testing.assert_array_equal(got['contact_geom'][active], layout.pair_geom[ids], err_msg='wrong source')
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + field][active], got['cand_' + field][rows, ids])
    dropped = ref.ncon - got['ncon']
    counts = np.zeros_like(got['overflow_count'])
    counts[:, flags.counter_index('contact_overflow')] = dropped
    np.testing.assert_array_equal(got['overflow_count'], counts)
    np.testing.assert_array_equal(got['flags'], (dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    double = ref.entry.dtype == np.float64
    match = metrics.match_contacts(ref.mjm, ref.contacts, got, 'contact_assemble', TABLE,
                                   'float64' if double else 'kernel', ref.entry.dtype.type,
                                   params=True, pointwise=double, replay=ref.replay)
    failures = [result.line() for result in match.results if not result.ok]
    assert match.results and not failures, '\n'.join(failures)


def _trace(dtype, count):
    refs = {}
    runs = []
    for name in ORDER:
        if name not in refs:
            refs[name] = _reference(name, dtype, count)
        ref = refs[name]
        got, launches = _run(ref)
        _check(ref, got)
        runs.append((name, ref, got, launches))
    return runs


@pytest.fixture(scope='module')
def traces():
    return [_trace(np.float64, len(POSES)), _trace(np.float32, 129)]


def _by_pair(got, env):
    return {tuple(got['contact_geom'][env, slot]): slot for slot in np.flatnonzero(got['contact_cand'][env] >= 0)}


@pytest.mark.parametrize('pose', POSES)
def test_same_geometry(traces, pose):
    env = list(POSES).index(pose)
    for runs in traces:
        _, base, explicit, _ = runs[0]
        for name, ref, got, _ in runs[1:-1]:
            np.testing.assert_array_equal(base.entry.geom_xpos[env], ref.entry.geom_xpos[env])
            np.testing.assert_array_equal(base.entry.geom_xmat[env], ref.entry.geom_xmat[env])
            original, current = _by_pair(explicit, env), _by_pair(got, env)
            assert current.keys() == original.keys()
            for pair, slot in current.items():
                assert explicit['contact_dist'][env, original[pair]] == got['contact_dist'][env, slot]
                if name.startswith('ordinary'):
                    for field in ('contact_friction', 'contact_dim', 'contact_includemargin'):
                        assert not np.array_equal(explicit[field][env, original[pair]], got[field][env, slot])


def test_capacity_tie(traces):
    for runs in traces:
        _, ref, got, _ = runs[-1]
        env = list(POSES).index('tie')
        assert ref.ncon[env] == 3 and np.unique(ref.contacts[env]['dist']).size == 1
        assert set(_by_pair(got, env)) in ({(0, 2), (0, 1)}, {(0, 2), (1, 2)})


@pytest.mark.parametrize('name', ['ordinary', 'explicit', 'mixed'])
def test_material_exchange(traces, name):
    for runs in traces:
        outputs = {key: got for key, _, got, _ in runs}
        before, after = outputs[name], outputs[name + '_swap']
        left, right = ((0, 1), (0, 2)) if name == 'ordinary' else ((0, 1), (1, 2))
        for field in ('contact_friction', 'contact_includemargin', 'contact_dim'):
            for source, dest in ((left, right), (right, left)):
                np.testing.assert_array_equal(before[field][0, _by_pair(before, 0)[source]],
                                              after[field][0, _by_pair(after, 0)[dest]])


@pytest.mark.parametrize('fault', ['friction', 'dim', 'includemargin', 'duplicate', 'source', 'stale'])
def test_reject_corruption(traces, fault):
    runs = traces[1]
    _, ref, original, _ = runs[2]
    bad = {key: value.copy() for key, value in original.items()}
    slots = _by_pair(bad, 0)
    target = slots[0, 1]
    if fault == 'duplicate':
        for key in bad:
            if key.startswith('contact_'):
                bad[key][0, slots[0, 2]] = bad[key][0, target]
    elif fault == 'source':
        bad['contact_cand'][0, target] = bad['contact_cand'][0, slots[1, 2]]
    elif fault == 'stale':
        ordinary = runs[1][2]
        bad['contact_friction'][0, target] = ordinary['contact_friction'][0, _by_pair(ordinary, 0)[0, 1]]
    else:
        bad['contact_' + fault][0, target] = 0
    with pytest.raises(AssertionError):
        _check(ref, bad)


def _report():
    records = []
    for name, ref, got, launches in _trace(np.float32, 129):
        layout = make_contact_layout(ref.model)
        contacts = []
        for pair, slot in _by_pair(got, 0).items():
            cand = int(got['contact_cand'][0, slot])
            fields = {field: got['contact_' + field][0, slot].tolist()
                      for field in ('dist', 'dim', 'friction', 'includemargin')}
            contacts.append(dict(geom=list(map(int, pair)), slot=int(slot), cand=cand,
                                 pair_id=int(layout.pair_id[cand]), **fields))
        records.append(dict(model=name, launches=launches, full_pose=contacts,
                            ncon=got['ncon'][:len(POSES)].tolist(),
                            sources=got['contact_cand'][:len(POSES)].tolist()))
    return dict(target='trn2', G=1, nenv=129, poses=POSES, regions=CONTACT_MATERIAL_SOURCE_REGIONS,
                ordinary_pair_id=-1,
                reference='mj_collision float32 inputs; kernel match_contacts params=True + replay32_source',
                runs=records)


CONTACT_FAMILY_HANDOFF_POSES = {
    'first': (.064, .35, .42), 'second': (.32, .08, .39),
    'spheres': (.27, .31, .17), 'planes': (.08, .05, .42),
    'mixed_first': (.06, .16, .14), 'mixed_second': (.155, .09, .21),
    'empty': (.31, .38, .5), 'tie': (0, 5 / 64, 12 / 64),
}
TRACKS = {
    'single_plane': ('first', 'spheres', 'second', 'spheres'),
    'single_sphere': ('spheres', 'second', 'spheres', 'first'),
    'full_planes': ('planes', 'mixed_first', 'planes', 'mixed_second'),
    'full_mixed': ('mixed_second', 'planes', 'mixed_first', 'planes'),
}


def _inputs(source, names, dtype):
    state = mujoco.MjData(source)
    positions = np.empty((len(names), source.ngeom, 3), dtype=dtype)
    expected = []
    for row, name in enumerate(names):
        first, second, offset = CONTACT_FAMILY_HANDOFF_POSES[name]
        origin = row / 256
        state.qpos[:3] = (origin, 0, first)
        state.qpos[7:10] = (origin + offset, 0, second)
        mujoco.mj_kinematics(source, state)
        positions[row] = state.geom_xpos
        state.geom_xpos[:] = positions[row]
        mujoco.mj_collision(source, state)
        expected.append(mjref.contacts(source, state))
    return positions, expected


def _check_exit(previous, current):
    exited = previous['valid'] & ~current['valid']
    for row, ids in enumerate(current['sources']):
        assert not np.isin(ids, np.flatnonzero(exited[row])).any(), 'stale family source'


def _contact_family_handoff_trace(dtype, nenv):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    source = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(source)
    layout = make_contact_layout(model)
    assert layout.ncand == layout.npair == 3 and layout.ncon_max == 2
    data = loader.make_data(model, nenv, dtype)
    data = data.replace(geom_xmat=np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy())
    chip = dtype == np.float32
    if chip:
        plan = contact_assemble.build(model, G=1)
        assert [region for leaf in plan.steps for region in leaf.regions] == REGIONS
        view = _testing.resident_view(model, data)
    trace_frames = []
    tracks = [(*track, 'empty', 'tie') for track in TRACKS.values()]
    for column in zip(*tracks, strict=True):
        names = np.resize(column, nenv)
        positions, expected = _inputs(source, names, dtype)
        data = data.replace(geom_xpos=positions)
        launches = []
        if chip:
            _device.write(view._data, 'geom_xpos', np.arange(nenv), positions, view._recorder)
            for leaf in plan.steps:
                _device._launch(model, view._data, leaf, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (leaf.segment, 'chip', min(128, nenv - start))
                for leaf in plan.steps for start in range(0, nenv, 128)]
            assert all(event['seconds'] > 0 for event in launches)
            got = view.read(*plan.writes)
        else:
            data = numpy_ref.run(model, data)
            got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
        check_contacts(source, data, expected, got)
        counts = check_sources(layout, expected, got)
        valid = got['pair_hit'].astype(bool) & (got['cand_dist'] < 0)
        frame = dict(valid=valid, sources=got['contact_cand'], ncon=got['ncon'], counts=counts, launches=launches)
        if trace_frames:
            _check_exit(trace_frames[-1], frame)
        if column[0] == 'tie':
            for row, ref in enumerate(expected):
                order = np.argsort(ref['dist'], kind='stable')
                deepest, left, right = order
                assert ref['dist'][deepest] < ref['dist'][left] == ref['dist'][right]
                assert set(ref['geom'][[left, right], 0]) == {0, 1}
                if not chip:
                    np.testing.assert_array_equal(got['contact_geom'][row], ref['geom'][order[:2]])
        trace_frames.append(frame)
    return trace_frames


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def trace(request):
    return _contact_family_handoff_trace(request.param, 129)


@pytest.mark.parametrize('track', TRACKS)
def test_handoff(trace, track):
    rows = slice(list(TRACKS).index(track), None, len(TRACKS))
    total = 1 if track.startswith('single') else 2
    for name, frame in zip(TRACKS[track], trace[:4], strict=True):
        spheres = int(name == 'spheres' or name.startswith('mixed'))
        assert np.all(frame['ncon'][rows] == total)
        assert np.all(frame['counts']['sphere_sphere'][rows] == spheres)
        assert np.all(frame['counts']['plane_sphere'][rows] == total - spheres)
    assert np.all(trace[4]['sources'][rows] == -1)
    assert np.all(trace[5]['ncon'][rows] == 2)


def test_stale_family_source(trace):
    previous, current = trace[:2]
    for row in (0, 1):
        stale = current['sources'].copy()
        assert previous['sources'][row, 0] != stale[row, 0] >= 0
        stale[row, 0] = previous['sources'][row, 0]
        with pytest.raises(AssertionError, match='stale family source'):
            _check_exit(previous, dict(current, sources=stale))


@pytest.mark.parametrize('nenv', [1, 7])
def test_short_batch(nenv):
    _contact_family_handoff_trace(np.float32, nenv)


ROTATING_PLANE_XML = '''<mujoco>
  <custom><numeric name="max_contact_points" data="1"/></custom>
  <worldbody>
    <geom type="plane" size="2 2 .1" contype="1" conaffinity="2"/>
    <body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body>
    <body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body>
  </worldbody>
</mujoco>'''
PIVOT = np.array([.25, -.125, .375])
NORMALS = ((.6, 0, .8), (0, .6, .8), (-.6, 0, .8), (0, -.6, .8))
HEIGHTS = (.125, .0625, .140625, .09375)
LANES = ('rotate', 'depth', 'seed_tie', 'switch')


def rotating_plane_inputs(source, model, dtype, step, count):
    states = []
    for env in range(count):
        lane = LANES[env % len(LANES)]
        normal = NORMALS[step] if lane == 'rotate' else NORMALS[0]
        first, second = .125, 1.
        if lane == 'depth':
            first = HEIGHTS[step]
        elif lane == 'seed_tie':
            normal = (0, (-1)**step * .5, np.sqrt(.75))
        elif lane == 'switch':
            normal = (0, 0, 1)
            first, second = ((.0625, .5), (.5, .5), (.5, .0625), (.0625, .0625))[step]
        state = mujoco.MjData(source)
        pivot = PIVOT + [env / 512, 0, 0]
        state.qpos[:3] = pivot + [0, 0, first]
        state.qpos[7:10] = pivot + [.5, 0, second]
        mujoco.mj_kinematics(source, state)
        state.geom_xpos[0] = pivot
        quat = np.empty(4)
        mujoco.mju_quatZ2Vec(quat, np.array(normal, dtype=float))
        mujoco.mju_quat2Mat(state.geom_xmat[0], quat)
        states.append(state)
    data = loader.put_data(source, states, model, dtype)
    expected = []
    for env, state in enumerate(states):
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(source, state)
        expected.append(mjref.contacts(source, state))
    return data, expected


@harness_path()
def verify(source, data, expected, got):
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env].reshape(-1, 9), ref)
                  for env, ref in enumerate(expected)]
        expected = _tied_contacts(expected, got)
    key = segments.tolerance_key(segments.get('contact_assemble'), mjm=source)
    match = metrics.match_contacts(source, expected, got, key, metrics.Tolerances.load(),
                                   'kernel' if replay else 'float64', data.dtype, params=True, replay=replay)
    failures = [result.line() for result in match.results if not result.ok]
    assert not failures, '\n'.join(failures)
    return {result.field: float(result.err / result.tol) for result in match.results if result.tol}


def rotating_plane_run(source, model, dtype, count):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    layout = make_contact_layout(model)
    assert layout.ncand == 2 and layout.ncon_max == 1
    trace_frames, launches = [], []
    for step in range(len(NORMALS)):
        data, expected = rotating_plane_inputs(source, model, dtype, step, count)
        if dtype == np.float32:
            if not step:
                plan = contact_assemble.build(model, G=1)
                assert [region for leaf in plan.steps for region in leaf.regions] == [
                    'broadphase', 'narrowphase_plane_sphere', 'contact_compact']
                view = _testing.resident_view(model, data)
            else:
                for name in ('geom_xpos', 'geom_xmat'):
                    _device.write(view._data, name, np.arange(count), getattr(data, name), view._recorder)
            events = []
            for leaf in plan.steps:
                _device._launch(model, view._data, leaf, events)
            assert len(events) == len(plan.steps) * ((count + 127) // 128)
            assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in events)
            launches.append(events)
            got = view.read(*plan.writes)
        else:
            result = launcher.run_segment(model, data, 'contact_assemble', device='reference')
            got = {name: getattr(result, name) for name in contact_assemble.BINDING.writes}
        verify(source, data, expected, got)
        check_sources(layout, expected, got)
        trace_frames.append((data, expected, got))
    return trace_frames, launches


@pytest.fixture(scope='module')
def rotating_plane_scene():
    source = mujoco.MjModel.from_xml_string(ROTATING_PLANE_XML)
    return source, loader.put_model(source)


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def sequence(rotating_plane_scene, request):
    return rotating_plane_run(*rotating_plane_scene, request.param, len(LANES))[0]


@pytest.mark.parametrize('lane', [0, 1])
def test_refresh(sequence, lane):
    refs = [expected[lane] for _, expected, _ in sequence]
    assert all(ref['geom'].tolist() == [[0, 1]] for ref in refs)
    for before, after in zip(refs[:-1], refs[1:], strict=True):
        assert not np.array_equal(before['pos'], after['pos'])
        assert np.array_equal(before['dist'], after['dist']) == (lane == 0)
        assert np.array_equal(before['frame'][:, :3], after['frame'][:, :3]) == (lane == 1)


def test_switch_and_cutoff(sequence):
    assert [got['contact_cand'][3, 0] for _, _, got in sequence[:3]] == [0, -1, 1]
    data, expected, got = sequence[-1]
    assert expected[3]['dist'][0] == expected[3]['dist'][1] < 0
    if data.dtype == np.float64:
        np.testing.assert_array_equal(got['contact_geom'][3, 0], expected[3]['geom'][0])


@pytest.mark.parametrize('lane,field', [(0, 'frame'), (0, 'pos'), (1, 'dist'), (1, 'pos')])
def test_reject_stale(rotating_plane_scene, sequence, lane, field):
    name = 'contact_' + field
    data, expected, got = sequence[1]
    stale = got[name].copy()
    stale[lane] = sequence[0][2][name][lane]
    with pytest.raises(AssertionError, match=name):
        verify(rotating_plane_scene[0], data, expected, {**got, name: stale})


def test_reject_stale_tangents(rotating_plane_scene, sequence):
    data, expected, got = sequence[1]
    stale = got['contact_frame'].copy()
    stale[0, 0, 1:] = sequence[0][2]['contact_frame'][0, 0, 1:]
    with pytest.raises(AssertionError, match='contact_frame'):
        verify(rotating_plane_scene[0], data, expected, dict(got, contact_frame=stale))


@harness_path()
def test_seed_choices(rotating_plane_scene, sequence):
    data, expected, got = sequence[0]
    frame = got['contact_frame'].copy()
    normal = expected[2]['frame'][0, :3]
    for seed in ('y', 'z'):
        basis = metrics.make_frame(normal, seed)
        frame[2, 0] = basis.reshape(3, 3)
        changed = dict(got, contact_frame=frame)
        if data.dtype == np.float64 and np.dot(basis[3:6], expected[2]['frame'][0, 3:6]) < 0:
            with pytest.raises(AssertionError, match='contact_frame'):
                verify(rotating_plane_scene[0], data, expected, changed)
        else:
            verify(rotating_plane_scene[0], data, expected, changed)
    frame[2, 0, 1:] = np.array([[0, 1], [-1, 0]]) @ frame[2, 0, 1:]
    with pytest.raises(AssertionError, match='contact_frame'):
        verify(rotating_plane_scene[0], data, expected, dict(got, contact_frame=frame))


@pytest.mark.parametrize('count', [1, 129])
def test_batch(rotating_plane_scene, count):
    rotating_plane_run(*rotating_plane_scene, np.float32, count)


TRACK = {
    'empty': (.60, .70, .80),
    'enter_a': (.32, .52, .65),
    'ba': (.34, .28, .55),
    'cb': (.48, .31, .27),
    'ac': (.26, .54, .32),
    'abc': (.27, .30, .34),
    'cab': (.31, .35, .28),
    'bca': (.33, .26, .29),
    'tie': (.3125, .3125, .25),
    'only_b': (.55, .29, .375),
    'exit': (.62, .71, .58),
    'restore': (.34, .28, .55),
}
SHARED_BALL_CANDIDATES_SIZES = (1, 7, 129)


def _positions(nenv, distances, dtype):
    rows = np.arange(nenv)
    order = (np.arange(3) + rows[:, None]) % 3
    directions = np.eye(3)[order]
    directions[rows % 2 == 1] *= -1
    positions = np.zeros((nenv, 4, 3), dtype=dtype)
    positions[:, 1:] = directions * np.asarray(distances)[order, None]
    outer = positions[:, 1:]
    separation = np.linalg.norm(outer - np.roll(outer, 1, axis=1), axis=-1)
    assert np.all(separation > .25)
    return positions


def _shared_ball_candidates_trace(mjm, model, nenv, dtype, probes=()):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    data = loader.make_data(model, nenv, dtype)
    data = data.replace(geom_xmat=np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy())
    wide = copy(mjm)
    wide.geom_margin[:] = 1
    dropped = np.zeros(nenv, dtype=int)
    if probes:
        view = _testing.resident_view(model, data)
    for name, distances in TRACK.items():
        positions = _positions(nenv, distances, dtype)
        contacts, candidates, replay = chain._reference(mjm, wide, positions[:, 1:])
        dropped += [max(0, int(record['active'].sum()) - 2) for record in contacts]
        launches = []
        if probes:
            _device.write(view._data, 'geom_xpos', np.arange(nenv), positions, view._recorder)
            for probe in probes:
                _device._launch(probe, view._data, probe.kernel, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (probe.kernel.segment, 'chip', min(128, nenv - start))
                for probe in probes for start in range(0, nenv, 128)]
            data = data.replace(geom_xpos=positions, **view.read(*contact_assemble.BINDING.writes))
        else:
            data = numpy_ref.run(model, data.replace(geom_xpos=positions))
        yield name, chain.Frame(mjm, data, contacts, candidates, replay, dropped.copy(), launches)


def _shared_ball_candidates_check(frame, table):
    errors = chain._check(frame, table)
    for row, record in enumerate(frame.contacts):
        active = record['geom'][record['active']]
        pairs = frame.data.contact_geom[row, :frame.data.ncon[row]]
        unique = set(map(tuple, pairs))
        assert len(unique) == len(pairs)
        if len(active) <= 2:
            assert unique == set(map(tuple, active))
    return errors


def _restored(trace_frames):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    first, last = trace_frames['ba'].data, trace_frames['restore'].data
    np.testing.assert_array_equal(first.geom_xpos, last.geom_xpos)
    assert np.all(first.ncon == 2) and np.all(trace_frames['exit'].data.ncon == 0)
    for field in contact_assemble.BINDING.writes:
        if field not in ('flags', 'overflow_count'):
            np.testing.assert_array_equal(getattr(first, field), getattr(last, field), err_msg=field)


def _runs():
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    table = metrics.Tolerances.load()
    original = chain._scene()
    rounded = mjref.round_model_f32(chain._scene())
    model = loader.put_model(rounded).cast(np.float32)
    reference = loader.put_model(original).cast(np.float64)
    probes = chain._probes(model)
    for size in SHARED_BALL_CANDIDATES_SIZES:
        doubles = dict(_shared_ball_candidates_trace(original, reference, size, np.float64))
        for frame in doubles.values():
            _shared_ball_candidates_check(frame, table)
        _restored(doubles)
        trace_frames = dict(_shared_ball_candidates_trace(rounded, model, size, np.float32, probes))
        yield size, trace_frames, table, probes


@pytest.fixture(scope='module')
def runs():
    yield {size: (trace_frames, table) for size, trace_frames, table, _ in _runs()}


@pytest.mark.parametrize('name', TRACK)
@pytest.mark.parametrize('size', SHARED_BALL_CANDIDATES_SIZES)
def test_shared_candidates(runs, size, name):
    trace_frames, table = runs[size]
    _shared_ball_candidates_check(trace_frames[name], table)


@pytest.mark.parametrize('size', SHARED_BALL_CANDIDATES_SIZES)
def test_restore(runs, size):
    _restored(runs[size][0])


def test_alternate_tie(runs):
    trace_frames, table = runs[1]
    frame = trace_frames['tie']
    _shared_ball_candidates_check(frame, table)
    data = frame.data
    assert data.contact_cand[0, 0] == 2 and data.contact_cand[0, 1] in (0, 1)
    other = 1 - data.contact_cand[0, 1]
    changes = dict(contact_cand=data.contact_cand.copy(), contact_geom=data.contact_geom.copy())
    changes['contact_cand'][0, 1] = other
    changes['contact_geom'][0, 1] = chain.PAIRS[other]
    for field in ('dist', 'pos', 'frame'):
        values = getattr(data, 'contact_' + field).copy()
        values[0, 1] = getattr(data, 'cand_' + field)[0, other]
        changes['contact_' + field] = values
    _shared_ball_candidates_check(replace(frame, data=data.replace(**changes)), table)


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'source', 'overwritten'])
def test_reject_corruption_shared_ball_candidates(runs, fault):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    trace_frames, table = runs[129]
    frame = trace_frames['cb']
    _shared_ball_candidates_check(frame, table)
    data = frame.data
    changes = {}
    if fault in ('missing', 'duplicate'):
        source = trace_frames['exit'].data if fault == 'missing' else data
        for field in contact_assemble.BINDING.writes:
            if field.startswith('contact_'):
                changes[field] = getattr(data, field).copy()
                changes[field][-1, 1] = getattr(source, field)[-1, 0]
        if fault == 'missing':
            changes['ncon'] = data.ncon.copy()
            changes['ncon'][-1] = 1
        reason = 'contact_set'
    elif fault == 'source':
        changes['contact_cand'] = data.contact_cand.copy()
        changes['contact_cand'][-1] = data.contact_cand[-1, ::-1]
        reason = 'stale source'
    else:
        changes['cand_pos'] = data.cand_pos.copy()
        inactive, = np.flatnonzero(~data.pair_hit[-1])
        changes['cand_pos'][-1, inactive] = data.cand_pos[-1, data.contact_cand[-1, 0]]
        reason = 'cand_pos'
    with pytest.raises(AssertionError, match=reason):
        _shared_ball_candidates_check(replace(frame, data=data.replace(**changes)), table)


PLANES = {
    'floor': '<geom name="floor" type="plane" size="1 1 .1" pos="0 0 -.25"/>',
    'wall': '<geom name="wall" type="plane" size="1 1 .1" pos=".5 0 0" quat=".5 .5 .5 .5"/>',
}
ORDERS = (('floor', 'wall'), ('wall', 'floor'))
PATH = ((.58, -.14), (.67, -.14), (.59375, -.15625), (.59375, -.08), (.61, -.18), (.7, -.06))
BOTH = {'floor', 'wall'}
SUPPORTS = (BOTH, {'floor'}, BOTH, {'wall'}, BOTH, set())


def ball_two_planes_scene(order, capacity):
    planes = ''.join(PLANES[name] for name in order)
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <custom><numeric name="max_contact_points" data="{capacity}"/></custom>
      <worldbody>{planes}
        <body><freejoint/><geom name="ball" type="sphere" size=".125"/></body>
      </worldbody></mujoco>''')


@harness_path()
def ball_two_planes_check_contacts(source, data, expected, got):
    chip = data.dtype == np.float32
    replay = [metrics.replay32_source(source, data.geom_xpos[row], data.geom_xmat[row].reshape(-1, 9), ref)
              for row, ref in enumerate(expected)] if chip else None
    key = segments.tolerance_key(segments.get('contact_assemble'), mjm=source)
    match = metrics.match_contacts(source, expected, got, key, metrics.Tolerances.load(),
                                   'kernel' if chip else 'float64', data.dtype, params=True, replay=replay)
    failures = [result.line() for result in match.results if not result.ok]
    assert not failures, f'contact mismatch: {failures}'


def ball_two_planes_check_sources(layout, got, row, pairs):
    valid = got['pair_hit'][row].astype(bool) & (got['cand_dist'][row] < 0)
    assert {tuple(pair) for pair in layout.pair_geom[valid]} == pairs
    active = got['contact_dist'][row] < got['contact_includemargin'][row]
    assert got['ncon'][row] == active.sum() == min(len(pairs), layout.ncon_max)
    candidates = got['contact_cand'][row]
    assert np.all(candidates[~active] == -1)
    ids = candidates[active]
    assert np.all((0 <= ids) & (ids < layout.ncand)) and valid[ids].all()
    assert len(set(ids)) == len(ids)
    assert np.array_equal(layout.pair_geom[ids], got['contact_geom'][row, active]), 'wrong plane source'
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + field][row, active], got['cand_' + field][row, ids])


def ball_two_planes_trace(order, capacity, dtype, size=1):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    source = ball_two_planes_scene(order, capacity)
    model = loader.put_model(source)
    layout = make_contact_layout(model)
    assert layout.npair == layout.ncand == 2 and layout.ncon_max == capacity
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    data = loader.make_data(model, size, dtype)
    rotations = np.broadcast_to(state.geom_xmat.reshape(-1, 3, 3), data.geom_xmat.shape).astype(dtype)
    data = data.replace(geom_xmat=rotations)
    ball = source.geom('ball').id
    rows = np.arange(size)
    if dtype == np.float32:
        view = _testing.resident_view(model, data)
        plan = contact_assemble.build(model, G=1)
        assert [region for leaf in plan.steps for region in leaf.regions] == [
            'broadphase', 'narrowphase_plane_sphere', 'contact_compact']
    dropped = np.zeros(size, dtype=int)
    for step in range(len(PATH)):
        phases = (step + rows) % len(PATH)
        positions = np.broadcast_to(state.geom_xpos, data.geom_xpos.shape).astype(dtype)
        positions[:, ball, 0], positions[:, ball, 2] = np.asarray(PATH)[phases].T
        positions[:, ball, 1] = .03 + rows / 512
        data = data.replace(geom_xpos=positions)
        expected = []
        for row, phase in enumerate(phases):
            state.qpos[:3] = positions[row, ball]
            mujoco.mj_kinematics(source, state)
            state.geom_xpos[:] = positions[row]
            state.geom_xmat[:] = rotations[row].reshape(-1, 9)
            mujoco.mj_collision(source, state)
            ref = mjref.contacts(source, state)
            pairs = ref['geom'][ref['active']]
            assert {tuple(pair) for pair in pairs} == {(source.geom(name).id, ball) for name in SUPPORTS[phase]}
            if phase == 2:
                assert ref['dist'][0] == ref['dist'][1]
            dropped[row] += max(0, len(pairs) - capacity)
            expected.append(ref)

        launches = []
        if dtype == np.float32:
            _device.write(view._data, 'geom_xpos', rows, positions, view._recorder)
            for leaf in plan.steps:
                _device._launch(model, view._data, leaf, launches)
            assert [(event['executed'], event['nenv']) for event in launches] == [
                ('chip', min(128, size - start)) for leaf in plan.steps for start in range(0, size, 128)]
            got = view.read(*plan.writes)
        else:
            data = numpy_ref.run(model, data)
            got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
        ball_two_planes_check_contacts(source, data, expected, got)
        for row, ref in enumerate(expected):
            ball_two_planes_check_sources(layout, got, row, {tuple(pair) for pair in ref['geom'][ref['active']]})
        np.testing.assert_array_equal(got['overflow_count'][:, flags.counter_index('contact_overflow')], dropped)
        np.testing.assert_array_equal(got['flags'], (dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
        yield source, data, expected, got, launches


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('capacity', (2, 1))
@pytest.mark.parametrize('dtype', (np.float64, np.float32))
def test_resident_sequence(order, capacity, dtype):
    assert sum(1 for _ in ball_two_planes_trace(order, capacity, dtype)) == len(PATH)


def test_tail_batch_ball_two_planes():
    assert sum(1 for _ in ball_two_planes_trace(ORDERS[1], 2, np.float32, 129)) == len(PATH)


@pytest.fixture(scope='module')
def dual():
    return next(ball_two_planes_trace(ORDERS[0], 2, np.float32))


@pytest.mark.parametrize('field', ('contact_frame', 'contact_geom', 'contact_dist', 'contact_pos'))
def test_crossed_contacts(dual, field):
    source, data, expected, got, _ = dual
    crossed = got[field].copy()
    if field == 'contact_frame':
        crossed[:, :, 0] = got[field][:, ::-1, 0]
    else:
        crossed[:] = got[field][:, ::-1]
    with pytest.raises(AssertionError, match='contact mismatch'):
        ball_two_planes_check_contacts(source, data, expected, {**got, field: crossed})


def test_crossed_candidates(dual):
    source, _, expected, got, _ = dual
    bad = dict(got, contact_cand=got['contact_cand'][:, ::-1])
    with pytest.raises(AssertionError, match='wrong plane source'):
        ball_two_planes_check_sources(make_contact_layout(loader.put_model(source)), bad, 0,
                                      set(map(tuple, expected[0]['geom'])))


def report(order, capacity):
    trace_frames = []
    for source, data, _, got, launches in ball_two_planes_trace(order, capacity, np.float32):
        contacts = []
        for slot, candidate in enumerate(got['contact_cand'][0]):
            if candidate >= 0:
                pair = got['contact_geom'][0, slot]
                contacts.append(dict(plane=source.geom(int(pair[0])).name, geom=pair.tolist(), candidate=int(candidate),
                                     normal=got['contact_frame'][0, slot, 0].tolist(),
                                     dist=float(got['contact_dist'][0, slot]),
                                     pos=got['contact_pos'][0, slot].tolist()))
        trace_frames.append(dict(ball=data.geom_xpos[0, source.geom('ball').id].tolist(), contacts=contacts,
                           seconds=sum(event['seconds'] for event in launches)))
    return dict(order=order, capacity=capacity, frames=trace_frames, kernel=launches[0]['kernel'],
                sbuf_peak=launches[0]['sbuf_peak'], instructions=launches[0]['instructions'])


def test_float64_against_c():
    model = case.scene(np.float64)
    sim = extension_case_runner.Sim(model, nenv=7, dtype=np.float64, device='reference')
    assert len(list(case.sequence(sim, model, np.float64))) == 4
