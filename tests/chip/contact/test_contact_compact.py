"""Run the probe on trn2.

Resident plane/sphere candidates versus active contact slots.
"""

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact import reference
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import reference as plane
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import reference as spheres
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import reference as narrowphase_plane_capsule
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.chip_probe import ENGINES, SIZES, Probe
from tests.contact.core.test_contact_compact import fixture
from tests.support.cases import contact_compact_cases as cases
from tests.support.cases.contact_compact_cases import model_xml
from tests.chip.contact import test_narrowphase_sphere_sphere as chain
from tests.chip.contact.test_contact_assemble import check_contacts
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

CASES = {
    'fixed': (3, None, True, 'partial'),
    'mixed_k2': (3, 2, True, 'partial'),
    'k8': (6, 8, False, 'ties'),
    'k12': (8, 12, False, 'partial'),
    'k20': (12, 20, False, 'ties'),
    'zero_capacity': (2, 0, False, 'all'),
    'empty': (0, None, False, 'none'),
}


class CompactProbe(Probe):
    def __init__(self, model, group):
        from neuron_sim.contact.core.contact_compact import kernel as compact

        self.source = compact.build(model, group)
        initial_inputs = tuple('initial_' + name for name in self.source.reads)
        super().__init__(replace(self.source, input_names=initial_inputs))

    def check(self, data, expected, poison=False):
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing

        runtime, _ = _device._runtime()
        kernel = self.kernel
        group = kernel.G
        rows = 128 * group
        batches = list(self.source.batches(data))
        # Each (128, G, ...) chunk holds environments p * G .. p * G + G - 1 in partition p: stage it as
        # 128 * G environment rows, the layout _launch expects under envs_per_partition=G.
        state = _device.DeviceData(rows * len(batches), np.float32, {}, {}, {}, envs_per_partition=group)
        for name, chunks in zip(kernel.input_names, zip(*batches, strict=True), strict=True):
            if poison:
                chunks[-1].reshape(rows, -1)[data.nenv % rows:] = -19
            state.fields[name] = (chunks[0].shape[2:], chunks[0].dtype)
            state.tensors[name] = [runtime.NrtpyTensor.from_numpy(chunk.reshape(rows, *chunk.shape[2:]), name,
                                                                  core_id=0) for chunk in chunks]
        expected['has_contact'] = (expected['ncon'] > 0).astype(np.int32)
        assert set(kernel.output_names) == {name for name, value in expected.items() if value.size}
        for name, shape in zip(kernel.output_names, self.shapes, strict=True):
            assert shape[:2] == (128, group), (name, shape)
            dtype = expected[name].dtype
            state.fields[name] = (shape[2:], dtype)
            state.tensors[name] = [runtime.NrtpyTensor.from_numpy(np.zeros((rows, *shape[2:]), dtype), name,
                                                                  core_id=0) for _ in batches]
        self.view = _testing.resident_view(self, state)
        self.launch()
        first = self.view.read(*kernel.output_names)
        self.launch()
        second = self.view.read(*kernel.output_names)
        for name, value in first.items():
            assert value.tobytes() == second[name].tobytes(), name
            expected_field = expected[name]
            actual = value.reshape(-1, *expected_field.shape[1:])[:data.nenv]
            assert np.isfinite(actual).all(), name
            np.testing.assert_array_equal(actual, expected_field, err_msg=name)


def benchmark(name, baseline=None):
    pairs, cap, mixed_case, mode = CASES[name]
    runs = {}
    for size in SIZES:
        model, data, expected = fixture(pairs, cap, mixed_case, size, mode)
        if not runs:
            probe = CompactProbe(model, 1)
        probe.check(data, expected)
        batches = size // 128
        runs[str(size)] = dict(launches_per_step=batches)
        if baseline is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            runs[str(size)].update(launches=len(times), median_launch_us=launch, fixed_us=baseline,
                                   fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs, pairs=pairs, cap=cap, mixed=mixed_case, mode=mode)


def test_humanoid_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('_contact_compact', 'humanoid', 1, device='trn') > 0


@pytest.mark.parametrize('cap,pairs,group,mode', [(2, 3, 4, 'partial'), (8, 5, 1, 'ties'),
                                                 (12, 7, 1, 'partial'), (20, 11, 1, 'ties')])
def test_compiled_composition(cap, pairs, group, mode):
    model, data, expected = fixture(pairs, cap, cap == 2, 128 * group, mode)
    CompactProbe(model, group).check(data, expected)


def test_match_replace_gather_ties():
    """Isolate the ISA's reverse duplicate order from compact's stable ordinal rule."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    @nki.jit
    def match(depth, payload):
        values = nl.ndarray((128, 16), nl.float32, buffer=nl.sbuf)
        records = nl.ndarray((128, 16), nl.float32, buffer=nl.sbuf)
        best = nl.ndarray((128, 8), nl.float32, buffer=nl.sbuf)
        indices = nl.ndarray((128, 8), nl.uint32, buffer=nl.sbuf)
        picked = nl.ndarray((128, 8), nl.float32, buffer=nl.sbuf)
        result = nl.ndarray((128, 8), nl.float32, buffer=nl.shared_hbm)
        remaining = nl.ndarray((128, 16), nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=values, src=depth)
        nisa.dma_copy(dst=records, src=payload)
        nisa.max8(dst=best, src=values)
        nisa.nc_match_replace8(dst=values, data=values, vals=best, imm=-1., dst_idx=indices)
        nisa.nc_n_gather(dst=picked, data=records, indices=indices)
        nisa.dma_copy(dst=result, src=picked)
        nisa.dma_copy(dst=remaining, src=values)
        return result, remaining

    shape = (128, 16)
    kernel = _conv.Kernel('match_gather', ('depth', 'payload'), ('result', 'remaining'), 1,
                          dict(Vector=2, GpSimd=1, DMA=4), 4 * (16 * 2 + 8 * 3), match, (shape, shape))
    probe = Probe(kernel)
    for size in SIZES:
        payload = np.arange(size * 16, dtype=np.float32).reshape(size, 16)
        depth = np.ones_like(payload)
        picked, remaining = probe.run(depth, payload)
        np.testing.assert_array_equal(picked, payload[:, 7::-1])
        depth[:, :8] = -1
        np.testing.assert_array_equal(remaining, depth)


@pytest.mark.parametrize('size,group', [(1, 1), (256, 4)])
def test_fixed_slots(size, group):
    for mode in ('all', 'partial', 'none'):
        model, data, expected = fixture(3, None, True, size, mode)
        if mode == 'all':
            probe = CompactProbe(model, group)
        probe.check(data, expected)


@pytest.mark.parametrize('cap,mode,size,group', [(12, 'partial', 256, 4), (20, 'ties', 129, 1),
                                                (2, 'partial', 7, 4), (0, 'all', 7, 1), (2, 'none', 1, 1),
                                                (None, 'none', 7, 1)])
def test_tail(cap, mode, size, group):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.runtime import conv as _conv

    model, data, expected = fixture(0 if cap is None else cap // 2 + 2, cap, cap == 2, size, mode)
    probe = CompactProbe(model, group)
    probe.check(data, expected, poison=True)
    if cap == 2 and group == 4:
        assert probe.kernel.sbuf_peak == group * compact.build(model).sbuf_peak <= _conv.CAPACITY
        with pytest.raises(_conv.CapacityError, match='212984'):
            compact.build(model, 2000)


STAGES = {'overflow': ('plane_sphere', 'sphere_sphere'), 'single': ('sphere_sphere',),
          'empty': ('plane_sphere',), 'recover': ('plane_sphere', 'sphere_sphere')}
CONTACT_REUSE_SHRINK_SIZES = (1, 129)
WIDTH = 3
CONTACT_REUSE_SHRINK_COUNTER = flags.counter_index('contact_overflow')
CONTACT_REUSE_SHRINK_BIT = 1 << flags.bit('CONTACT_OVERFLOW')


@patch.dict(ENGINES, Unassigned='Unassigned')
def setup(dtype):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel as narrowphase_plane_sphere
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel as narrowphase_sphere_sphere

    CAND = contact_assemble._CAND
    scene = testing.model('primitives')
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    layout = make_contact_layout(model)
    assert layout.ncon_max == layout.ncand == 176 and np.unique(layout.contact_dim).tolist() == [3]
    families = {family.name: family for family in layout.families if family.name in STAGES['overflow']}
    assert sum(group.slots.stop - group.slots.start for group in families.values()) == 11
    probe_layout = replace(layout, contact_dim=layout.contact_dim[:WIDTH])
    probes = {}
    if dtype == np.float32:
        for name, module in zip(STAGES['overflow'], (narrowphase_plane_sphere, narrowphase_sphere_sphere), strict=True):
            leaf = contact_assemble._part(model, 1, (module,), (*contact_assemble._POSE, *CAND), CAND, None)
            probes[name] = Probe(leaf)
        with patch.object(compact, 'make_contact_layout', return_value=probe_layout):
            kernel = compact.streamed(model, 1, probe=True)
        probes['compact'] = Probe(kernel)
    assert make_contact_layout(model).ncon_max == 176
    return scene, model, families, probe_layout, probes


def frame(scene, data, stage):
    records, replay = [], []
    radii = scene.geom_size[[scene.geom(name).id for name in ('sphere0', 'sphere1')], 0]
    for env in range(data.nenv):
        state = mujoco.MjData(scene)
        poses = state.qpos.reshape(-1, 7)
        poses[:, :2] = 0
        poses[:, 2] = 1 + np.arange(len(poses))
        first, second = poses[0], poses[5]
        first[1] = second[1] = env / 1024
        if stage == 'overflow':
            first[0], second[0] = .52, .64 if env % 2 == 0 else .71
            first[2], second[2] = radii - 1 / 16
        elif stage in ('single', 'empty'):
            first[2] = second[2] = .3
            second[0] = .1 if stage == 'single' else .3
        else:
            first[0], second[0] = (-.51, -.59) if env % 2 == 0 else (-.56, -.49)
            first[2] = second[2] = .21
        state.qpos[:] = state.qpos.astype(data.dtype)
        mujoco.mj_kinematics(scene, state)
        state.geom_xpos[:] = state.geom_xpos.astype(data.dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(data.dtype)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        mujoco.mj_collision(scene, state)
        records.append(mjref.contacts(scene, state))
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, records[-1]))
    return records, replay or None


def resident(model, data, probes):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    OUTPUTS = (*compact.BINDING.writes, 'has_contact')
    state = _device.upload(model, data)
    for name in OUTPUTS:
        if name.startswith('contact_') or name == 'has_contact':
            shape, dtype = ((), np.dtype(np.int32)) if name == 'has_contact' else state.fields[name]
            state.fields[name] = ((WIDTH, *shape[1:]) if shape else (), dtype)
            state.tensors[name] = [None] * ((data.nenv + 127) // 128)
    view = _testing.resident_view(model, state)
    for probe in probes.values():
        probe.view = view
    return view


def chip_stage(view, probes, data, stages):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.runtime import device as _device
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    CAND = contact_assemble._CAND
    OUTPUTS = (*compact.BINDING.writes, 'has_contact')
    for name in (*contact_assemble._POSE, 'pair_hit'):
        _device.write(view._data, name, np.arange(data.nenv), getattr(data, name), view._recorder)
    launches = {name: len(probes[name].launch()) for name in (*stages, 'compact')}
    assert set(launches.values()) == {(data.nenv + 127) // 128}
    return view.read(*CAND, 'pair_hit', *OUTPUTS), launches


def reference_stage(model, data, stages, layout):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    CAND = contact_assemble._CAND
    for name in stages:
        data = (plane if name == 'plane_sphere' else spheres).candidates(model, data)
    with patch.object(reference, 'make_contact_layout', return_value=layout):
        data = reference.compact(model, data)
    got = {name: getattr(data, name).copy() for name in (*CAND, 'pair_hit', *compact.BINDING.writes)}
    return data, dict(got, has_contact=data.ncon > 0)


def check_slots(got, kept, counts, bits, valid, params, hits):
    np.testing.assert_array_equal(got['pair_hit'], hits, err_msg='pair_hit')
    np.testing.assert_array_equal(got['overflow_count'], counts, err_msg='overflow_count')
    np.testing.assert_array_equal(got['flags'], bits, err_msg='flags')
    np.testing.assert_array_equal(got['ncon'], kept, err_msg='ncon')
    np.testing.assert_array_equal(got['has_contact'], kept > 0, err_msg='has_contact')
    active = np.arange(WIDTH) < kept[:, None]
    ids = got['contact_cand']
    np.testing.assert_array_equal(ids >= 0, active, err_msg='active slots')
    np.testing.assert_array_equal(ids[~active], -1)
    np.testing.assert_array_equal(got['contact_dist'] < got['contact_includemargin'], active)
    rows = np.nonzero(active)[0]
    sources = ids[active]
    assert (sources < valid.shape[1]).all() and valid[rows, sources].all(), 'source'
    ordered = np.sort(ids, axis=1)
    assert not np.any((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)), 'duplicate source'
    np.testing.assert_array_equal(got['contact_geom'][active], params.geom[sources], err_msg='source geom')
    for field in ('dist', 'pos', 'frame'):
        values = got['contact_' + field]
        np.testing.assert_array_equal(values[active], got['cand_' + field][rows, sources], err_msg=field)
        np.testing.assert_array_equal(values[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)


@harness_path()
def compare(scene, records, replay, got):
    dtype = got['contact_dist'].dtype
    match = metrics.match_contacts(scene, records, got, 'contact_assemble', metrics.Tolerances.load(), dtype.name,
                                   dtype.type, params=True, pointwise=dtype == np.float64, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    for env, record in enumerate(records):
        order = np.flatnonzero(record['active'])
        order = order[np.argsort(record['dist'][order], stable=True)[:WIDTH]]
        selected = got['contact_geom'][env, :len(order)]
        if dtype == np.float64:
            np.testing.assert_array_equal(selected, record['geom'][order])
        else:
            depth = {tuple(pair): dist for pair, dist in zip(record['geom'], record['dist'], strict=True)}
            np.testing.assert_array_equal([depth[tuple(pair)] for pair in selected], record['dist'][order])
    return match


def run(resources, size):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    CAND = contact_assemble._CAND
    scene, model, families, layout, probes = resources
    params = make_contact_params(model)
    data = loader.make_data(model, size, model.dtype)
    data.flags[:] = 0x40000003 | ((np.arange(size) % 2) * CONTACT_REUSE_SHRINK_BIT)
    data.overflow_count[:] = (1 << 25) + np.arange(data.overflow_count.size).reshape(data.overflow_count.shape)
    counts, bits = data.overflow_count.copy(), data.flags.copy()
    data.cand_dist[:] = -10 - np.arange(layout.ncand)
    data.cand_pos[:] = np.arange(layout.ncand)[None, :, None] + 10
    data.cand_frame[:] = -7
    previous = {name: getattr(data, name).copy() for name in CAND}
    if probes:
        view = resident(model, data, probes)
    report, snapshots = {}, {}
    for stage, stages in STAGES.items():
        records, replay = frame(scene, data, stage)
        data.pair_hit.fill(False)
        updated = np.zeros(layout.ncand, bool)
        for name in stages:
            group = families[name]
            data.pair_hit[:, group.pairs] = True
            updated[group.slots] = True
        if probes:
            got, launches = chip_stage(view, probes, data, stages)
        else:
            data, got = reference_stage(model, data, stages, layout)
            launches = {}
        for name in CAND:
            np.testing.assert_array_equal(got[name][:, ~updated], previous[name][:, ~updated], err_msg=name)
        previous = got
        valid = np.zeros_like(got['cand_dist'], bool)
        for group in families.values():
            valid[:, group.slots] = (got['pair_hit'][:, group.pairs] &
                                     (got['cand_dist'][:, group.slots] < params.includemargin[group.slots]))
        total = np.array([record['active'].sum() for record in records])
        for env, record in enumerate(records):
            assert set(map(tuple, params.geom[valid[env]])) == set(map(tuple, record['geom'][record['active']]))
        np.testing.assert_array_equal(valid.sum(axis=1), total)
        kept = np.minimum(total, WIDTH)
        dropped = total - kept
        counts[:, CONTACT_REUSE_SHRINK_COUNTER] += dropped
        bits |= (dropped > 0).astype(bits.dtype) * CONTACT_REUSE_SHRINK_BIT
        expected = (kept, counts.copy(), bits.copy(), valid, params, data.pair_hit.copy())
        check_slots(got, *expected)
        match = compare(scene, records, replay, got)
        assert match.count == kept.sum() and match.dropped == dropped.sum()
        snapshots[stage] = got, expected, records, replay
        report[stage] = dict(launches=launches, matched=int(match.count), dropped=int(match.dropped),
                             replay_pairs=len(match.replay), active=int(total.sum()),
                             boundary=[dict(env=env, ncon=int(got['ncon'][env]), flags=int(got['flags'][env]),
                                            counter=int(got['overflow_count'][env, CONTACT_REUSE_SHRINK_COUNTER]),
                                            candidates=np.flatnonzero(valid[env]).tolist())
                                       for env in sorted({0, size - 1, max(0, size - 2)})])
    return report, snapshots


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def resources(request):
    return setup(request.param)


@pytest.fixture(scope='module', params=CONTACT_REUSE_SHRINK_SIZES)
def sequence(resources, request):
    return run(resources, request.param)


def test_alternate_tie(resources, sequence):
    scene, _, _, _, probes = resources
    got, expected, records, replay = sequence[1]['overflow']
    params = expected[4]
    alternate = {name: values.copy() for name, values in got.items()}
    floor = scene.geom('floor').id
    tied = np.flatnonzero(params.geom[:, 0] == floor)
    tied = tied[expected[3][-1, tied]]
    winner = got['contact_cand'][-1, -1]
    assert winner in tied
    other, = tied[tied != winner]
    alternate['contact_cand'][-1, -1] = other
    for field in ('dist', 'pos', 'frame'):
        alternate['contact_' + field][-1, -1] = got['cand_' + field][-1, other]
    for field in ('geom', 'dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp'):
        alternate['contact_' + field][-1, -1] = getattr(params, field)[other]
    check_slots(alternate, *expected)
    if probes:
        compare(scene, records, replay, alternate)
    else:
        with pytest.raises(AssertionError):
            compare(scene, records, replay, alternate)


@pytest.mark.parametrize('stage,field,error', [('single', 'pair_hit', 'pair_hit'), ('recover', 'pair_hit', 'pair_hit'),
                                               ('single', 'contact_cand', 'active slots'),
                                               ('empty', 'ncon', 'ncon'), ('recover', 'contact_cand', 'active slots'),
                                               ('single', 'overflow_count', 'overflow_count')])
def test_reject_stale(sequence, stage, field, error):
    snapshots = sequence[1]
    got, expected, *_ = snapshots[stage]
    previous = snapshots[list(STAGES)[list(STAGES).index(stage) - 1]][0]
    bad = got[field].copy()
    if field == 'overflow_count':
        bad[-1, CONTACT_REUSE_SHRINK_COUNTER] += snapshots['overflow'][2][-1]['active'].sum() - WIDTH
    else:
        bad[-1] = previous[field][-1]
    with pytest.raises(AssertionError, match=error):
        check_slots(dict(got, **{field: bad}), *expected)


CONTACT_COMPACT_SIZES = (128, 129)
CONTACT_COMPACT_CASES = (*cases.NAMES, 'invalid', 'holes', 'one_over')
COUNTER = flags.counter_index('contact_overflow')
BIT = 1 << flags.bit('CONTACT_OVERFLOW')
PARAMS = ('geom', 'dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')


def setup_probe():
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'inputs.npz'
        cases.save_cases(path)
        with np.load(path, allow_pickle=False) as archive:
            packet = dict(archive)
    model = cases.load_model(packet['xml'])
    layout = make_contact_layout(model)
    assert layout.ncon_max == packet['capacity'] == 8 and layout.ncand == 10
    return model, packet, CompactProbe(model, 1)


def execute(probe, data):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    batches = list(probe.source.batches(data))
    runtime, _ = _device._runtime()
    state = _device.DeviceData(128 * len(batches), np.float32, {}, {}, {})
    kernel = probe.kernel
    for name, tiles in zip(kernel.input_names, zip(*batches, strict=True), strict=True):
        state.fields[name] = tiles[0].shape[1:], tiles[0].dtype
        state.tensors[name] = [runtime.NrtpyTensor.from_numpy(tile, name, core_id=0) for tile in tiles]
    for name, shape in zip(kernel.output_names, probe.shapes, strict=True):
        dtype = np.dtype(np.int32) if name == 'has_contact' else getattr(data, name).dtype
        state.fields[name] = shape[1:], dtype
        state.tensors[name] = [None] * len(batches)
    probe.view = _testing.resident_view(probe, state)
    launches = probe.launch()
    assert len(launches) == len(batches) == (data.nenv + 127) // 128
    output = probe.view.read(*kernel.output_names)
    for name, tile in output.items():
        shape = (data.nenv,) if name == 'has_contact' else getattr(data, name).shape
        output[name] = tile[:data.nenv].reshape(shape)
    return output, len(launches)


def mixed(model, packet, size):
    labels = np.resize(CONTACT_COMPACT_CASES, size)
    labels[126:129] = ['overflow', 'invalid', 'cutoff_tie'][:size - 126]
    rows = [cases.NAMES.index(label) if label in cases.NAMES else cases.NAMES.index('overflow') for label in labels]
    data = cases.pack(model, packet, rows)
    data.pair_hit[labels == 'invalid'] = False
    data.cand_dist[labels == 'holes', 1::3] = 1
    data.cand_dist[labels == 'one_over', 4] = 1
    data.overflow_count[:] += 32 * np.arange(size, dtype=np.int32)[:, None]
    return labels, data


def check_sources(model, data, got):
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    assert np.unique(layout.contact_dim).size == 1
    hit = np.repeat(data.pair_hit, 2, axis=1)
    valid = hit & (data.cand_dist < params.includemargin.astype(data.dtype))
    total = valid.sum(axis=1)
    kept = np.minimum(total, layout.ncon_max)
    dropped = total - kept
    counts = data.overflow_count.copy()
    counts[:, COUNTER] += dropped
    np.testing.assert_array_equal(got['overflow_count'], counts, err_msg='overflow_count')
    np.testing.assert_array_equal(got['flags'], data.flags | ((dropped > 0) * BIT))
    np.testing.assert_array_equal(got['ncon'], kept)
    np.testing.assert_array_equal(got['has_contact'], kept > 0)
    active = np.arange(layout.ncon_max) < kept[:, None]
    ids = got['contact_cand']
    np.testing.assert_array_equal(ids[~active], -1)
    assert np.all((ids[active] >= 0) & (ids[active] < layout.ncand))
    depth = np.where(valid, data.cand_dist, np.inf)
    order = depth.argsort(axis=1, stable=True)[:, :layout.ncon_max]
    source = np.where(active, ids, order)
    assert np.all(np.diff(np.sort(source, axis=1), axis=1) > 0), 'duplicate source'
    env = np.arange(data.nenv)[:, None]
    np.testing.assert_array_equal(depth[env, source], depth[env, order], err_msg='top-k')
    for field in ('dist', 'pos', 'frame', *PARAMS):
        if field in PARAMS:
            expected = getattr(params, field)[source]
            if expected.dtype.kind == 'f':
                expected = expected.astype(data.dtype)
        else:
            expected = getattr(data, 'cand_' + field)[env, source]
            expected[~active] = CONTACT_INACTIVE_DIST if field == 'dist' else 0
        np.testing.assert_array_equal(got['contact_' + field], expected, err_msg=field)


def geometry(scene, model, size, dtype):
    data = loader.make_data(model, size, dtype)
    data.pair_hit[:] = True
    records, replay = [], []
    heights = [[-.4, -.35, -.25, -.25, -.15], [-.36, .7, -.3, -.2, -.17],
               [.8, .9, .7, .6, .5], [-.2, .1, .6, -.3, .2]]
    for env in range(size):
        state = mujoco.MjData(scene)
        pose = state.qpos.reshape(-1, 7)
        pose[:, 0] = np.arange(len(pose)) + env / 100
        pose[:, 2] = heights[env % len(heights)]
        state.qpos[:] = state.qpos.astype(dtype)
        mujoco.mj_forward(scene, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        records.append(mjref.contacts(scene, state))
        if dtype == np.float32:
            replay.append(metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, records[-1]))
    return narrowphase_plane_capsule.candidates(model, data), records, replay or None


@harness_path()
def check_geometry(scene, model, probe, size, dtype):
    data, records, replay = geometry(scene, model, size, dtype)
    if dtype == np.float32:
        got, launches = execute(probe, data)
        check_sources(model, data, got)
    else:
        result = _contact_compact.compact(model, data)
        got = loader.get_data(model, result)
        launches = 0
    match = metrics.match_contacts(scene, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, params=True, pointwise=dtype == np.float64,
                                   replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    total = np.array([record['active'].sum() for record in records])
    kept = np.minimum(total, make_contact_layout(model).ncon_max)
    np.testing.assert_array_equal(got['ncon'], kept)
    np.testing.assert_array_equal(got['overflow_count'][:, COUNTER], total - kept)
    assert match.count == kept.sum() and match.dropped == (total - kept).sum()
    return dict(launches=launches, matched=match.count, dropped=match.dropped, replay_pairs=len(match.replay))


def measure(resources, size):
    model, packet, probe = resources
    labels, data = mixed(model, packet, size)
    got, launches = execute(probe, data)
    check_sources(model, data, got)
    delta = got['overflow_count'][:, COUNTER] - data.overflow_count[:, COUNTER]
    summary = {}
    for label in CONTACT_COMPACT_CASES:
        mask = labels == label
        summary[label] = dict(rows=int(mask.sum()), kept=int(got['ncon'][mask].sum()), dropped=int(delta[mask].sum()))
    boundary = [dict(env=env, case=str(labels[env]), before=int(data.overflow_count[env, COUNTER]),
                     after=int(got['overflow_count'][env, COUNTER]), kept=int(got['ncon'][env]))
                for env in range(126, size)]
    scene = mujoco.MjModel.from_xml_string(str(packet['xml']))
    record = dict(nenv=size, launches=launches, cases=summary, boundary=boundary,
                  chip32=check_geometry(scene, model, probe, size, np.float32),
                  reference64=check_geometry(scene, model, probe, size, np.float64))
    return record, labels, data, got


@pytest.fixture(scope='module')
def contact_compact_resources():
    return setup_probe()


@pytest.fixture(scope='module', params=CONTACT_COMPACT_SIZES)
def contact_compact_run(contact_compact_resources, request):
    return measure(contact_compact_resources, request.param)


@pytest.mark.parametrize('case,kept,dropped', list(zip(
    CONTACT_COMPACT_CASES, (4, 8, 8, 8, 0, 7, 8), (0, 0, 2, 2, 0, 0, 1), strict=True)))
def test_packet(contact_compact_run, case, kept, dropped):
    _, labels, data, got = contact_compact_run
    mask = labels == case
    assert mask.any()
    np.testing.assert_array_equal(got['ncon'][mask], kept)
    np.testing.assert_array_equal(got['overflow_count'][mask, COUNTER] - data.overflow_count[mask, COUNTER], dropped)


def test_whole_tied_record(contact_compact_resources, contact_compact_run):
    _, labels, data, got = contact_compact_run
    alternate = {name: value.copy() for name, value in got.items()}
    env = np.flatnonzero(labels == 'cutoff_tie')[-1]
    other = 6 - got['contact_cand'][env, -1]
    alternate['contact_cand'][env, -1] = other
    params = make_contact_params(contact_compact_resources[0])
    for field in PARAMS:
        alternate['contact_' + field][env, -1] = getattr(params, field)[other]
    for field in ('dist', 'pos', 'frame'):
        alternate['contact_' + field][env, -1] = getattr(data, 'cand_' + field)[env, other]
    check_sources(contact_compact_resources[0], data, alternate)


def test_reject_shifted_delta(contact_compact_resources, contact_compact_run):
    _, _, data, got = contact_compact_run
    counts = got['overflow_count'].copy()
    counts[-2, COUNTER] += 1
    counts[-1, COUNTER] -= 1
    with pytest.raises(AssertionError, match='overflow_count'):
        check_sources(contact_compact_resources[0], data, dict(got, overflow_count=counts))


@pytest.mark.parametrize('fault', ['overflow_count', 'pos', 'frame', 'friction', 'duplicate source', 'top-k'])
def test_reject_fault(contact_compact_resources, contact_compact_run, fault):
    _, labels, data, got = contact_compact_run
    bad = {name: value.copy() for name, value in got.items()}
    env = np.flatnonzero(labels == 'cutoff_tie')[-1]
    winner = bad['contact_cand'][env, -1]
    assert winner in (1, 5)
    other = 6 - winner
    if fault == 'overflow_count':
        bad[fault][env, COUNTER] -= 1
    elif fault == 'duplicate source':
        bad['contact_cand'][env, -1] = bad['contact_cand'][env, 0]
    elif fault == 'top-k':
        bad['contact_cand'][env, -1] = 7
    elif fault == 'friction':
        bad['contact_friction'][env, -1] = make_contact_params(contact_compact_resources[0]).friction[other]
    else:
        bad['contact_' + fault][env, -1] = getattr(data, 'cand_' + fault)[env, other]
    with pytest.raises(AssertionError, match=fault):
        check_sources(contact_compact_resources[0], data, bad)


PAIRS = np.array([[0, 2], [1, 3]])
PHASES = ('IA', 'AI', 'IM', 'MI', 'AM', 'MA', 'II', 'AA', 'MM')
DIST = {'I': 3 / 128, 'A': -1 / 32, 'M': 1 / 16}
INACTIVE_CONTACT_SIZES = (1, 7, 129)


def _scene(capacity):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <custom><numeric name="max_contact_points" data="{capacity}"/></custom>
      <worldbody>
        <geom type="plane" size="1 1 .1" contype="1" conaffinity="0"/>
        <geom type="plane" size="1 1 .1" contype="2" conaffinity="0"/>
        <body pos="-1 0 0"><joint type="slide" axis="0 0 1"/>
          <geom size=".125" margin=".015625" gap=".015625" contype="0" conaffinity="1"/></body>
        <body pos="1 0 0"><joint type="slide" axis="0 0 1"/>
          <geom size=".25" margin=".015625" gap=".015625" contype="0" conaffinity="2"/></body>
      </worldbody></mujoco>''')


@patch.dict(ENGINES, Unassigned='Unassigned')
def _leaves(model):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel as narrowphase_plane_sphere

    pose = broadphase.BINDING.reads
    compact = _contact_compact.BINDING
    stages = [(broadphase, pose, broadphase.BINDING.writes),
              (narrowphase_plane_sphere, pose, ('cand_dist', 'cand_pos', 'cand_frame')),
              (_contact_compact, compact.reads, compact.writes)]
    return [Probe(contact_assemble._part(model, 1, (stage,), reads, writes, None))
            for stage, reads, writes in stages]


@dataclass
class Frame:
    mjm: mujoco.MjModel
    data: object
    records: list
    replay: list
    full: list
    dropped: np.ndarray
    launches: list


def _trace(mjm, model, size, dtype, leaves):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    data = loader.make_data(model, size, dtype)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy()
    data = data.replace(geom_xmat=rotation)
    if leaves:
        view = _testing.resident_view(model, data)
    wide = copy(mjm)
    wide.geom_margin[:] = 1
    wide.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    state = mujoco.MjData(mjm)
    dropped = np.zeros(size, dtype=int)
    for step in range(len(PHASES)):
        positions = np.empty_like(data.geom_xpos)
        records, replay, full = [], [], []
        for env in range(size):
            phase = PHASES[(env + step) % len(PHASES)]
            distances = np.array([DIST[kind] for kind in phase])
            distances += (env % 11) * .00013
            if phase != 'AA' or env % 3:
                distances[step % 2] -= 1 / 512
            state.qpos[:] = (mjm.geom_size[2:, 0] + distances).astype(dtype)
            mujoco.mj_fwdPosition(mjm, state)
            positions[env] = state.geom_xpos
            np.testing.assert_array_equal(rotation[env], state.geom_xmat.reshape(4, 3, 3))
            record = metrics.mjref.contacts(mjm, state)
            np.testing.assert_array_equal(record['active'], record['efc_address'] >= 0)
            records.append(record)
            replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), record))
            mujoco.mj_collision(wide, state)
            candidates = metrics.mjref.contacts(wide, state)
            np.testing.assert_array_equal(candidates['geom'], PAIRS)
            full.append(candidates)
        dropped += [max(0, int(record['active'].sum()) - data.contact_cand.shape[1]) for record in records]
        launches = []
        if leaves:
            _device.write(view._data, 'geom_xpos', np.arange(size), positions, view._recorder)
            for leaf in leaves:
                _device._launch(leaf, view._data, leaf.kernel, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (leaf.kernel.segment, 'chip', min(128, size - start))
                for leaf in leaves for start in range(0, size, 128)]
            data = data.replace(**view.read(*contact_assemble.BINDING.writes))
        else:
            data = numpy_ref.run(model, data.replace(geom_xpos=positions))
        yield Frame(mjm, data, records, replay, full, dropped.copy(), launches)


def _check(snapshot, table):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    data = snapshot.data
    capacity = data.contact_cand.shape[1]
    hit = np.zeros_like(data.pair_hit, dtype=bool)
    active = np.zeros_like(hit)
    for env, record in enumerate(snapshot.records):
        for index, pair in enumerate(record['geom']):
            source, = np.flatnonzero((PAIRS == pair).all(axis=1))
            hit[env, source] = True
            active[env, source] = record['active'][index]
            for field in ('dist', 'pos', 'frame'):
                np.testing.assert_array_equal(record[field][index], snapshot.full[env][field][source])
    np.testing.assert_array_equal(data.pair_hit, hit, err_msg='detection mask')
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], PAIRS, -1))
    counts = np.minimum(active.sum(axis=1), capacity)
    np.testing.assert_array_equal(data.ncon, counts, err_msg='active count')
    level = data.dtype.name
    errors = {}
    for field in ('dist', 'pos', 'frame'):
        name = 'cand_' + field
        actual = getattr(data, name)
        expected = np.array([record[field] for record in snapshot.full]).reshape(actual.shape)
        rule = table.lookup('narrowphase_plane_sphere', name, level)
        result = metrics.check_array(name, actual, expected, *rule, data.dtype.type)
        assert result.ok, result.line()
        errors[name] = float(np.max(np.abs(actual - expected)))
    got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
    match = metrics.match_contacts(snapshot.mjm, snapshot.records, got, 'contact_assemble', table, level,
                                   data.dtype.type, params=True, pointwise=True, replay=snapshot.replay)
    assert match.results
    for result in match.results:
        assert result.ok, result.line()
    valid = data.contact_cand >= 0
    np.testing.assert_array_equal(valid.sum(axis=1), counts)
    np.testing.assert_array_equal(data.contact_cand[~valid], -1)
    if capacity == 2:
        np.testing.assert_array_equal(data.contact_cand, np.where(active, np.arange(2), -1))
    for env, mapping in enumerate(match.slot_to_mj):
        assert set(mapping) == set(np.flatnonzero(valid[env]))
        for slot, index in mapping.items():
            source = data.contact_cand[env, slot]
            assert active[env, source]
            np.testing.assert_array_equal(PAIRS[source], snapshot.records[env]['geom'][index])
            if capacity == 1 and level == 'float64':
                assert source == snapshot.full[env]['dist'].argmin()
    rows, slots = np.nonzero(valid)
    sources = data.contact_cand[valid]
    np.testing.assert_array_equal(data.contact_geom[valid], PAIRS[sources])
    for field in ('dist', 'pos', 'frame'):
        contact = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(contact[~valid], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
        np.testing.assert_array_equal(contact[rows, slots], getattr(data, 'cand_' + field)[rows, sources])
    counters = np.zeros_like(data.overflow_count)
    counters[:, flags.counter_index('contact_overflow')] = snapshot.dropped
    np.testing.assert_array_equal(data.overflow_count, counters)
    np.testing.assert_array_equal(data.flags, (snapshot.dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    return errors


def _run(capacity):
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    original = _scene(capacity)
    rounded = metrics.mjref.round_model_f32(copy(original))
    reference_model = loader.put_model(original).cast(np.float64)
    model = loader.put_model(rounded).cast(np.float32)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert layout.ncand == 2 and layout.ncon_max == capacity
    leaves = _leaves(model)
    for size in INACTIVE_CONTACT_SIZES:
        for snapshot in _trace(original, reference_model, size, np.float64, ()):
            _check(snapshot, table)
        frames = list(_trace(rounded, model, size, np.float32, leaves))
        yield size, frames, table, leaves


@pytest.fixture(scope='module', params=(2, 1))
def traces(request):
    with pytest.MonkeyPatch.context():
        yield {size: (frames, table) for size, frames, table, _ in _run(request.param)}


@pytest.mark.parametrize('size', INACTIVE_CONTACT_SIZES)
@pytest.mark.parametrize('phase', PHASES)
def test_resident_contacts(traces, size, phase):
    frames, table = traces[size]
    snapshot = frames[PHASES.index(phase)]
    _check(snapshot, table)
    np.testing.assert_array_equal(snapshot.data.pair_hit[0], [kind != 'M' for kind in phase])
    assert snapshot.data.ncon[0] == min(phase.count('A'), snapshot.data.contact_cand.shape[1])
    if phase == 'AA' and snapshot.data.contact_cand.shape[1] == 1:
        assert snapshot.records[0]['dist'][0] == snapshot.records[0]['dist'][1]
        other = 1 - snapshot.data.contact_cand[0, 0]
        changes = {name: getattr(snapshot.data, name).copy() for name in (
            'contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')}
        changes['contact_cand'][0, 0] = other
        changes['contact_geom'][0, 0] = PAIRS[other]
        for field in ('dist', 'pos', 'frame'):
            changes['contact_' + field][0, 0] = getattr(snapshot.data, 'cand_' + field)[0, other]
        _check(replace(snapshot, data=snapshot.data.replace(**changes)), table)


@pytest.mark.parametrize('phase,field,value,reason', [('IA', 'pair_hit', False, 'detection mask'),
                                                      ('IM', 'cand_dist', CONTACT_INACTIVE_DIST, 'cand_dist'),
                                                      ('MM', 'ncon', 1, 'active count')])
def test_reject_corruption(traces, phase, field, value, reason):
    frames, table = traces[7]
    snapshot = frames[PHASES.index(phase)]
    _check(snapshot, table)
    changed = getattr(snapshot.data, field).copy()
    changed[(0, 0) if changed.ndim == 2 else 0] = value
    with pytest.raises(AssertionError, match=reason):
        _check(replace(snapshot, data=snapshot.data.replace(**{field: changed})), table)


CONTACT_OVERFLOW_MIX_SIZES = (1, 131)
HEIGHTS = np.array([[-.4, -.35, -.25, -.25, -.15], [-.36, .7, -.3, -.2, -.17],
                    [.8, .1, -.2, .6, .2], [.8, .9, .7, .6, .5]])
ACTIVE = np.array([10, 8, 4, 0])


def contact_overflow_mix_setup(dtype):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact

    scene = mujoco.MjModel.from_xml_string(model_xml())
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    layout = make_contact_layout(model)
    assert (layout.npair, layout.ncand, layout.ncon_max) == (5, 10, 8)
    probe = Probe(_contact_compact.build(model)) if dtype == np.float32 else None
    return scene, model, probe


def inputs(scene, model, data, frame_index):
    states = (np.arange(data.nenv) - (127 if data.nenv > 1 else 0) - frame_index) % len(HEIGHTS)
    records, replay = [], []
    for env, phase in enumerate(states):
        state = mujoco.MjData(scene)
        pose = state.qpos.reshape(-1, 7)
        pose[:, 0] = np.arange(len(pose)) + env / 1024
        pose[:, 1] = frame_index / 8
        pose[:, 2] = np.roll(HEIGHTS[phase], env + frame_index)
        state.qpos[:] = state.qpos.astype(data.dtype)
        mujoco.mj_kinematics(scene, state)
        state.geom_xpos[:] = state.geom_xpos.astype(data.dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(data.dtype)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        data.pair_hit[env] = pose[:, 2] < .5
        mujoco.mj_collision(scene, state)
        records.append(mjref.contacts(scene, state))
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, records[-1]))
    total = np.array([record['active'].sum() for record in records])
    np.testing.assert_array_equal(total, ACTIVE[states])
    fresh = narrowphase_plane_capsule.candidates(model, data)
    masked = ~np.repeat(data.pair_hit, 2, axis=1)
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        getattr(fresh, name)[masked] = getattr(data, name)[masked]
    return fresh, records, replay or None, total


@harness_path()
def verify(scene, model, data, records, replay, got):
    check_sources(model, data, got)
    width = make_contact_layout(model).ncon_max
    for env, record in enumerate(records):
        active = np.flatnonzero(record['active'])
        order = active[np.argsort(record['dist'][active], stable=True)]
        if len(order) > width:
            assert record['dist'][order[width - 1]] == record['dist'][order[width]]
        if data.dtype == np.float64:
            selected = order[:width]
            np.testing.assert_array_equal(got['contact_geom'][env, :len(selected)], record['geom'][selected])
    match = metrics.match_contacts(scene, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                   data.dtype.name, data.dtype.type, params=True, pointwise=data.dtype == np.float64,
                                   replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    return match


def contact_overflow_mix_run(resources, size):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_compact import reference as reference_contact_compact

    OUTPUTS = (*_contact_compact.BINDING.writes, 'has_contact')
    scene, model, probe = resources
    width = make_contact_layout(model).ncon_max
    data = loader.make_data(model, size, model.dtype)
    data.overflow_count[:] = (1 << 25) + 3 * np.arange(data.overflow_count.size).reshape(data.overflow_count.shape)
    data.flags[:] = 0x40000000 | ((np.arange(size) % 3 == 0) * BIT)
    data.cand_dist[:] = -10
    if probe:
        device = _device.upload(model, data)
        device.fields['has_contact'] = (), np.dtype(np.int32)
        device.tensors['has_contact'] = [None] * ((size + 127) // 128)
        probe.view = _testing.resident_view(model, device)
    report, snapshots = [], []
    for frame_index in range(3):
        data, records, replay, total = inputs(scene, model, data, frame_index)
        if probe:
            for name in ('cand_dist', 'cand_pos', 'cand_frame', 'pair_hit'):
                _device.write(device, name, np.arange(size), getattr(data, name), probe.view._recorder)
            launches = len(probe.launch())
            assert launches == (size + 127) // 128
            got = probe.view.read(*OUTPUTS)
        else:
            result = reference_contact_compact.compact(model, data)
            got = {name: getattr(result, name) for name in _contact_compact.BINDING.writes}
            got['has_contact'] = result.ncon > 0
            launches = 0
        match = verify(scene, model, data, records, replay, got)
        kept = np.minimum(total, width)
        dropped = total - kept
        np.testing.assert_array_equal(got['ncon'], kept)
        before = data.overflow_count[:, COUNTER]
        after = got['overflow_count'][:, COUNTER]
        np.testing.assert_array_equal(after - before, dropped)
        assert match.count == kept.sum() and match.dropped == dropped.sum()
        report.append(dict(frame=frame_index, launches=launches, matched=int(match.count), dropped=int(match.dropped),
                           replay_pairs=len(match.replay), active=int(total.sum()),
                           boundary=[[env, int(total[env]), int(kept[env]), int(before[env]), int(after[env])]
                                     for env in (range(126, 130) if size > 1 else [0])]))
        snapshots.append((data, records, replay, got))
        counts = data.overflow_count.copy()
        counts[:, COUNTER] += dropped
        overflow_flags = data.flags | ((dropped > 0).astype(np.int32) * BIT)
        data = data.replace(flags=overflow_flags, overflow_count=counts, pair_hit=data.pair_hit.copy(),
                            geom_xpos=data.geom_xpos.copy(), geom_xmat=data.geom_xmat.copy())
    return report, snapshots


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def contact_overflow_mix_resources(request):
    return contact_overflow_mix_setup(request.param)


@pytest.fixture(scope='module')
def contact_overflow_mix_mixed(contact_overflow_mix_resources):
    return contact_overflow_mix_run(contact_overflow_mix_resources, 131)


@pytest.fixture(scope='module', params=CONTACT_OVERFLOW_MIX_SIZES)
def contact_overflow_mix_sequence(contact_overflow_mix_resources, contact_overflow_mix_mixed, request):
    return (contact_overflow_mix_mixed if request.param == 131
            else contact_overflow_mix_run(contact_overflow_mix_resources, request.param))


def test_cutoff(contact_overflow_mix_resources, contact_overflow_mix_sequence):
    scene, model, probe = contact_overflow_mix_resources
    data, records, replay, got = contact_overflow_mix_sequence[1][0]
    env = 127 if data.nenv > 1 else 0
    bad = {name: value.copy() for name, value in got.items()}
    tied = np.flatnonzero(data.cand_dist[env] == got['contact_dist'][env, -1])
    other, = np.setdiff1d(tied, got['contact_cand'][env])
    bad['contact_cand'][env, -1] = other
    params = make_contact_params(model)
    for name in PARAMS:
        bad['contact_' + name][env, -1] = getattr(params, name)[other]
    for name in ('dist', 'pos', 'frame'):
        bad['contact_' + name][env, -1] = getattr(data, 'cand_' + name)[env, other]
    if probe:
        verify(scene, model, data, records, replay, bad)
    else:
        with pytest.raises(AssertionError):
            verify(scene, model, data, records, replay, bad)


@pytest.mark.parametrize('fault', ['shift', 'empty', 'recover'])
def test_reject_corruption_contact_overflow_mix(contact_overflow_mix_resources, contact_overflow_mix_mixed, fault):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact

    OUTPUTS = (*_contact_compact.BINDING.writes, 'has_contact')
    scene, model, _ = contact_overflow_mix_resources
    snapshots = contact_overflow_mix_mixed[1]
    data, records, replay, got = snapshots[2 if fault == 'recover' else 1]
    bad = {name: value.copy() for name, value in got.items()}
    if fault == 'shift':
        bad['overflow_count'][[127, 128], COUNTER] += [2, -2]
    else:
        for name in OUTPUTS:
            if name.startswith('contact_'):
                bad[name][127, 0] = snapshots[0][-1][name][127, 0]
    with pytest.raises(AssertionError):
        verify(scene, model, data, records, replay, bad)


PATH = np.array([[.19, .22], [.23, .26], [.26, .29], [.29, .32], [.31, .25], [.30, .21], [.26, .17]])
BROAD_NARROW_LIFETIME_SIZES = (7, 129)
GAP = .125


def _positions(data, step):
    positions = np.zeros_like(data.geom_xpos)
    phase = (np.arange(data.nenv) + step) % len(PATH)
    positions[:, 1, :2] = PATH[phase]
    positions[:, 2, 2] = .33
    positions[:, 3, 0] = -.7
    positions[1, 1:] = np.diag([.25, .3125, .3125])
    positions[2, 1:] = np.diag([.375, .42, .44])
    positions[-1, 1, :2] = -PATH[-1 - step]
    return positions


def _broad_narrow_lifetime_trace(mjm, model, size, dtype, probes):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    wide = copy(mjm)
    wide.geom_margin[:] = 1
    data = loader.make_data(model, size, dtype)
    data = data.replace(geom_xmat=np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy())
    if probes:
        view = _testing.resident_view(model, data)
    dropped = np.zeros(size, dtype=int)
    for step in range(len(PATH)):
        positions = _positions(data, step)
        records, candidates, replay = chain._reference(mjm, wide, positions[:, 1:])
        dropped += [max(0, record['active'].sum() - 2) for record in records]
        launches = []
        if probes:
            _device.write(view._data, 'geom_xpos', np.arange(size), positions, view._recorder)
            for probe in probes:
                _device._launch(probe, view._data, probe.kernel, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (probe.kernel.segment, 'chip', min(128, size - start))
                for probe in probes for start in range(0, size, 128)]
            data = data.replace(geom_xpos=positions, **view.read(*contact_assemble.BINDING.writes))
        else:
            data = numpy_ref.run(model, data.replace(geom_xpos=positions))
        yield chain.Frame(mjm, data, records, candidates, replay, dropped.copy(), launches)


def _broad_narrow_lifetime_check(snapshot, table):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    data = snapshot.data
    level = data.dtype.name
    distances = np.stack([record['dist'] for record in snapshot.candidates])
    delta = np.abs(data.geom_xpos[:, 1:].astype(np.float64))
    hit = (distances <= GAP) & (delta <= .375 + GAP).all(axis=-1)
    assert data.pair_hit.dtype == np.bool_
    np.testing.assert_array_equal(data.pair_hit, hit, err_msg='broadphase mask')
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], chain.PAIRS, -1))
    np.testing.assert_array_equal(data.cand_dist < 0, distances < 0, err_msg='narrow validity')
    errors = {}
    for field in ('dist', 'pos', 'frame'):
        name = 'cand_' + field
        values = getattr(data, name)
        expected = np.stack([record[field] for record in snapshot.candidates]).reshape(values.shape)
        rule = table.lookup('narrowphase_sphere_sphere', name, level)
        result = metrics.check_array(name, values, expected, *rule, data.dtype.type)
        assert result.ok, result.line()
        errors[field] = float(np.abs(values - expected).max())

    counts = np.array([min(2, record['active'].sum()) for record in snapshot.contacts])
    np.testing.assert_array_equal(data.ncon, counts, err_msg='compact count')
    active = np.arange(2) < counts[:, None]
    np.testing.assert_array_equal(data.contact_cand >= 0, active)
    np.testing.assert_array_equal(data.contact_cand[~active], -1)
    np.testing.assert_array_equal(data.contact_dim, 3)
    got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
    match = metrics.match_contacts(snapshot.mjm, snapshot.contacts, got, 'contact_assemble', table, level,
                                   data.dtype.type, params=True, pointwise=True, replay=snapshot.replay)
    for result in match.results:
        assert result.ok, result.line()
    for env, (record, mapping) in enumerate(zip(snapshot.contacts, match.slot_to_mj, strict=True)):
        indices = np.flatnonzero(record['active'])
        ranked = indices[np.argsort(record['dist'][indices], kind='stable')]
        assert set(mapping) == set(range(counts[env])) and len(set(mapping.values())) == len(mapping)
        for slot, index in mapping.items():
            assert index in indices
            if data.dtype == np.float64:
                assert index == ranked[slot]
            else:
                assert record['dist'][index] == record['dist'][ranked[slot]]
            assert data.contact_cand[env, slot] == record['geom'][index, 1] - 1, 'compact source'
    rows, slots = np.nonzero(active)
    owners = data.contact_cand[active]
    np.testing.assert_array_equal(data.contact_geom[active], chain.PAIRS[owners])
    for field in ('dist', 'pos', 'frame'):
        contact = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(contact[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
        np.testing.assert_array_equal(contact[rows, slots], getattr(data, 'cand_' + field)[rows, owners])
    counters = np.zeros_like(data.overflow_count)
    counters[:, flags.counter_index('contact_overflow')] = snapshot.dropped
    np.testing.assert_array_equal(data.overflow_count, counters)
    np.testing.assert_array_equal(data.flags, (snapshot.dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    return errors


def _broad_narrow_lifetime_run():
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    table = metrics.Tolerances.load()
    original = chain._scene()
    original.geom_gap[0] = GAP
    rounded = mjref.round_model_f32(copy(original))
    model = loader.put_model(rounded).cast(np.float32)
    reference_model = loader.put_model(original).cast(np.float64)
    probes = chain._probes(model)
    for size in BROAD_NARROW_LIFETIME_SIZES:
        for snapshot in _broad_narrow_lifetime_trace(original, reference_model, size, np.float64, ()):
            _broad_narrow_lifetime_check(snapshot, table)
        frames = list(_broad_narrow_lifetime_trace(rounded, model, size, np.float32, probes))
        yield size, frames, table, probes


@pytest.fixture(scope='module')
def broad_narrow_lifetime_traces():
    with pytest.MonkeyPatch.context():
        yield {size: (frames, table) for size, frames, table, _ in _broad_narrow_lifetime_run()}


@pytest.mark.parametrize('size', BROAD_NARROW_LIFETIME_SIZES)
@pytest.mark.parametrize('step', range(len(PATH)))
def test_lifetime(broad_narrow_lifetime_traces, size, step):
    frames, table = broad_narrow_lifetime_traces[size]
    snapshot = frames[step]
    _broad_narrow_lifetime_check(snapshot, table)
    data = snapshot.data
    for env, phase in ((0, step), (-1, len(PATH) - 1 - step)):
        assert np.all(np.abs(data.geom_xpos[env, 1]) < .375)
        np.testing.assert_array_equal(data.pair_hit[env], [True, True, False])
        separated = 2 <= phase <= 4
        assert (data.cand_dist[env, 0] > 0) == separated
        assert data.ncon[env] == (1 if separated else 2)
        slot, = np.flatnonzero(data.contact_cand[env] == 1)
        initial = frames[0].data
        previous_slot, = np.flatnonzero(initial.contact_cand[env] == 1)
        for field in ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame'):
            np.testing.assert_array_equal(getattr(data, field)[env, slot], getattr(initial, field)[env, previous_slot])
    assert data.pair_hit[2].all() and data.cand_dist[2, 0] == 0 and data.ncon[2] == 0


@pytest.mark.parametrize('size', BROAD_NARROW_LIFETIME_SIZES)
def test_reject_broad_as_valid(broad_narrow_lifetime_traces, size):
    frames, table = broad_narrow_lifetime_traces[size]
    snapshot = frames[3]
    _broad_narrow_lifetime_check(snapshot, table)
    data = snapshot.data
    model = loader.put_model(snapshot.mjm).cast(np.float32)
    wrong = _contact_compact.assemble(make_contact_layout(model), make_contact_params(model), data.cand_dist,
                                      data.cand_pos, data.cand_frame, data.pair_hit,
                                      validity=[(slice(None), data.pair_hit)])
    wrong.pop('contact_overflow')
    assert wrong['ncon'][0] == 2 and data.ncon[0] == 1
    with pytest.raises(AssertionError, match='compact count'):
        _broad_narrow_lifetime_check(replace(snapshot, data=data.replace(**wrong)), table)


@pytest.mark.parametrize('size', BROAD_NARROW_LIFETIME_SIZES)
def test_other_legal_tie(broad_narrow_lifetime_traces, size):
    frames, table = broad_narrow_lifetime_traces[size]
    snapshot = frames[3]
    data = snapshot.data
    other = 3 - data.contact_cand[1, 1]
    assert other in (1, 2) and data.cand_dist[1, 1] == data.cand_dist[1, 2]
    changes = {'contact_geom': data.contact_geom.copy(), 'contact_cand': data.contact_cand.copy()}
    changes['contact_geom'][1, 1] = chain.PAIRS[other]
    changes['contact_cand'][1, 1] = other
    for field in ('dist', 'pos', 'frame'):
        values = getattr(data, 'contact_' + field).copy()
        values[1, 1] = getattr(data, 'cand_' + field)[1, other]
        changes['contact_' + field] = values
    _broad_narrow_lifetime_check(replace(snapshot, data=data.replace(**changes)), table)


POSES = {
    'both': (.1875, .0625, .5),
    'sphere': (.125, .1875, .5),
    'empty': (.5, .5, .5),
    'plane': (.5, .5, .0625),
    'tie': (.125, .09375, .09375),
    'coincident': (0, .09375 + 1e-9, .5),
    'clear': (.625, .375, .5),
    'recover': (.125, .1875, .0625),
}
NARROW_COMPACT_HANDOFF_SIZES = (1, 7, 129)
ORDERS = ('plane_first', 'sphere_first')


def _narrow_compact_handoff_scene(order, dtype):
    world = ['<geom type="plane" size="2 2 .1" contype="1" conaffinity="0"/>',
             '<geom size=".125" pos="0 0 .09375" contype="2" conaffinity="0"/>']
    masks = [3, 1]
    if order == 'sphere_first':
        world.reverse()
        masks.reverse()
    bodies = ''.join(f'<body><freejoint/><geom size=".125" contype="0" conaffinity="{mask}"/></body>'
                     for mask in masks)
    scene = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option><flag midphase="disable"/></option>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody>{''.join(world)}{bodies}</worldbody></mujoco>''')
    return mjref.round_model_f32(scene) if dtype == np.float32 else scene


@patch.dict(ENGINES, Unassigned='Unassigned')
def _probes(model, order):
    from neuron_sim.contact.core.contact_compact import kernel as compact
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    _, plane_stage, sphere, _ = contact_assemble._stages(model)
    narrow = (plane_stage, sphere) if order == 'plane_first' else (sphere, plane_stage)
    cand = contact_assemble._CAND
    parts = [(broadphase, broadphase.BINDING.reads, broadphase.BINDING.writes)]
    parts.extend((stage, (*contact_assemble._POSE, *cand), cand) for stage in narrow)
    parts.append((compact, compact.BINDING.reads, compact.BINDING.writes))
    return [Probe(contact_assemble._part(model, 1, (stage,), reads, writes, None)) for stage, reads, writes in parts]


def _inputs(scene, order, data, step):
    state = mujoco.MjData(scene)
    positions = np.empty_like(data.geom_xpos)
    records = []
    for row in range(data.nenv):
        phase = step if row == data.nenv - 1 else (step + row + 1) % len(POSES)
        offset, height, other = tuple(POSES.values())[phase]
        centers = [(offset, 0, height), (1, row / 256, other)]
        if order == 'sphere_first':
            centers.reverse()
        state.qpos.reshape(2, 7)[:, :3] = np.asarray(centers, dtype=data.dtype)
        mujoco.mj_kinematics(scene, state)
        positions[row] = state.geom_xpos
        state.geom_xpos[:] = positions[row]
        state.geom_xmat[:] = data.geom_xmat[row].reshape(-1, 9)
        mujoco.mj_collision(scene, state)
        records.append(mjref.contacts(scene, state))
    return data.replace(geom_xpos=positions), records


def _narrow_compact_handoff_check(layout, records, got, dropped):
    pairs = layout.pair_geom
    expected = [{tuple(pair) for pair in ref['geom'][ref['active']]} for ref in records]
    valid = np.array([[tuple(pair) in active for pair in pairs] for active in expected])
    np.testing.assert_array_equal(got['pair_hit'], valid, err_msg='hit mask')
    np.testing.assert_array_equal(got['broadphase_geom'], np.where(valid[..., None], pairs, -1))
    np.testing.assert_array_equal(got['cand_dist'] < 0, valid, err_msg='narrow mask')
    kept = np.minimum(valid.sum(axis=1), layout.ncon_max)
    np.testing.assert_array_equal(got['ncon'], kept, err_msg='ncon')
    counts = np.zeros_like(got['overflow_count'])
    counts[:, flags.counter_index('contact_overflow')] = dropped
    np.testing.assert_array_equal(got['overflow_count'], counts)
    np.testing.assert_array_equal(got['flags'], (dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    active = np.arange(layout.ncon_max) < kept[:, None]
    ids = got['contact_cand']
    np.testing.assert_array_equal(ids >= 0, active, err_msg='active slots')
    np.testing.assert_array_equal(ids[~active], -1)
    np.testing.assert_array_equal(got['contact_dist'] < got['contact_includemargin'], active)
    rows = np.nonzero(active)[0]
    sources = ids[active]
    assert (sources < layout.ncand).all() and valid[rows, sources].all()
    assert not np.any(active[:, 1] & (ids[:, 0] == ids[:, 1]))
    np.testing.assert_array_equal(got['contact_geom'][active], pairs[sources], err_msg='source geom')
    for field in ('dist', 'pos', 'frame'):
        values = got['contact_' + field]
        np.testing.assert_array_equal(values[active], got['cand_' + field][rows, sources])
        np.testing.assert_array_equal(values[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    for row, ref in enumerate(records):
        if len(expected[row]) > layout.ncon_max:
            order = np.argsort(ref['dist'], kind='stable')[:layout.ncon_max]
            selected = got['contact_geom'][row]
            if got['contact_dist'].dtype == np.float64:
                np.testing.assert_array_equal(selected, ref['geom'][order], err_msg='stable tie')
            else:
                depth = dict(zip(map(tuple, ref['geom']), ref['dist'], strict=True))
                np.testing.assert_array_equal([depth[tuple(pair)] for pair in selected], ref['dist'][order])
    return valid


def _narrow_compact_handoff_run(scene, model, order, size, probes):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    layout = make_contact_layout(model)
    assert layout.ncand == layout.npair == 3 and layout.ncon_max == 2
    assert [family.name for family in layout.families] == ['plane_sphere', 'sphere_sphere']
    data = loader.make_data(model, size, model.dtype)
    data = data.replace(geom_xmat=np.broadcast_to(np.eye(3, dtype=data.dtype), data.geom_xmat.shape).copy())
    if probes:
        view = _testing.resident_view(model, data)
    dropped = np.zeros(size, dtype=int)
    batches = [min(size - start, 128) for start in range(0, size, 128)]
    frames = {}
    for step, name in enumerate(POSES):
        data, records = _inputs(scene, order, data, step)
        dropped += [max(0, int(ref['active'].sum()) - layout.ncon_max) for ref in records]
        launches = _device._LaunchLog()
        if probes:
            _device.write(view._data, 'geom_xpos', np.arange(size), data.geom_xpos, view._recorder)
            for probe in probes:
                _device._launch(probe, view._data, probe.kernel, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (probe.kernel.segment, 'chip', batch) for probe in probes for batch in batches]
            assert all(event['seconds'] > 0 for event in launches)
            assert all(0 < probe.kernel.sbuf_allocated <= 212984 for probe in probes)
            got = view.read(*contact_assemble.BINDING.writes)
        else:
            data = numpy_ref.run(model, data)
            got = {field: getattr(data, field).copy() for field in contact_assemble.BINDING.writes}
        valid = _narrow_compact_handoff_check(layout, records, got, dropped)
        check_contacts(scene, data, records, got)
        frames[name] = dict(data=data, records=records, got=got, dropped=dropped.copy(), valid=valid,
                            launches=launches)
    return frames


@pytest.fixture(scope='module', params=ORDERS)
def order(request):
    return request.param


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def narrow_compact_handoff_setup(order, request):
    scene = _narrow_compact_handoff_scene(order, request.param)
    model = loader.put_model(scene).cast(request.param)
    probes = _probes(model, order) if request.param == np.float32 else []
    return scene, model, probes


@pytest.fixture(scope='module')
def narrow_compact_handoff_traces(order, narrow_compact_handoff_setup):
    scene, model, probes = narrow_compact_handoff_setup
    return {size: _narrow_compact_handoff_run(scene, model, order, size, probes)
            for size in NARROW_COMPACT_HANDOFF_SIZES}


@pytest.mark.parametrize('size', NARROW_COMPACT_HANDOFF_SIZES)
def test_sequence(narrow_compact_handoff_traces, size):
    trace = narrow_compact_handoff_traces[size]
    counts = [(int(snapshot['valid'][-1, :2].sum()), int(snapshot['valid'][-1, 2])) for snapshot in trace.values()]
    assert counts == [(1, 1), (0, 1), (0, 0), (1, 0), (2, 1), (1, 1), (0, 0), (1, 1)]
    data = trace['coincident']['data']
    distance = trace['coincident']['records'][-1]['dist'].min()
    assert (distance == -.25) == (data.dtype == np.float32)


@pytest.mark.parametrize('fault', ['source geom', 'source index', 'active slots', 'hit mask', 'tail'])
def test_reject_corruption_narrow_compact_handoff(narrow_compact_handoff_traces, narrow_compact_handoff_setup, fault):
    from neuron_sim.contact.core.contact_compact import kernel as compact

    trace = narrow_compact_handoff_traces[129]
    layout = make_contact_layout(narrow_compact_handoff_setup[1])
    name = 'clear' if fault in ('active slots', 'hit mask') else 'recover'
    snapshot = trace[name]
    got = {field: values.copy() for field, values in snapshot['got'].items()}
    if fault == 'source geom':
        got['contact_geom'][-1] = got['contact_geom'][-1, ::-1].copy()
    elif fault == 'source index':
        got['contact_cand'][-1] = got['contact_cand'][-1, ::-1].copy()
    elif fault == 'tail':
        for field in compact.BINDING.writes:
            got[field][-1] = trace['clear']['got'][field][-1]
    else:
        field = 'contact_cand' if fault == 'active slots' else 'pair_hit'
        got[field][-1] = trace['coincident']['got'][field][-1]
    message = {'tail': 'ncon', 'source index': 'source geom'}.get(fault, fault)
    with pytest.raises(AssertionError, match=message):
        _narrow_compact_handoff_check(layout, snapshot['records'], got, snapshot['dropped'])


def test_alternate_cutoff(narrow_compact_handoff_traces, narrow_compact_handoff_setup):
    scene, model, probes = narrow_compact_handoff_setup
    layout = make_contact_layout(model)
    snapshot = narrow_compact_handoff_traces[1]['tie']
    got = {field: values.copy() for field, values in snapshot['got'].items()}
    assert got['contact_cand'][0, 0] == 2
    assert got['cand_dist'][0, 0] == got['cand_dist'][0, 1]
    other = 1 - got['contact_cand'][0, 1]
    got['contact_cand'][0, 1] = other
    got['contact_geom'][0, 1] = layout.pair_geom[other]
    for field in ('dist', 'pos', 'frame'):
        got['contact_' + field][0, 1] = got['cand_' + field][0, other]
    if probes:
        _narrow_compact_handoff_check(layout, snapshot['records'], got, snapshot['dropped'])
        check_contacts(scene, snapshot['data'], snapshot['records'], got)
    else:
        with pytest.raises(AssertionError, match='stable tie'):
            _narrow_compact_handoff_check(layout, snapshot['records'], got, snapshot['dropped'])


def _summary(trace):
    return dict(batches=[event['nenv'] for event in trace['both']['launches'] if event['kernel'] == 'broadphase'],
                launches=sum(len(snapshot['launches']) for snapshot in trace.values()),
                valid=[int(snapshot['got']['pair_hit'].sum()) for snapshot in trace.values()],
                ncon=[int(snapshot['got']['ncon'].sum()) for snapshot in trace.values()],
                tail_ncon=[int(snapshot['got']['ncon'][-1]) for snapshot in trace.values()],
                overflow_total=int(trace['recover']['got']['overflow_count'].sum()))


def _measure(order):
    scene = _narrow_compact_handoff_scene(order, np.float32)
    model = loader.put_model(scene).cast(np.float32)
    probes = _probes(model, order)
    traces = {size: _narrow_compact_handoff_run(scene, model, order, size, probes)
              for size in NARROW_COMPACT_HANDOFF_SIZES}
    leaves = {}
    for probe in probes:
        name = probe.kernel.segment
        seconds = sum(event['seconds'] for trace in traces.values() for snapshot in trace.values()
                      for event in snapshot['launches'] if event['kernel'] == name)
        leaves[name] = dict(sbuf_allocated=probe.kernel.sbuf_allocated, instructions=probe.stats['instructions'],
                            neff_bytes=probe.stats['neff_bytes'], compile_load_s=probe.stats['compile_load_s'],
                            execute_s=seconds)
    return dict(pairs=make_contact_layout(model).pair_geom.tolist(), leaves=leaves,
                sizes={size: _summary(trace) for size, trace in traces.items()})
