from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.chip_probe import ENGINES, Probe
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

SIZES = (1, 7, 129)
FRAMES = ('first', 'leaving', 'empty', 'entering', 'other', 'restored', 'full', 'again')
BODY = '<body><freejoint/><geom type="sphere" size="0.125"/></body>'


def setup(dtype):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    scene = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + BODY * 3 + '</worldbody></mujoco>')
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    layout = make_contact_layout(model)
    assert layout.ncand == layout.ncon_max == layout.npair == 3
    params = make_contact_params(model)
    np.testing.assert_array_equal(params.geom, layout.pair_geom)
    probe = None
    if dtype == np.float32:
        leaf, = contact_assemble.build(model, G=1).steps
        with patch.dict(ENGINES, Unassigned='Unassigned'):
            probe = Probe(leaf)
        stats = probe.stats
        for key in ('sbuf_bytes_per_partition', 'build_sbuf_bytes_per_partition'):
            assert 0 < stats[key] <= 212984
        assert stats['neff_bytes'] > 0 and stats['instructions']['DMA'] > 0
        assert sum(stats['instructions'].values()) > stats['instructions']['DMA']
    return scene, model, params, probe


def pose_and_reference(scene, data, frame):
    records, replay = [], []
    for env in range(data.nenv):
        state = mujoco.MjData(scene)
        poses = state.qpos.reshape(3, 7)
        poses[:, 0] = (0, 1, 2)
        poses[:, 1] = env / 997
        late = env % 3 == 2
        if frame in ('first', 'restored', 'again') or (frame == 'leaving' and late):
            poses[1, 0] = .17 + env % 5 / 1024
        elif frame == 'other' or (frame == 'entering' and not late):
            poses[2, 0] = .81 - env % 7 / 1024
        elif frame == 'full':
            poses[:, 0] = (0, .09375, .1875)
        state.qpos[:] = state.qpos.astype(data.dtype)
        mujoco.mj_kinematics(scene, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(3, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(3, 9)
        mujoco.mj_collision(scene, state)
        record = mjref.contacts(scene, state)
        records.append(record)
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(scene, state.geom_xpos.copy(), state.geom_xmat.copy(), record))
    return records, replay or None


def check_slots(params, records, got):
    index = {tuple(pair): slot for slot, pair in enumerate(params.geom)}
    expected = np.zeros((len(records), len(index)), bool)
    for env, record in enumerate(records):
        for pair in record['geom'][record['active']]:
            expected[env, index[tuple(pair)]] = True
    np.testing.assert_array_equal(got['pair_hit'], expected, err_msg='pair_hit')
    valid = got['pair_hit'] & (got['cand_dist'] < params.includemargin)
    np.testing.assert_array_equal(valid, expected, err_msg='candidate validity')
    np.testing.assert_array_equal(got['ncon'], expected.sum(axis=1), err_msg='ncon')
    sources = got['contact_cand']
    active = got['contact_dist'] < got['contact_includemargin']
    np.testing.assert_array_equal(sources >= 0, active, err_msg='source validity')
    rows, slots = np.nonzero(active)
    chosen = sources[active]
    assert np.all(chosen < expected.shape[1]), 'source range'
    counts = np.zeros(expected.shape, np.int32)
    np.add.at(counts, (rows, chosen), 1)
    np.testing.assert_array_equal(counts, expected, err_msg='source set')
    if got['contact_dist'].dtype == np.float64:
        np.testing.assert_array_equal(chosen, slots)
    np.testing.assert_array_equal(got['contact_geom'][active], params.geom[chosen], err_msg='geometry')
    np.testing.assert_array_equal(got['broadphase_geom'][valid], params.geom[np.nonzero(valid)[1]])
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + field][active], got['cand_' + field][rows, chosen],
                                      err_msg=field)
    return valid


@harness_path()
def compare(scene, records, replay, got):
    dtype = got['contact_dist'].dtype
    match = metrics.match_contacts(scene, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                   dtype.name, dtype.type, params=True, pointwise=dtype == np.float64, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert match.count == got['ncon'].sum() and not match.dropped
    return max((float(result.err / result.tol) for result in match.results if result.tol > 0), default=0.)


def run(resources, size):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    OUTPUTS = contact_assemble.BINDING.writes
    scene, model, params, probe = resources
    data = loader.make_data(model, size, model.dtype)
    if probe:
        probe.view = _testing.resident_view(model, data)
        state = probe.view._data
    snapshots, report = {}, {}
    buffers = None
    for frame in FRAMES:
        records, replay = pose_and_reference(scene, data, frame)
        launches = []
        if probe:
            for name in contact_assemble._POSE:
                _device.write(state, name, np.arange(size), getattr(data, name), probe.view._recorder)
            launches = probe.launch()
            assert len(launches) == (size + 127) // 128
            current = tuple(tensor for name in OUTPUTS if name not in probe.kernel.reads
                            for tensor in state.tensors[name])
            if buffers is None:
                buffers = current
            assert all(now is old and now is not None for now, old in zip(current, buffers, strict=True))
            got = probe.view.read(*OUTPUTS)
        else:
            data = numpy_ref.run(model, data)
            got = {name: getattr(data, name).copy() for name in OUTPUTS}
        valid = check_slots(params, records, got)
        ratio = compare(scene, records, replay, got)
        snapshots[frame] = got, records, replay
        tail = got['contact_cand'][-1] >= 0
        report[frame] = dict(launch_us=launches, active_by_candidate=valid.sum(axis=0).tolist(),
                             ncon=int(got['ncon'].sum()), max_ratio=ratio,
                             tail_sources=got['contact_cand'][-1, tail].tolist(),
                             tail_geom=got['contact_geom'][-1, tail].tolist())
    return snapshots, report


@pytest.fixture(scope='module', params=(np.float32, np.float64))
def resources(request):
    return setup(request.param)


@pytest.fixture(scope='module', params=SIZES)
def sequence(resources, request):
    return run(resources, request.param)[0]


def test_disappearance(sequence):
    size = len(sequence['first'][0]['ncon'])
    late = np.arange(size) % 3 == 2
    for frame, counts in [('first', 1), ('leaving', late), ('empty', 0), ('entering', ~late), ('other', 1)]:
        np.testing.assert_array_equal(sequence[frame][0]['ncon'], counts)


def test_switch_and_restore(sequence):
    for frame, pair in [('first', (0, 1)), ('other', (1, 2)), ('restored', (0, 1)), ('again', (0, 1))]:
        got = sequence[frame][0]
        active = got['contact_cand'] >= 0
        np.testing.assert_array_equal(got['ncon'], 1)
        np.testing.assert_array_equal(got['contact_geom'][active], np.tile(pair, (len(active), 1)))
    full = sequence['full'][0]
    np.testing.assert_array_equal(full['ncon'], 3)
    np.testing.assert_array_equal(full['cand_dist'][:, 0], full['cand_dist'][:, 2])


@pytest.mark.parametrize('field,error', [('pair_hit', 'pair_hit'), ('ncon', 'ncon'),
                                         ('contact_cand', 'source validity'), ('contact_geom', 'geometry'),
                                         ('cand_dist', 'candidate validity'), ('contact_pos', 'pos')])
def test_reject_previous_frame(resources, sequence, field, error):
    before, after = ('full', 'again') if field == 'ncon' else ('other', 'restored')
    previous = sequence[before][0]
    got, records, _ = sequence[after]
    bad = got[field].copy()
    if field in ('contact_geom', 'contact_pos'):
        bad[-1, got['contact_cand'][-1] >= 0] = previous[field][-1, previous['contact_cand'][-1] >= 0]
    else:
        bad[-1] = previous[field][-1]
    with pytest.raises(AssertionError, match=error):
        check_slots(resources[2], records, {**got, field: bad})


def test_reject_stale_empty_count(resources, sequence):
    got, records, _ = sequence['empty']
    with pytest.raises(AssertionError, match='ncon'):
        check_slots(resources[2], records, {**got, 'ncon': sequence['first'][0]['ncon']})


def test_reject_matching_stale_payload(resources, sequence):
    got, records, replay = sequence['restored']
    previous = sequence['other'][0]
    changed = dict(got)
    for field, mask in [('cand_pos', 'pair_hit'), ('contact_pos', 'contact_cand')]:
        changed[field] = got[field].copy()
        current = got[mask][-1] if field == 'cand_pos' else got[mask][-1] >= 0
        old = previous[mask][-1] if field == 'cand_pos' else previous[mask][-1] >= 0
        changed[field][-1, current] = previous[field][-1, old]
    check_slots(resources[2], records, changed)
    with pytest.raises(AssertionError):
        compare(resources[0], records, replay, changed)


def test_tied_order(resources, sequence):
    got, records, replay = sequence['full']
    alternate = {name: values[:, ::-1].copy() if name.startswith('contact_') else values
                 for name, values in got.items()}
    if replay is None:
        with pytest.raises(AssertionError):
            check_slots(resources[2], records, alternate)
    else:
        check_slots(resources[2], records, alternate)
        compare(resources[0], records, replay, alternate)


def test_idle_payload_ignored(resources, sequence):
    got, records, replay = sequence['again']
    idle = got['contact_cand'] < 0
    changed = dict(got)
    for field in ('contact_geom', 'contact_pos', 'contact_frame', 'cand_pos', 'cand_frame'):
        changed[field] = got[field].copy()
        changed[field][idle] = 37
    check_slots(resources[2], records, changed)
    compare(resources[0], records, replay, changed)
