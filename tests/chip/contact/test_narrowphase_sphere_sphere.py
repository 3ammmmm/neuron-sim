from copy import copy
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.chip_probe import Probe

pytestmark = pytest.mark.chip

STAGES = ('separated', 'enter', 'persist_add', 'persist_swap', 'exit', 'reenter')
PAIRS = np.array([[0, 1], [0, 2], [0, 3]])
SIZES = (7, 129)


def _scene():
    ball = '<body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body>'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom size=".25" contype="1" conaffinity="2"/>{ball * 3}</worldbody>
    </mujoco>''')


def _probes(model):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import kernel as narrowphase_sphere_sphere

    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert layout.ncand == 3 and layout.ncon_max == 2
    pose = broadphase.BINDING.reads
    compact = _contact_compact.BINDING
    parts = ((broadphase, pose, broadphase.BINDING.writes),
             (narrowphase_sphere_sphere, pose, ('cand_dist', 'cand_pos', 'cand_frame')),
             (_contact_compact, compact.reads, compact.writes))
    return [Probe(contact_assemble._part(model, 1, (stage,), reads, writes, None))
            for stage, reads, writes in parts]


def _centers(nenv, stage):
    radii = np.array([[.69, .72, .75], [.32, .63, .71], [.29, .34, .74],
                      [.33, .65, .28], [.68, .73, .70], [.27, .71, .32]])
    env = np.arange(nenv)
    phase = (stage + env) % len(STAGES)
    phase[-1] = (stage + 3) % len(STAGES)
    distances = radii[phase]
    distances[1] = [.25, .3125, .3125]
    distances[2] = [.34, .30, .26]
    distances[3] = [.375, .5, .75]
    distances[4] = [.26, .30, .34 if stage % 2 else .61]
    distances[5] = np.roll([.29, .65, .73], stage % 3)
    directions = np.random.default_rng(1330 + stage).normal(size=(nenv, 3, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    directions[1:4] = np.roll(np.eye(3), stage, axis=1)
    return directions * distances[..., None]


@dataclass
class Frame:
    mjm: mujoco.MjModel
    data: object
    contacts: list
    candidates: list
    replay: list
    dropped: np.ndarray
    launches: list


def _reference(mjm, wide, centers):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    state = mujoco.MjData(mjm)
    records, candidates, replay = [], [], []
    for positions in centers:
        state.qpos.reshape(3, 7)[:, :3] = positions
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_collision(mjm, state)
        record = mjref.contacts(mjm, state)
        records.append(record)
        replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), record))
        mujoco.mj_collision(wide, state)
        full = mjref.contacts(wide, state)
        np.testing.assert_array_equal(full['geom'], PAIRS)
        candidates.append(full)
    return records, candidates, replay


def _trace(mjm, model, nenv, dtype, probes=()):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    data = loader.make_data(model, nenv, dtype)
    wide = copy(mjm)
    wide.geom_margin[:] = 1
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy()
    data = data.replace(geom_xmat=rotation)
    if probes:
        view = _testing.resident_view(model, data)
    dropped = np.zeros(nenv, dtype=int)
    for stage in range(len(STAGES)):
        positions = np.zeros_like(data.geom_xpos)
        positions[:, 1:] = _centers(nenv, stage)
        records, candidates, replay = _reference(mjm, wide, positions[:, 1:])
        dropped += [max(0, int(record['active'].sum()) - 2) for record in records]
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
        yield Frame(mjm, data, records, candidates, replay, dropped.copy(), launches)


def _check(frame, table):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    data = frame.data
    level = data.dtype.name
    centers = data.geom_xpos[:, 1:].astype(np.float64)
    gap = np.linalg.norm(centers, axis=-1) - .375
    hit = gap <= 0
    assert data.pair_hit.dtype == np.bool_
    np.testing.assert_array_equal(data.pair_hit, hit, err_msg='stale mask')
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], PAIRS, -1))
    for name in ('broadphase_geom', 'contact_cand', 'contact_dim', 'contact_geom', 'ncon', 'flags', 'overflow_count'):
        assert getattr(data, name).dtype.kind in 'iu'
    got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
    match = metrics.match_contacts(frame.mjm, frame.contacts, got, 'contact_assemble', table, level,
                                   data.dtype.type, params=True, pointwise=True, replay=frame.replay)
    for result in match.results:
        assert result.ok, result.line()
    counts = np.array([min(2, record['active'].sum()) for record in frame.contacts])
    np.testing.assert_array_equal(data.ncon, counts)
    active = np.arange(2) < counts[:, None]
    np.testing.assert_array_equal(data.contact_cand >= 0, active)
    np.testing.assert_array_equal(data.contact_cand[~active], -1)
    np.testing.assert_array_equal(data.contact_dim, 3)
    valid = np.zeros_like(hit)
    for env, (record, mapping) in enumerate(zip(frame.contacts, match.slot_to_mj, strict=True)):
        indices = np.flatnonzero(record['active'])
        ranked = indices[np.argsort(record['dist'][indices], kind='stable')]
        assert set(mapping) == set(range(counts[env]))
        assert len(set(mapping.values())) == len(mapping)
        for index in indices:
            candidate = record['geom'][index, 1] - 1
            valid[env, candidate] = True
        for slot, index in mapping.items():
            if data.dtype == np.float64:
                assert index == ranked[slot]
            else:
                assert index in indices and record['dist'][index] == record['dist'][ranked[slot]]
            assert data.contact_cand[env, slot] == record['geom'][index, 1] - 1, 'stale source'
    np.testing.assert_array_equal(data.cand_dist < 0, valid)
    rows, slots = np.nonzero(active)
    owners = data.contact_cand[active]
    np.testing.assert_array_equal(data.contact_geom[active], PAIRS[owners])
    errors = {}
    for field in ('dist', 'pos', 'frame'):
        contact = getattr(data, 'contact_' + field)
        candidates = getattr(data, 'cand_' + field)
        np.testing.assert_array_equal(contact[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
        np.testing.assert_array_equal(contact[rows, slots], candidates[rows, owners])
        expected = np.array([record[field] for record in frame.candidates]).reshape(candidates.shape)
        rule = table.lookup('narrowphase_sphere_sphere', 'cand_' + field, level)
        result = metrics.check_array('cand_' + field, candidates, expected, *rule, data.dtype.type)
        assert result.ok, result.line()
        errors[field] = float(np.abs(candidates - expected).max())
    counters = np.zeros_like(data.overflow_count)
    counters[:, flags.counter_index('contact_overflow')] = frame.dropped
    np.testing.assert_array_equal(data.overflow_count, counters)
    np.testing.assert_array_equal(data.flags, (frame.dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    return errors


def _run():
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    table = metrics.Tolerances.load()
    original = _scene()
    rounded = mjref.round_model_f32(_scene())
    model = loader.put_model(rounded).cast(np.float32)
    probes = _probes(model)
    for nenv in SIZES:
        reference = loader.put_model(original).cast(np.float64)
        for frame in _trace(original, reference, nenv, np.float64):
            _check(frame, table)
        frames = list(_trace(rounded, model, nenv, np.float32, probes))
        yield nenv, frames, table, probes


@pytest.fixture(scope='module')
def traces():
    with pytest.MonkeyPatch.context():
        yield {size: (frames, table) for size, frames, table, _ in _run()}


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('stage', range(len(STAGES)), ids=STAGES)
def test_stage(traces, nenv, stage):
    frames, table = traces[nenv]
    frame = frames[stage]
    _check(frame, table)
    expected = ([], [0], [0, 1], [0, 2], [], [0, 2])
    for env, phase in ((0, stage), (-1, (stage + 3) % len(STAGES))):
        assert np.flatnonzero(frame.data.pair_hit[env]).tolist() == expected[phase]
    tied = frame.contacts[1]
    assert tied['active'].sum() == 3 and tied['dist'][1] == tied['dist'][2] > tied['dist'][0]
    assert frame.data.pair_hit[3, 0] and frame.data.ncon[3] == 0
    assert frame.data.pair_hit[4].sum() == 2 + stage % 2
    np.testing.assert_array_equal(frame.data.contact_cand[4], [0, 1])
    np.testing.assert_array_equal(frame.data.contact_cand[5], [stage % 3, -1])


@pytest.mark.parametrize('nenv', SIZES)
def test_other_legal_tie(traces, nenv):
    frames, table = traces[nenv]
    frame = frames[2]
    _check(frame, table)
    data = frame.data
    other = 3 - data.contact_cand[1, 1]
    changes = {'contact_geom': data.contact_geom.copy(), 'contact_cand': data.contact_cand.copy()}
    changes['contact_geom'][1, 1] = PAIRS[other]
    changes['contact_cand'][1, 1] = other
    for field in ('dist', 'pos', 'frame'):
        values = getattr(data, 'contact_' + field).copy()
        values[1, 1] = getattr(data, 'cand_' + field)[1, other]
        changes['contact_' + field] = values
    _check(replace(frame, data=data.replace(**changes)), table)


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('fault', ['mask', 'slot', 'geometry', 'source', 'inactive'])
def test_stale_stage(traces, nenv, fault):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    frames, table = traces[nenv]
    previous, current = (frames[2], frames[3]) if fault != 'geometry' else (frames[1], frames[5])
    if fault == 'mask':
        names, reason = ('pair_hit', 'broadphase_geom'), 'stale mask'
    elif fault == 'source':
        names, reason = ('contact_cand',), 'stale source'
    elif fault == 'geometry':
        names, reason = ('contact_pos', 'contact_frame'), 'contact_pos|contact_frame'
    elif fault == 'inactive':
        previous, current = frames[3], frames[4]
        names, reason = ('cand_frame',), 'cand_frame'
    else:
        names = [name for name in contact_assemble.BINDING.writes if name.startswith('contact_')]
        reason = 'contact_set'
    _check(current, table)
    changes = {}
    for name in names:
        values = getattr(current.data, name).copy()
        target = (0, 0) if fault == 'geometry' else 0
        values[target] = getattr(previous.data, name)[target]
        changes[name] = values
    with pytest.raises(AssertionError, match=reason):
        _check(replace(current, data=current.data.replace(**changes)), table)
