from copy import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.chip_probe import Probe
from tests.chip.contact.test_narrowphase_sphere_sphere import Frame

pytestmark = pytest.mark.chip

PAIRS = np.array([[0, 2], [1, 2]])
PATH = np.array([[-.61, .21], [-.48, .22], [-.45, .23], [-.42, .24], [-.21, .22], [0, .20],
                 [.21, .21], [.42, .23], [.45, .24], [.48, .23], [.60, .22], [.65, .27],
                 [.72, .35], [.64, .28], [.56, .22], [.43, .20]])
SIZES = (1, 7, 129)


def _scene():
    sphere = '<body><freejoint/><geom size=".13" contype="1" conaffinity="2"/></body>'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
        <custom><numeric name="max_contact_points" data="1"/></custom>
        <worldbody>{sphere * 2}<body><freejoint/>
            <geom type="capsule" size=".17 .45" contype="2" conaffinity="1"/>
        </body></worldbody></mujoco>''')


def _probes(model):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import kernel as narrowphase_sphere_capsule

    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert layout.ncand == 2 and layout.ncon_max == 1
    pose = broadphase.BINDING.reads
    compact = _contact_compact.BINDING
    stages = ((broadphase, pose, broadphase.BINDING.writes),
              (narrowphase_sphere_capsule, pose, ('cand_dist', 'cand_pos', 'cand_frame')),
              (_contact_compact, compact.reads, compact.writes))
    return [Probe(contact_assemble._part(model, 1, (stage,), reads, writes, None))
            for stage, reads, writes in stages]


def _pose(state, env, step):
    end = len(PATH) - 1
    phase = (step + 3 * env) % (2 * end)
    axial, radial = PATH[min(phase, 2 * end - phase)]
    angle = .07 * step + .13 * env
    origin = np.array([.02 * step, .015 * (env % 9), -.03])
    axis = np.array([np.sin(angle), 0., np.cos(angle)])
    outward = np.array([np.cos(angle), 0., -np.sin(angle)])
    qpos = state.qpos.reshape(3, 7)
    qpos[2, :3] = origin
    qpos[2, 3:] = [np.cos(angle / 2), 0., np.sin(angle / 2), 0.]
    qpos[0, :3] = origin + axial * axis + radial * outward
    second = .21 + .10 * np.cos(.45 * step + env) if env and env % 3 == 2 else .52
    qpos[1, :3] = origin - second * outward
    if env == 1:
        qpos[1, :3] = qpos[0, :3]


def _reference(mjm, wide, data, step):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    state = mujoco.MjData(mjm)
    positions, matrices = np.empty_like(data.geom_xpos), np.empty_like(data.geom_xmat)
    records, candidates, replay = [], [], []
    for env in range(len(positions)):
        _pose(state, env, step)
        mujoco.mj_kinematics(mjm, state)
        positions[env] = state.geom_xpos
        matrices[env] = state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = positions[env]
        state.geom_xmat[:] = matrices[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        record = mjref.contacts(mjm, state)
        records.append(record)
        replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), record))
        mujoco.mj_collision(wide, state)
        full = mjref.contacts(wide, state)
        np.testing.assert_array_equal(full['geom'], PAIRS)
        candidates.append(full)
    return data.replace(geom_xpos=positions, geom_xmat=matrices), records, candidates, replay


def _trace(mjm, model, size, dtype, probes=()):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    data = loader.make_data(model, size, dtype)
    wide = copy(mjm)
    wide.geom_margin[:] = 1
    if probes:
        view = _testing.resident_view(model, data)
    dropped = np.zeros(size, dtype=int)
    for step in range(len(PATH)):
        data, records, candidates, replay = _reference(mjm, wide, data, step)
        dropped += [max(0, int(record['active'].sum()) - 1) for record in records]
        launches = []
        if probes:
            for name in broadphase.BINDING.reads:
                _device.write(view._data, name, np.arange(size), getattr(data, name), view._recorder)
            for probe in probes:
                _device._launch(probe, view._data, probe.kernel, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (probe.kernel.segment, 'chip', min(128, size - start))
                for probe in probes for start in range(0, size, 128)]
            data = data.replace(**view.read(*contact_assemble.BINDING.writes))
        else:
            data = numpy_ref.run(model, data)
        yield Frame(mjm, data, records, candidates, replay, dropped.copy(), launches)


def _check(frame, table):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    data, mjm = frame.data, frame.mjm
    level = data.dtype.name
    delta = data.geom_xpos[:, :2].astype(float) - data.geom_xpos[:, 2:]
    extent = np.abs(data.geom_xmat[:, 2].astype(float)) @ mjm.geom_aabb[2, 3:]
    hit = np.all(np.abs(delta) <= extent[:, None] + mjm.geom_size[0, 0], axis=-1)
    hit &= np.linalg.norm(delta, axis=-1) <= mjm.geom_rbound[0] + mjm.geom_rbound[2]
    np.testing.assert_array_equal(data.pair_hit, hit, err_msg='stale mask')
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], PAIRS, -1))
    errors = {}
    for field in ('dist', 'pos', 'frame'):
        name = 'cand_' + field
        values = getattr(data, name)
        expected = np.array([record[field] for record in frame.candidates]).reshape(values.shape)
        rule = table.lookup('narrowphase_sphere_capsule', name, level)
        result = metrics.check_array(name, values, expected, *rule, data.dtype.type)
        assert result.ok, result.line()
        errors[field] = float(np.max(np.abs(values - expected)))
    got = {name: getattr(data, name) for name in contact_assemble.BINDING.writes}
    match = metrics.match_contacts(mjm, frame.contacts, got, 'contact_assemble', table, level,
                                   data.dtype.type, params=True, pointwise=True, replay=frame.replay)
    for result in match.results:
        assert result.ok, result.line()
    valid = np.zeros_like(hit)
    for env, (record, mapping) in enumerate(zip(frame.contacts, match.slot_to_mj, strict=True)):
        indices = np.flatnonzero(record['active'])
        valid[env, record['geom'][indices, 0]] = True
        assert data.ncon[env] == min(1, len(indices)) == len(mapping)
        if not len(indices):
            assert data.contact_cand[env, 0] == -1
            continue
        best = indices[np.argmin(record['dist'][indices])]
        index = mapping[0]
        if data.dtype == np.float64:
            assert index == best
        else:
            assert index in indices and record['dist'][index] == record['dist'][best]
        assert data.contact_cand[env, 0] == record['geom'][index, 0], 'stale source'
    np.testing.assert_array_equal(data.cand_dist < 0, valid)
    rows = np.flatnonzero(data.ncon)
    owners = data.contact_cand[rows, 0]
    np.testing.assert_array_equal(data.contact_geom[rows, 0], PAIRS[owners])
    np.testing.assert_array_equal(data.contact_dim, 3)
    for field in ('dist', 'pos', 'frame'):
        slots = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(slots[rows, 0], getattr(data, 'cand_' + field)[rows, owners])
        np.testing.assert_array_equal(slots[data.ncon == 0], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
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
    rounded = mjref.round_model_f32(original)
    model = loader.put_model(rounded).cast(np.float32)
    reference = loader.put_model(original).cast(np.float64)
    probes = _probes(model)
    for size in SIZES:
        for frame in _trace(original, reference, size, np.float64):
            _check(frame, table)
        frames = list(_trace(rounded, model, size, np.float32, probes))
        yield size, frames, table, probes


@pytest.fixture(scope='module')
def traces():
    with pytest.MonkeyPatch.context():
        yield {size: (frames, table) for size, frames, table, _ in _run()}


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('step', range(len(PATH)))
def test_projection(traces, size, step):
    frames, table = traces[size]
    frame = frames[step]
    _check(frame, table)
    data = frame.data
    axis = data.geom_xmat[0, 2, :, 2]
    projection = (data.geom_xpos[0, 0] - data.geom_xpos[0, 2]) @ axis
    half = frame.mjm.geom_size[2, 1]
    if step < 2:
        assert projection < -half
    elif 2 < step < 8 or step == 15:
        assert -half < projection < half
    elif 8 < step < 15:
        assert projection > half
    if step:
        assert not np.array_equal(axis, frames[step - 1].data.geom_xmat[0, 2, :, 2])
    assert data.contact_cand[0, 0] == (-1 if 11 <= step <= 13 else 0)
    if size > 1:
        assert {item.data.contact_cand[2, 0] for item in frames} >= {0, 1}
        assert any(item.data.ncon[0] != item.data.ncon[-1] for item in frames)


def test_alternate_tie(traces):
    frames, table = traces[7]
    frame = frames[2]
    data = frame.data
    assert frame.contacts[1]['active'].sum() == 2
    other = 1 - data.contact_cand[1, 0]
    changes = {'contact_geom': data.contact_geom.copy(), 'contact_cand': data.contact_cand.copy()}
    changes['contact_geom'][1, 0] = PAIRS[other]
    changes['contact_cand'][1, 0] = other
    _check(replace(frame, data=data.replace(**changes)), table)


@pytest.mark.parametrize('fault', ['endpoint', 'reentry', 'normal', 'environment', 'source'])
def test_corruption(traces, fault):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact

    frames, table = traces[129]
    current = frames[14 if fault == 'reentry' else 5]
    data = current.data
    _check(current, table)
    changes = {}
    if fault == 'endpoint':
        distance = data.cand_dist.copy()
        endpoint = data.geom_xpos[0, 2] - data.geom_xmat[0, 2, :, 2] * current.mjm.geom_size[2, 1]
        distance[0, 0] = np.linalg.norm(endpoint - data.geom_xpos[0, 0]) - current.mjm.geom_size[[0, 2], 0].sum()
        changes['cand_dist'] = distance
        reason = 'cand_dist'
    elif fault == 'reentry':
        for name in _contact_compact.BINDING.writes:
            changes[name] = getattr(data, name).copy()
            changes[name][0] = getattr(frames[13].data, name)[0]
        reason = 'contact_set'
    elif fault == 'source':
        changes['contact_cand'] = data.contact_cand.copy()
        changes['contact_cand'][0, 0] = 1
        reason = 'stale source'
    else:
        changes['cand_frame'] = data.cand_frame.copy()
        changes['cand_frame'][0] = frames[4].data.cand_frame[0] if fault == 'normal' else data.cand_frame[-1]
        reason = 'cand_frame'
    with pytest.raises(AssertionError, match=reason):
        _check(replace(current, data=data.replace(**changes)), table)
