"""Four successive sphere assemblies, including a broadphase exit and re-entry."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.constraint.core.test_efc_jac import compile_program


def _scene():
    ball = '<body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body>'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom size=".25" contype="1" conaffinity="2"/>{ball * 2}</worldbody>
    </mujoco>''')


def _positions(nenv):
    quats = np.random.default_rng(1248).normal(size=(nenv, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rotations = np.empty((nenv, 9))
    for quat, matrix in zip(quats, rotations, strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
    rotations = rotations.reshape(nenv, 3, 3)
    for stage in range(4):
        direction = rotations[:, :, stage // 2]
        role = np.arange(nenv) % 4
        touching = np.choose(role, [stage % 2 == 0, False, True, stage % 2 == 1])
        radius = np.where(touching, .359375 - stage / 64, .75 + stage / 16)
        centers = np.empty((nenv, 2, 3))
        centers[:, 0] = direction * radius[:, None]
        centers[:, 1] = -direction
        if nenv >= 7:
            centers[4, 1] = -centers[4, 0]
            centers[5, 1] *= .3125 if stage % 2 else .875
            centers[6, 1] *= .34375
        if nenv == 129:
            gaps = np.arange(-20, 21) * 2.**-20
            centers[7:48, 0] = 0
            centers[7:48, 0, stage // 2] = .375 + (-1)**stage * gaps
        yield centers


def _reference(mjm, centers, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    source = mujoco.MjData(mjm)
    expected, replay = [], []
    rounded = centers.astype(dtype)
    for pair in rounded:
        source.qpos.reshape(2, 7)[:, :3] = pair
        mujoco.mj_kinematics(mjm, source)
        mujoco.mj_collision(mjm, source)
        record = mjref.contacts(mjm, source)
        expected.append(record)
        replay.append(metrics.replay32_source(mjm, source.geom_xpos.copy(), source.geom_xmat.copy(), record))
    hit = np.linalg.norm(rounded.astype(np.float64), axis=-1) <= mjm.geom_size[0, 0] + mjm.geom_size[1:, 0]
    return expected, replay, hit


def _run(plan, data, mode, folder):
    from tests.support import kernel_contract_checks as _testing

    if mode == 'nki':
        with _testing.simulator_only():
            return plan.simulate(data)
    launches = []

    def compiled(leaf, *args):
        directory = folder / str(len(launches))
        directory.mkdir(parents=True)
        outputs, _, counts = compile_program(leaf, args, directory)
        assert counts
        launches.append(leaf.function)
        return outputs

    result = plan.run(data, compiled)
    assert launches == [plan.steps[0].function] * ((data.nenv + 127) // 128)
    return result


def _check(mjm, model, table, data, expected, replay, hit, dropped):
    from tests.support.mujoco_reference import metrics

    for field in ('broadphase_geom', 'contact_cand', 'contact_geom', 'contact_dim', 'ncon'):
        assert getattr(data, field).dtype.kind in 'iu'
    np.testing.assert_array_equal(data.pair_hit, hit, err_msg='current broadphase mask')
    pairs = np.array([[0, 1], [0, 2]])
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], pairs, -1))
    match = metrics.match_contacts(mjm, expected, loader.get_data(model, data), 'contact_assemble', table,
                                   data.dtype.name, data.dtype.type, params=True, pointwise=data.dtype == np.float64,
                                   replay=replay)
    for report in match.results:
        assert report.ok, report.line()
    owners = np.full(data.nenv, -1, dtype=int)
    valid = np.zeros_like(hit)
    records = []
    for env, (record, mapping) in enumerate(zip(expected, match.slot_to_mj, strict=True)):
        active = np.flatnonzero(record['active'])
        valid[env, record['geom'][active, 1] - 1] = True
        records.extend((env, record['geom'][index, 1] - 1, index) for index in active)
        if not len(active):
            assert not mapping
            continue
        best = active[np.argmin(record['dist'][active])]
        assert set(mapping) == {0}
        chosen = mapping[0]
        if data.dtype == np.float64:
            assert chosen == best
        else:
            depth = record['dist'][best]
            band = 16 * np.finfo(np.float32).eps * abs(depth)
            assert chosen in active and abs(record['dist'][chosen] - depth) <= band
        owners[env] = record['geom'][chosen, 1] - 1
    np.testing.assert_array_equal(data.cand_dist < 0, valid)
    np.testing.assert_array_equal(data.ncon, valid.any(axis=1))
    np.testing.assert_array_equal(data.contact_cand[:, 0], owners)
    rows = np.flatnonzero(owners >= 0)
    np.testing.assert_array_equal(data.contact_geom[rows, 0], pairs[owners[rows]])
    np.testing.assert_array_equal(data.contact_dim[rows, 0], 3)
    for field in ('dist', 'pos', 'frame'):
        contact = getattr(data, 'contact_' + field)[:, 0]
        candidates = getattr(data, 'cand_' + field)
        np.testing.assert_array_equal(contact[rows], candidates[rows, owners[rows]])
        np.testing.assert_array_equal(contact[owners < 0], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
        if records:
            actual = np.array([candidates[env, slot] for env, slot, _ in records])
            wanted = np.array([expected[env][field][index] for env, _, index in records]).reshape(actual.shape)
            floor, tol = table.lookup('narrowphase_sphere_sphere', 'cand_' + field, data.dtype.name)
            report = metrics.check_array('cand_' + field, actual, wanted, floor, tol, data.dtype.type)
            assert report.ok, report.line()
    np.testing.assert_array_equal(data.overflow_count[:, flags.counter_index('contact_overflow')], dropped)
    np.testing.assert_array_equal(data.flags, (dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request):
    yield request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def trace(backend, request, tmp_path_factory):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    nenv = request.param
    folder = tmp_path_factory.mktemp('reentry')
    table = metrics.Tolerances.load()
    frames = []
    for dtype in (np.float64, np.float32):
        mjm = _scene() if dtype == np.float64 else mjref.round_model_f32(_scene())
        model = loader.put_model(mjm).cast(dtype)
        layout = make_contact_layout(model)
        np.testing.assert_array_equal(layout.pair_geom, [[0, 1], [0, 2]])
        assert layout.ncand == 2 and layout.ncon_max == 1
        if dtype == np.float32:
            plan = contact_assemble.build(model)
            assert plan.info == (('broadphase', 'narrowphase_sphere_sphere', 'contact_compact'),)
        data = loader.make_data(model, nenv, dtype)
        dropped = np.zeros(nenv, dtype=int)
        for stage, centers in enumerate(_positions(nenv)):
            expected, replay, hit = _reference(mjm, centers, dtype)
            dropped += [max(0, record['active'].sum() - 1) for record in expected]
            positions = np.zeros_like(data.geom_xpos)
            positions[:, 1:] = centers
            data = data.replace(geom_xpos=positions, geom_xmat=np.broadcast_to(
                np.eye(3, dtype=dtype), data.geom_xmat.shape).copy())
            reference = numpy_ref.run(model, data)
            if dtype == np.float64:
                data = reference
                _check(mjm, model, table, data, expected, None, hit, dropped)
            else:
                data = _run(plan, data, backend, folder / str(stage))
                for field in ('cand_dist', 'cand_pos', 'cand_frame'):
                    floor, tol = table.lookup('narrowphase_sphere_sphere', field, 'kernel')
                    report = metrics.check_array(field, getattr(data, field), getattr(reference, field),
                                                 floor, tol, dtype)
                    assert report.ok, report.line()
                frames.append((mjm, model, table, data, expected, replay, hit, dropped.copy()))
    return frames


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('stage', range(4), ids=['enter', 'exit', 'reenter', 'leave'])
def test_pair_reentry(trace, stage):
    _check(*trace[stage])
    data = trace[stage][3]
    assert data.ncon[0] == (stage % 2 == 0)
    if data.nenv > 1:
        np.testing.assert_array_equal(data.ncon[1:4], [0, 1, stage % 2])
        if stage % 2 == 0:
            tied = trace[stage][4][4]
            assert tied['active'].sum() == 2 and tied['dist'][0] == tied['dist'][1]
    if data.nenv == 129:
        assert np.unique(data.cand_dist[7:48, 0]).size == 41
        assert data.ncon[-1] == (stage % 2 == 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['frozen_mask', 'old_normal'])
def test_reject_stale_state(trace, fault):
    first = trace[0][3]
    frame = trace[1 if fault == 'frozen_mask' else 2]
    _check(*frame)
    data = frame[3]
    if fault == 'frozen_mask':
        broken = data.replace(pair_hit=first.pair_hit, broadphase_geom=first.broadphase_geom)
        reason = 'current broadphase mask'
    else:
        candidates, contacts = data.cand_frame.copy(), data.contact_frame.copy()
        candidates[0, 0, 0] = contacts[0, 0, 0] = first.cand_frame[0, 0, 0]
        broken = data.replace(cand_frame=candidates, contact_frame=contacts)
        reason = 'contact_frame'
    with pytest.raises(AssertionError, match=reason):
        _check(*frame[:3], broken, *frame[4:])
