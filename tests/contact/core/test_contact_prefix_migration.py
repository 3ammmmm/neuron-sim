"""A disappearing plane prefix moves two persistent sphere contacts."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support import compiled

XML = '''<mujoco>
  <custom><numeric name="max_contact_points" data="4"/></custom>
  <worldbody>
    <geom type="plane" size="5 5 .1" contype="1" conaffinity="2"/>
    <replicate count="3"><body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body></replicate>
    <replicate count="2"><body><freejoint/><geom size=".125" contype="4" conaffinity="4"/></body></replicate>
    <replicate count="2"><body><freejoint/><geom size=".125" contype="8" conaffinity="8"/></body></replicate>
  </worldbody>
</mujoco>'''
PAIRS = np.array([[0, 1], [0, 2], [0, 3], [4, 5], [6, 7]])
STAGES = ('full', 'clear', 'restore')


def _frame(mjm, dtype, stage, nenv):
    from tests.support.mujoco_reference import mjref

    positions, rotations, records = [], [], []
    for env in range(nenv):
        phase = stage if nenv == 1 or env >= 127 else (stage + env + 1) % 3
        source = mujoco.MjData(mjm)
        xyz = source.qpos.reshape(-1, 7)[:, :3]
        xyz[:, 0] = env / 64 + stage / 8
        xyz[:, 1] = [-3, -2, -1, 1, 1, 2, 2]
        xyz[:3, 2] = ((.042, .042, .5), (.5, .5, .5), (.5, .036, .055))[phase]
        xyz[3:, 2] = 1
        xyz[4] += (.196 + stage * .004, .02 * (stage - 1), .01)
        xyz[6] += (.015, .23, .012 * (1 - stage))
        source.qpos[:] = source.qpos.astype(dtype)
        mujoco.mj_kinematics(mjm, source)
        source.geom_xpos[:] = source.geom_xpos.astype(dtype)
        source.geom_xmat[:] = source.geom_xmat.astype(dtype)
        positions.append(source.geom_xpos.copy())
        rotations.append(source.geom_xmat.copy())
        mujoco.mj_collision(mjm, source)
        record = mjref.contacts(mjm, source)
        assert record['active'].all() and source.ncon == (4, 2, 4)[phase]
        records.append(record)
    return np.array(positions, dtype), np.array(rotations, dtype), records


def _check_slots(data, records):
    counts = np.array([len(record['geom']) for record in records])
    np.testing.assert_array_equal(data.ncon, counts, err_msg='current count')
    active = np.arange(4) < counts[:, None]
    np.testing.assert_array_equal(data.contact_cand >= 0, active, err_msg='compact prefix')
    np.testing.assert_array_equal(data.contact_dist < data.contact_includemargin, active)
    for env, record in enumerate(records):
        pairs = record['geom'][np.argsort(record['dist'], kind='stable')]
        prefix = len(pairs) - 2
        np.testing.assert_array_equal(pairs[prefix:], PAIRS[3:])
        np.testing.assert_array_equal(data.contact_cand[env, prefix:prefix + 2], [3, 4], err_msg='sphere start')
        valid = (PAIRS[:, None] == pairs).all(axis=2).any(axis=1)
        np.testing.assert_array_equal(data.cand_dist[env] < 0, valid)
        selected = data.contact_cand[env, :len(pairs)]
        np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(valid))
        np.testing.assert_array_equal(data.contact_geom[env, :len(pairs)], PAIRS[selected])
        if data.dtype == np.float64 or record['dist'].min() != np.sort(record['dist'])[1]:
            np.testing.assert_array_equal(PAIRS[selected], pairs)
    rows, slots = np.nonzero(active)
    sources = data.contact_cand[rows, slots]
    np.testing.assert_array_equal(data.contact_cand[~active], -1)
    for field in ('dist', 'pos', 'frame'):
        actual = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(actual[active], getattr(data, 'cand_' + field)[rows, sources], err_msg=field)
        np.testing.assert_array_equal(actual[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    assert not data.flags.any() and not data.overflow_count.any()


def _check(mjm, model, frame, data):
    from tests.support.mujoco_reference import metrics

    positions, rotations, records = frame
    _check_slots(data, records)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, pos, mat, record)
                  for pos, mat, record in zip(positions, rotations, records, strict=True)]
    match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype.type,
                                   params=True, pointwise=replay is None, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert match.count == data.ncon.sum()


def _trace(mjm, backend, nenv, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    model = loader.put_model(mjm).cast(np.float64 if backend == 'reference' else np.float32)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert (layout.ncand, layout.ncon_max) == (5, 4)
    data = loader.make_data(model, nenv, model.dtype)
    if backend != 'reference':
        plan = contact_assemble.build(model)
        assert plan.info == (('broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere',
                              'contact_compact'),)
    if backend == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

        def launch(leaf, *args):
            folder = tmp_path_factory.mktemp('prefix')
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

    history = []
    for stage in range(len(STAGES)):
        frame = _frame(mjm, model.dtype, stage, nenv)
        data = data.replace(geom_xpos=frame[0].copy(), geom_xmat=frame[1].reshape(data.geom_xmat.shape).copy())
        if backend == 'nki':
            with _testing.simulator_only():
                data = plan.simulate(data)
        elif backend == 'trn2':
            data = plan.run(data, launch)
        else:
            data = numpy_ref.run(model, data)
        history.append((mjm, model, frame, data))
    return history


@pytest.fixture(scope='module', params=[1, 130])
def scenes(request, tmp_path_factory):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML)
    yield mjref.round_model_f32(mjm), request.param, _trace(mjm, 'reference', request.param, tmp_path_factory)


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def trace(request, scenes, tmp_path_factory):
    return _trace(scenes[0], request.param, scenes[1], tmp_path_factory)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('stage', range(len(STAGES)), ids=STAGES)
def test_prefix_migration(trace, scenes, stage):
    _check(*trace[stage])
    _check(*scenes[2][stage])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reject_stale_prefix(trace):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    previous = trace[0][-1]
    mjm, model, frame, current = trace[1]
    _check(mjm, model, frame, current)
    with pytest.raises(AssertionError, match='current count'):
        _check_slots(current.replace(ncon=previous.ncon), frame[2])
    stale = {name: getattr(current, name).copy() for name in contact_assemble.BINDING.writes
             if name.startswith('contact_')}
    for values in stale.values():
        values[-1] = np.roll(values[-1], 2, axis=0)
    with pytest.raises(AssertionError, match='compact prefix'):
        _check_slots(current.replace(**stale), frame[2])
    if current.nenv > 1:
        copied = {name: getattr(current, name).copy() for name in contact_assemble.BINDING.writes}
        for values in copied.values():
            values[128] = values[127]
        with pytest.raises(AssertionError, match='pos'):
            _check(mjm, model, frame, current.replace(**copied))
