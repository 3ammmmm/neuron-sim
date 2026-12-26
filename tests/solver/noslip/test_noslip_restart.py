from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.noslip import noslip_restart as restart
from neuron_sim.solver.noslip.noslip_step.static import BINDING, STAGES
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.types import ConstraintType
from tests.support import fixtures as testing


def _scene(cone='elliptic', dtype=np.float64, loss=0, cap=1):
    mjm = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option cone="{cone}" jacobian="dense"><flag island="disable"/></option>
      <custom><numeric name="max_contact_points" data="{cap}"/></custom>
      <worldbody>
        <geom type="plane" size="4 4 .1"/>
        <body pos="-1 0 .25"><joint type="free" frictionloss="{loss}"/>
          <geom type="sphere" size=".125" mass="1" contype="0"/></body>
        <body pos="1 0 .25"><freejoint/>
          <geom type="sphere" size=".125" mass="1" contype="0"/></body>
      </worldbody>
    </mujoco>''')
    if dtype == np.float32:
        from tests.support.mujoco_reference import mjref

        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm)
    return mjm, replace(model, dtype=dtype, opt=replace(model.opt, noslip_iterations=1))


def _frame(mjm, model, contacts, previous=None):
    sources = []
    for env, contact in enumerate(contacts):
        source = mujoco.MjData(mjm)
        source.qpos[[1, 8]] = env / 8
        source.qvel[[0, 6]] = [.03125, -.03125]
        if previous is not None:
            for name in ('qpos', 'qvel', 'qacc_warmstart', 'time'):
                setattr(source, name, getattr(previous, name)[env])
        for ball, height in zip('AB', (2, 9), strict=True):
            if ball not in contact:
                source.qpos[height] = .25
            elif source.qpos[height] >= .125:
                source.qpos[height] = .123046875
        sources.append(source)
    base = testing.staged(mjm, sources, *STAGES)
    return loader.put_data(mjm, base, model, model.dtype), sources


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('loss', [0, .015625])
def test_replay(monkeypatch, dtype, cone, loss):
    mjm, model = _scene(cone, dtype, loss)
    history = {}
    previous = None
    for contacts in [('A', 'B', ''), ('A', '', 'B'), ('B', 'A', 'B'), ('', '', '')]:
        data, sources = _frame(mjm, model, contacts, previous)
        np.testing.assert_array_equal(data.contact_cand[:, 0], [{'': -1, 'A': 0, 'B': 1}[key] for key in contacts])
        before = {name: getattr(data, name).copy() for name in (*BINDING.reads, 'qacc_warmstart')}
        restored = restart.restore(model, data, history)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(restored, name), value, err_msg=name)
        result = noslip_step.run(model, restored)
        mjm.opt.noslip_iterations = 1
        expected = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_forward'), model, dtype)
        mjm.opt.noslip_iterations = 0
        fields = ('efc_force', 'qfrc_constraint', 'qacc')
        got = {name: getattr(result, name) for name in fields}
        want = {name: getattr(expected, name) for name in fields}
        testing.assert_fields(got, want, 'solve_newton@validation', dtype=dtype)
        if dtype == np.float32:
            for name in fields:
                assert np.all(abs(got[name] - want[name]) <= 16 * np.finfo(dtype).eps * (1 + abs(want[name])))
        np.testing.assert_array_equal(result.solver_niter, data.solver_niter + data.efc_active.any(axis=1))
        if any(contacts):
            assert np.any(result.efc_force != data.efc_force)
        previous = integrate_euler.run(model, result)
        np.testing.assert_array_equal(previous.qacc_warmstart, result.qacc)
        history = restart.snapshot(result)
        assert history == {}
        for name in BINDING.writes:
            getattr(result, name).fill(-123)


@pytest.fixture
def frame():
    mjm, model = _scene()
    data, _ = _frame(mjm, model, ['A', 'A', ''])
    return model, data


def test_contract(frame, monkeypatch):
    model, data = frame
    assert restart.RESTORE_MAP == {}
    assert restart.INVALIDATE == BINDING.writes == ('efc_force', 'qfrc_constraint', 'qacc', 'solver_niter')
    monkeypatch.setattr(noslip_step, 'run', lambda *_: pytest.fail('unexpected solve'))
    assert restart.restore(model, data, restart.snapshot(data)) is data


@pytest.mark.parametrize('field', [*BINDING.writes, 'contact_friction', 'qacc_warmstart', 'tangent_delta'])
def test_reject_history_pollution(frame, field):
    model, data = frame
    with pytest.raises(ValueError, match='persistent'):
        restart.restore(model, data, {field: getattr(data, field, np.zeros(3))})


def test_owner_even_for_identical_ids(frame):
    model, data = frame
    restart.restore(model, data, {}, contact_env=[[0], [1], [-1]])
    with pytest.raises(ValueError, match='environment'):
        restart.restore(model, data, {}, contact_env=[[1], [0], [-1]])


# A wrong row kind is a nonzero one: an all-zero contact suffix is the blank key a Sim stores in its contact
# slots (docs/topics/constraints.md), which a restore reads as the layout keys.
@pytest.mark.parametrize('field,value', [('contact_cand', 2), ('contact_cand', -2), ('contact_cand', 1),
                                         ('contact_geom', [0, 2]), ('contact_dim', 4), ('efc_id', 1),
                                         ('efc_type', int(ConstraintType.CONTACT_PYRAMIDAL)), ('ncon', 0),
                                         ('cand_dist', 0)])
def test_invalid_reference(frame, field, value):
    model, data = frame
    changed = getattr(data, field).copy()
    changed[0, ...] = value
    with pytest.raises(ValueError):
        restart.restore(model, data.replace(**{field: changed}), {})


def test_foreign_candidate_position(frame):
    model, data = frame
    positions = data.contact_pos.copy()
    positions[0] = positions[1]
    with pytest.raises(ValueError, match='contact_pos'):
        restart.restore(model, data.replace(contact_pos=positions), {})


def test_released_slot_still_referenced(frame):
    model, data = frame
    active = data.efc_active.copy()
    active[2, 1] = True
    with pytest.raises(ValueError, match='constraint'):
        restart.restore(model, data.replace(efc_active=active), {})


def test_duplicate_within_environment():
    mjm, model = _scene(cap=2)
    data, _ = _frame(mjm, model, ['AB'])
    restart.restore(model, data, {})
    with pytest.raises(ValueError, match='duplicate'):
        restart.restore(model, data.replace(contact_cand=np.zeros_like(data.contact_cand)), {})
    with pytest.raises(ValueError, match='fixed slot'):
        restart.restore(model, data.replace(contact_cand=data.contact_cand[:, ::-1]), {})


def test_empty_layout():
    mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 7, np.float32)
    assert restart.restore(model, data, {}) is data


def test_bad_slot_axis(frame):
    model, data = frame
    with pytest.raises(ValueError, match='contact_geom layout'):
        restart.restore(model, data.replace(contact_geom=data.contact_geom[:, :0]), {})
