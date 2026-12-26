"""Point velocities and a two-body work ledger at Euler's left endpoint."""

from copy import copy
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.contact.core.contact_force import contact_force
from tests.solver.sleep.test_newton_islands_reference import DTYPES, TABLE, _slots, c_reference, metrics, mjref


def _scene(dtype, friction):
    model = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option timestep=".002" cone="elliptic" solver="Newton" integrator="Euler">
        <flag island="disable"/>
      </option>
      <default><geom friction="{friction} .005 .0001"/></default>
      <worldbody>
        <body name="support">
          <joint type="slide" axis="1 0 0"/>
          <geom type="box" size="1 1 .0625" mass="2"/>
        </body>
        <body name="load" pos="0 0 .1875">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <joint type="hinge" axis="0 1 0"/>
          <geom type="sphere" size=".125" mass="1"/>
        </body>
      </worldbody>
    </mujoco>''')
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    state = mujoco.MjData(model)
    state.qpos[3] = -.003
    return model, loader.put_model(model).cast(dtype), state


@dataclass(frozen=True)
class Ledger:
    velocity: np.ndarray
    slip: np.ndarray
    force: np.ndarray
    power: np.ndarray
    loss: float
    drive: float


def _ledger(engine, data, slot):
    bodies = engine.geom_bodyid[data.contact_geom[0, slot]]
    motion = data.cvel[0, bodies]
    offset = data.contact_pos[0, slot] - data.subtree_com[0, engine.body_rootid[bodies]]
    velocity = motion[:, 3:] + np.cross(motion[:, :3], offset)
    tangent = data.contact_frame[0, slot].reshape(3, 3)[1:]
    slip = tangent @ (velocity[1] - velocity[0])
    wrench = contact_force(engine, data)[0, slot]
    force = wrench[1:3] @ tangent
    power = np.array([-velocity[0] @ force, velocity[1] @ force])
    return Ledger(velocity, slip, force, power, -wrench[1:3] @ slip, data.qfrc_applied[0] @ data.qvel[0]), wrench


def _reference(model, solved):
    contact = solved.contact[0]
    velocity = []
    for geom in contact.geom:
        twist = np.empty(6)
        mujoco.mj_objectVelocity(model, solved, mujoco.mjtObj.mjOBJ_GEOM, geom, twist, 0)
        velocity.append(twist[3:] + np.cross(twist[:3], contact.pos - solved.geom_xpos[geom]))
    wrench = np.empty(6)
    mujoco.mj_contactForce(model, solved, 0, wrench)
    assert wrench[0] > 0
    frame = contact.frame.reshape(3, 3)
    force = frame.T @ wrench[:3] - frame[0] * wrench[0]
    bodies = model.geom_bodyid[contact.geom]
    assert set(bodies) == {model.body('support').id, model.body('load').id}
    work = solved.qvel * solved.qfrc_constraint
    power = np.array([work[model.dof_bodyid == body].sum() for body in bodies])
    power[bodies == model.body('load').id] -= work[3]
    slip = solved.efc_vel[1:3]
    return Ledger(np.array(velocity), slip, force, power, -power.sum(), solved.qfrc_applied[0] * solved.qvel[0])


def _check_ledger(got, want, dtype):
    ratios = []
    for field in vars(want):
        expected = getattr(want, field)
        scale = np.abs(expected)
        if field == 'loss':
            scale = np.abs(want.power).sum()
        error = np.abs(np.asarray(getattr(got, field), dtype=np.float64) - expected)
        ratio = np.max(error / (16 * np.finfo(dtype).eps * (1 + scale)))
        assert ratio <= 1, (field, got, want, ratio)
        ratios.append(ratio)
    return max(ratios)


def _fields(data, reference, segment, fields):
    for field in fields:
        rule = TABLE.for_model('custom').lookup(segment, field, data.dtype.name, 1 if segment == 'step' else None)
        result = metrics.check_array(field, getattr(data, field), np.array([getattr(reference, field)]),
                                     *rule, data.dtype)
        assert result.ok, result.line()


def _sample(model, engine, state, dtype):
    if dtype == np.float32:
        mjref.round_data_f32(state)
    source, solved = c_reference(model, state, dtype)
    assert source.ncon == 1 and source.nefc == 3 and source.contact[0].efc_address == 0
    entry = loader.put_data(model, [source], engine, dtype)
    with mjref.blocked() as blocked:
        data = com_vel.run(engine, contact_assemble.run(engine, entry))
        result = solve_newton.run(engine, data)
        advanced = integrate_euler.run(engine, result)
    assert not blocked
    _fields(data, source, 'com_vel', ('cvel',))
    rows = _slots(model, source, data, 0, 'custom')
    slot, = np.unique(data.efc_id[0, rows])
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, data.dtype.name,
                                  qacc=result.qacc[0], efc_force=result.efc_force[0, rows],
                                  qfrc_constraint=result.qfrc_constraint[0])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()
    replay = copy(source)
    replay.qacc[:] = result.qacc[0]
    replay.qfrc_constraint[:] = result.qfrc_constraint[0]
    mujoco.mj_Euler(model, replay)
    _fields(advanced, replay, 'integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart'))
    replay = copy(solved)
    replay.efc_force[:] = result.efc_force[0, rows]
    mujoco.mj_mulJacTVec(model, replay, replay.qfrc_constraint, replay.efc_force)
    actual, wrench = _ledger(engine, result, slot)
    report = metrics.check_contact_force(model, replay, wrench[None], data.dtype.name)
    assert report.ok, report.line()
    ratio = _check_ledger(actual, _reference(model, replay), dtype)
    forces = np.zeros_like(result.efc_force)
    forces[0, rows] = solved.efc_force
    got, wrench = _ledger(engine, data.replace(efc_force=forces), slot)
    report = metrics.check_contact_force(model, solved, wrench[None], data.dtype.name)
    assert report.ok, report.line()
    want = _reference(model, solved)
    mujoco.mj_step(model, state)
    assert not state.warning.number.any()
    _fields(advanced, state, 'step', ('qpos', 'qvel', 'time'))
    return got, want, ratio


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('friction', [.25, .75])
@pytest.mark.parametrize('support,load,lateral,spin', [
    (.61, .61, 0., 0.), (.84, .21, 0., 0.), (.19, .92, 0., 0.),
    (-.73, .48, 0., 0.), (.52, -.39, .35, 0.), (.32, .32, 0., 2.5),
])
def test_moving_support(dtype, friction, support, load, lateral, spin, record_property):
    model, engine, state = _scene(dtype, friction)
    state.qvel[:] = support, load, lateral, 0., spin
    got, want, ratio = _sample(model, engine, state, dtype)
    record_property('max_ratio', float(max(ratio, _check_ledger(got, want, dtype))))
    assert got.drive == 0
    if support == load and spin == 0:
        assert not got.slip.any() and got.loss == 0
    else:
        assert got.loss > 0 and want.loss > 0


@pytest.mark.parametrize('dtype', DTYPES)
def test_driven_reversals(dtype, record_property):
    model, engine, state = _scene(dtype, .4)
    history = []
    reference = []
    ratios = []
    speeds = []
    for drive in (100, -200, 200, -200):
        for step in range(6):
            state.qfrc_applied[0] = drive if step == 0 else 0
            got, want, ratio = _sample(model, engine, state, dtype)
            ratios.extend((ratio, _check_ledger(got, want, dtype)))
            history.append(got)
            reference.append(want)
            if step == 0:
                speeds.append(state.qvel[0])
            else:
                assert got.loss > 0
    np.testing.assert_array_equal(np.sign(speeds), [1, -1, 1, -1])
    assert not history[0].slip.any() and history[0].drive == 0
    for field in ('slip', 'force'):
        vectors = [getattr(item, field) for item in history[1::6]]
        assert all(first @ second < 0 for first, second in zip(vectors[:-1], vectors[1:], strict=True))
    powers = np.array([[*item.power, item.drive, item.loss] for item in history], dtype=dtype)
    terms = model.opt.timestep * np.array([[*item.power, item.drive, item.loss] for item in reference])
    work = (dtype(model.opt.timestep) * powers).sum(axis=0)
    bound = 16 * np.finfo(dtype).eps * len(history) * (np.abs(terms).sum(axis=0) + 1)
    ratios.append(np.max(np.abs(work - terms.sum(axis=0)) / bound))
    assert max(ratios) <= 1
    assert abs(work[0] + work[1] + work[3]) <= bound[[0, 1, 3]].sum()
    assert work[2] < 0 < work[3]
    record_property('drive_work', float(work[2]))
    record_property('sliding_loss', float(work[3]))
    record_property('max_ratio', float(max(ratios)))


@pytest.mark.parametrize('fault', ['one_side', 'reverse', 'double'])
def test_reject_bad_ledger(fault):
    model, engine, state = _scene(np.float64, .5)
    state.qvel[:2] = .8, .2
    got, want, _ = _sample(model, engine, state, np.float64)
    _check_ledger(got, want, np.float64)
    bad = {'one_side': replace(got, slip=state.contact[0].frame.reshape(3, 3)[1:] @ got.velocity[1]),
           'reverse': replace(got, force=-got.force), 'double': replace(got, power=2 * got.power)}
    with pytest.raises(AssertionError):
        _check_ledger(bad[fault], want, np.float64)
