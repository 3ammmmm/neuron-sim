"""Per-environment body records reach xipos, xfrc_applied, gravity compensation, fluid forces and subtree momentum.

A Sim on cpu with ``ns.rigid.Options(body_override=...)`` is compared with MuJoCo on the model recompiled with
each environment's records (mass, centre of mass, central inertia; inertia frame from its principal axes).
"""

import copy

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.rigid.core.body_override_com_pos.static import needs_host_records, record_consumers, records
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.runtime import loader

NENV = 2

# A free body with an offset, rotated inertial frame and a hinged child; no geoms, so no contacts.
TREE = """
<mujoco><option gravity="0 0 -9.81" {option}/><compiler fusestatic="false"/><worldbody>
  <body name="base" pos="0 0 1" euler="10 20 30"><freejoint/>
    <inertial mass="2" pos=".1 -.05 .02" euler="15 25 35" diaginertia=".03 .04 .05"/>
    <body name="arm" pos=".3 0 0" gravcomp="{gravcomp}"><joint axis="0 1 0" pos="-.1 0 0"/>
      <inertial mass=".7" pos=".1 0 .02" diaginertia=".01 .012 .014"/>
    </body>
  </body>
</worldbody></mujoco>
"""

# A free box in a viscous, dense fluid with wind; the rotated geom gives the body a rotated inertial frame.
FLUID = """
<mujoco><option gravity="0 0 0" density="1.2" viscosity=".01" wind=".3 -.2 .1"/><worldbody>
  <body name="box" pos="0 0 1" euler="20 -10 40"><freejoint/>
    <geom type="box" size="{size}" mass="1.5" euler="30 0 15"/>
  </body>
</worldbody></mujoco>
"""


def _xml(option='', gravcomp=0):
    return TREE.format(option=option, gravcomp=gravcomp)


SUBTREE_SENSORS = """<sensor>
  <subtreelinvel body="base"/><subtreeangmom body="base"/><subtreelinvel body="arm"/><subtreeangmom body="arm"/>
</sensor></mujoco>"""


def _sensed_xml(option=''):
    return _xml(option).replace('</mujoco>', SUBTREE_SENSORS)


def _id(base, name):
    return mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, name)


def _state(base, seed=1407):
    rng = np.random.default_rng(seed)
    qpos = np.tile(base.qpos0, (NENV, 1))
    for row in qpos:
        mujoco.mj_integratePos(base, row, rng.normal(size=base.nv), .3)
    return qpos, rng.uniform(-.8, .8, (NENV, base.nv))


def _recompiled(base, tables, row):
    """``base`` with environment ``row``'s records as its own body parameters (as the model compiler would)."""
    model = copy.copy(base)
    model.body_mass[:] = tables['body_mass'][row]
    model.body_ipos[:] = tables['body_ipos'][row]
    model.body_sameframe[1:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    moments, axes = np.linalg.eigh(np.asarray(tables['body_inertia'][row], np.float64))
    model.body_inertia[:] = moments
    axes[np.linalg.det(axes) < 0, :, 0] *= -1
    for quat, matrix in zip(model.body_iquat, axes, strict=True):
        mujoco.mju_mat2Quat(quat, matrix.ravel())
    return model


def _forward(model, qpos, qvel, xfrc=None):
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    data.qpos[:], data.qvel[:] = qpos, qvel
    if xfrc is not None:
        data.xfrc_applied[:] = xfrc
    mujoco.mj_forward(model, data)
    return data


def _sim(xml, tables, qpos, qvel, xfrc=None):
    options = [] if tables is None else [ns.rigid.Options(body_override=tables)]
    sim = ns.Sim(xml, NENV, 'cpu', np.float64, options=options)
    sim.write(qpos=qpos, qvel=qvel)
    if xfrc is not None:
        sim.write(xfrc_applied=xfrc)
    sim.forward()
    return sim


def test_moved_centre_of_mass_reaches_xipos_and_applied_loads():
    xml = _xml()
    base = mujoco.MjModel.from_xml_string(xml)
    tables = model_overrides(loader.put_model(base), NENV, np.float64)
    trunk, arm = _id(base, 'base'), _id(base, 'arm')
    tables['body_ipos'][0, trunk] += (-.04, .03, .05)
    tables['body_ipos'][1, arm] += (.05, -.03, .02)
    tables['body_mass'][1] *= 2
    qpos, qvel = _state(base)
    xfrc = np.zeros((NENV, base.nbody, 6))
    xfrc[:, trunk] = (.4, -.1, .2, .03, -.02, .01)
    xfrc[:, arm] = (.3, -.2, .5, .05, .02, -.04)
    sim = _sim(xml, tables, qpos, qvel, xfrc)
    state = sim.read('xpos', 'xmat', 'xipos', 'qfrc_smooth', 'qfrc_bias')
    xmat = state['xmat'].reshape(NENV, base.nbody, 3, 3)
    expected = state['xpos'] + np.einsum('ebij,ebj->ebi', xmat, tables['body_ipos'])
    assert_allclose(state['xipos'], expected, rtol=1e-12, atol=1e-12)
    for row in range(NENV):
        reference = _forward(_recompiled(base, tables, row), qpos[row], qvel[row], xfrc[row])
        assert_allclose(state['xipos'][row], reference.xipos, rtol=1e-10, atol=1e-12)
        assert_allclose(state['qfrc_bias'][row], reference.qfrc_bias, rtol=1e-9, atol=1e-10)
        assert_allclose(state['qfrc_smooth'][row], reference.qfrc_smooth, rtol=1e-9, atol=1e-10)
    # The model's own xipos differs where a record moved the centre of mass.
    plain = _sim(xml, None, qpos, qvel, xfrc).read('xipos')['xipos']
    assert np.abs(plain[0, trunk] - state['xipos'][0, trunk]).max() > 1e-3
    assert np.abs(plain[1, arm] - state['xipos'][1, arm]).max() > 1e-3


def test_gravity_compensation_uses_each_environment_mass():
    xml = _xml(gravcomp=1)
    base = mujoco.MjModel.from_xml_string(xml)
    tables = model_overrides(loader.put_model(base), NENV, np.float64)
    arm = _id(base, 'arm')
    tables['body_mass'][1, arm] *= 2
    tables['body_ipos'][1, arm] += (.04, 0, -.03)
    qpos, qvel = _state(base)
    sim = _sim(xml, tables, qpos, qvel)
    assert record_consumers(sim._model) == ('gravity compensation',)
    assert needs_host_records(sim._model)
    found = records(sim._model, sim._data)
    assert_allclose(found[0], tables['body_mass'])
    actual = sim.read('qfrc_gravcomp')['qfrc_gravcomp']
    recompiled = _forward(_recompiled(base, tables, 1), qpos[1], qvel[1])
    plain = _forward(base, qpos[0], qvel[0])
    assert_allclose(actual[1], recompiled.qfrc_gravcomp, rtol=1e-9, atol=1e-12)
    assert_allclose(actual[0], plain.qfrc_gravcomp, rtol=1e-9, atol=1e-12)
    assert np.abs(recompiled.qfrc_gravcomp - _forward(base, qpos[1], qvel[1]).qfrc_gravcomp).max() > 1e-3


def test_record_consumers_of_plain_models():
    plain = loader.put_model(mujoco.MjModel.from_xml_string(_xml()))
    assert record_consumers(plain) == ()
    assert not needs_host_records(plain)
    compensated = loader.put_model(mujoco.MjModel.from_xml_string(_xml(gravcomp=1)))
    assert record_consumers(compensated) == ('gravity compensation',)
    assert not needs_host_records(compensated)
    fluid = loader.put_model(mujoco.MjModel.from_xml_string(_xml('density="1.2"')))
    assert record_consumers(fluid) == ('fluid forces',)
    weightless = loader.put_model(mujoco.MjModel.from_xml_string(
        _xml('', gravcomp=1).replace('gravity="0 0 -9.81"', 'gravity="0 0 0"')))
    assert record_consumers(weightless) == ()


@pytest.mark.simulator
@pytest.mark.parametrize('option, gravcomp, named', [('', 1, 'gravity compensation'),
                                                     ('viscosity=".01"', 0, 'fluid forces')])
def test_simulator_refuses_records_it_would_ignore(option, gravcomp, named):
    with pytest.raises(UnsupportedSettingError, match=named):
        ns.Sim(_xml(option, gravcomp), NENV, 'simulator', np.float32,
               options=[ns.rigid.Options(body_override=True)])


@pytest.mark.simulator
def test_simulator_attaches_records_without_gravity_compensation_or_fluid():
    sim = ns.Sim(_xml(), NENV, 'simulator', np.float32, options=[ns.rigid.Options(body_override=True)])
    assert not needs_host_records(sim._model)


@pytest.mark.simulator
def test_simulator_refuses_randomized_bodies_it_would_ignore():
    with pytest.raises(UnsupportedSettingError, match='fluid forces'):
        ns.Sim(FLUID.format(size='.05 .05 .1'), NENV, 'simulator', np.float32,
               options=[ns.randomize.Options(mass=(.5, 2.))])


def test_default_records_keep_the_fluid_forces():
    """Unchanged records keep the model's inertial frame, also with two equal principal moments (sides .1 .1 .2)."""
    xml = FLUID.format(size='.05 .05 .1')
    base = mujoco.MjModel.from_xml_string(xml)
    qpos, qvel = _state(base, 233)
    with_records = _sim(xml, True, qpos, qvel).read('qfrc_fluid', 'xipos')
    without = _sim(xml, None, qpos, qvel).read('qfrc_fluid', 'xipos')
    assert np.abs(without['qfrc_fluid']).max() > 1e-4
    assert_allclose(with_records['xipos'], without['xipos'], rtol=1e-12, atol=1e-14)
    assert_allclose(with_records['qfrc_fluid'], without['qfrc_fluid'], rtol=1e-12, atol=1e-14)


def test_rotated_record_inertia_and_moved_centre_give_the_recompiled_fluid_forces():
    xml = FLUID.format(size='.05 .08 .12')
    base = mujoco.MjModel.from_xml_string(xml)
    tables = model_overrides(loader.put_model(base), NENV, np.float64)
    box = _id(base, 'box')
    turn = np.empty(9)
    mujoco.mju_quat2Mat(turn, np.array([.9, .2, -.3, .25]) / np.linalg.norm([.9, .2, -.3, .25]))
    turn = turn.reshape(3, 3)
    tables['body_inertia'][1, box] = turn @ np.diag([.004, .007, .009]) @ turn.T
    tables['body_ipos'][1, box] = (.03, -.02, .04)
    tables['body_mass'][1, box] = 2.1
    qpos, qvel = _state(base, 377)
    actual = _sim(xml, tables, qpos, qvel).read('qfrc_fluid')['qfrc_fluid']
    for row in range(NENV):
        reference = _forward(_recompiled(base, tables, row), qpos[row], qvel[row])
        assert_allclose(actual[row], reference.qfrc_fluid, rtol=1e-9, atol=1e-12)
    plain = _forward(base, qpos[1], qvel[1]).qfrc_fluid
    assert np.abs(actual[1] - plain).max() > 1e-6


def test_subtree_momentum_uses_each_environment_records():
    """subtree_linvel and subtree_angmom equal MuJoCo on the model recompiled with each environment's records."""
    xml = _sensed_xml()
    base = mujoco.MjModel.from_xml_string(xml)
    tables = model_overrides(loader.put_model(base), NENV, np.float64)
    trunk, arm = _id(base, 'base'), _id(base, 'arm')
    tables['body_mass'][0, arm] *= 2
    tables['body_ipos'][0, arm] += (.03, -.02, .01)
    turn = np.empty(9)
    mujoco.mju_quat2Mat(turn, np.array([.8, -.3, .2, .4]) / np.linalg.norm([.8, -.3, .2, .4]))
    turn = turn.reshape(3, 3)
    tables['body_inertia'][1, trunk] = turn @ np.diag([.02, .05, .06]) @ turn.T
    tables['body_mass'][1, trunk] = 3.1
    qpos, qvel = _state(base, 911)
    sim = _sim(xml, tables, qpos, qvel)
    # The subtree momentum kernel reads the records on every device, so no host-only pass is listed.
    assert record_consumers(sim._model) == ()
    assert not needs_host_records(sim._model)
    state = sim.read('subtree_linvel', 'subtree_angmom')
    for row in range(NENV):
        model = _recompiled(base, tables, row)
        reference = _forward(model, qpos[row], qvel[row])
        mujoco.mj_subtreeVel(model, reference)
        assert_allclose(state['subtree_linvel'][row], reference.subtree_linvel, rtol=1e-9, atol=1e-12)
        assert_allclose(state['subtree_angmom'][row], reference.subtree_angmom, rtol=1e-9, atol=1e-12)
    # The records change the result: the model's own masses and inertia give other values.
    plain = _sim(xml, None, qpos, qvel).read('subtree_linvel', 'subtree_angmom')
    assert np.abs(plain['subtree_linvel'][0, trunk] - state['subtree_linvel'][0, trunk]).max() > 1e-4
    assert np.abs(plain['subtree_angmom'][1, trunk] - state['subtree_angmom'][1, trunk]).max() > 1e-4


def test_default_records_keep_the_subtree_momentum():
    xml = _sensed_xml()
    base = mujoco.MjModel.from_xml_string(xml)
    qpos, qvel = _state(base, 523)
    with_records = _sim(xml, True, qpos, qvel).read('subtree_linvel', 'subtree_angmom')
    without = _sim(xml, None, qpos, qvel).read('subtree_linvel', 'subtree_angmom')
    for name in ('subtree_linvel', 'subtree_angmom'):
        assert_allclose(with_records[name], without[name], rtol=1e-10, atol=1e-12)


def test_record_consumers_of_subtree_sensors():
    sensed = loader.put_model(mujoco.MjModel.from_xml_string(_sensed_xml()))
    assert record_consumers(sensed) == ()
    assert not needs_host_records(sensed)
    quiet = mujoco.MjModel.from_xml_string(_sensed_xml())
    quiet.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
    assert record_consumers(loader.put_model(quiet)) == ()


@pytest.mark.simulator
def test_simulator_attaches_records_with_subtree_sensors():
    # tests/rigid/core/test_subtree_vel_records.py compares the simulator values with the cpu values.
    sim = ns.Sim(_sensed_xml(), NENV, 'simulator', np.float32, options=[ns.rigid.Options(body_override=True)])
    assert not needs_host_records(sim._model)
