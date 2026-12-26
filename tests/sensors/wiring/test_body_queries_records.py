"""Body queries on per-environment body records: ``body_group_momentum``, ``view_kinetic_partition`` and
``gravity_energy_view`` use each environment's record mass, centre of mass and inertia, as the step does.

A cpu Sim with ``ns.rigid.Options(body_override=...)`` is compared with MuJoCo on the model recompiled with each
environment's records: the subtree mass, centre of mass, velocity and angular momentum of the bodies, the kinetic
energy ``qvel' M qvel / 2`` and the potential energy of each body. A simulator Sim is compared with a cpu Sim.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.runtime import loader
from tests.rigid.test_body_records_reach import NENV, _forward, _id, _recompiled, _state, _xml

# bodies: world, base, arm. The first group is the whole tree below the world (the subtree of base), the
# second the arm alone (its own subtree).
MEMBERS = np.array([[0, 1, 1], [0, 0, 1]], bool)
SUBTREES = ('base', 'arm')


def _tables(base):
    """Records that differ from the model in every environment: moved centres, other masses, a turned inertia."""
    tables = model_overrides(loader.put_model(base), NENV, np.float64)
    trunk, arm = _id(base, 'base'), _id(base, 'arm')
    tables['body_mass'][0, arm] *= 2
    tables['body_ipos'][0, arm] += (.03, -.02, .01)
    tables['body_ipos'][0, trunk] += (-.04, .03, .05)
    turn = np.empty(9)
    mujoco.mju_quat2Mat(turn, np.array([.8, -.3, .2, .4]) / np.linalg.norm([.8, -.3, .2, .4]))
    turn = turn.reshape(3, 3)
    tables['body_inertia'][1, trunk] = turn @ np.diag([.02, .05, .06]) @ turn.T
    tables['body_mass'][1, trunk] = 3.1
    tables['body_ipos'][1, trunk] += (.02, .01, -.03)
    return tables


def _case(device='cpu', dtype=np.float64, records=True):
    xml = _xml()
    base = mujoco.MjModel.from_xml_string(xml)
    tables = _tables(base)
    options = [ns.rigid.Options(body_override={k: v.astype(dtype) for k, v in tables.items()})] if records else []
    sim = ns.Sim(xml, NENV, device, dtype, options=options)
    qpos, qvel = _state(base, 617)
    sim.write(qpos=qpos.astype(dtype), qvel=qvel.astype(dtype))
    sim.forward()
    return base, tables, qpos, qvel, sim


def _references(base, tables, qpos, qvel):
    """MuJoCo on each environment's recompiled model, with subtree momentum computed."""
    found = []
    for row in range(NENV):
        model = _recompiled(base, tables, row)
        data = _forward(model, qpos[row], qvel[row])
        mujoco.mj_subtreeVel(model, data)
        dense = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, dense, data.qM)
        found.append((model, data, dense))
    return found


def test_group_momentum_uses_each_environment_records():
    base, tables, qpos, qvel, sim = _case()
    result = sim.query('body_group_momentum', membership=MEMBERS)
    assert result['valid'].all()
    for row, (_model, data, _) in enumerate(_references(base, tables, qpos, qvel)):
        for group, name in enumerate(SUBTREES):
            body = _id(base, name)
            assert_allclose(result['mass'][row, group], tables['body_mass'][row][MEMBERS[group]].sum(), rtol=1e-12)
            assert_allclose(result['com'][row, group], data.subtree_com[body], rtol=1e-10, atol=1e-12)
            assert_allclose(result['linvel'][row, group], data.subtree_linvel[body], rtol=1e-9, atol=1e-12)
            assert_allclose(result['angmom'][row, group], data.subtree_angmom[body], rtol=1e-9, atol=1e-12)
    # The model's own masses and inertia give other values.
    plain = _case(records=False)[-1].query('body_group_momentum', membership=MEMBERS)
    assert np.abs(plain['angmom'] - result['angmom']).max() > 1e-4


def test_kinetic_partition_uses_each_environment_records():
    base, tables, qpos, qvel, sim = _case()
    result = sim.query('view_kinetic_partition', membership=MEMBERS[:1])
    for row, (_model, data, dense) in enumerate(_references(base, tables, qpos, qvel)):
        body = _id(base, 'base')
        assert_allclose(result.mass[row, 0], tables['body_mass'][row][1:].sum(), rtol=1e-12)
        assert_allclose(result.center[row, 0], data.subtree_com[body], rtol=1e-10, atol=1e-12)
        assert_allclose(result.center_velocity[row, 0], data.subtree_linvel[body], rtol=1e-9, atol=1e-12)
        assert_allclose(result.angular_momentum[row, 0], data.subtree_angmom[body], rtol=1e-9, atol=1e-12)
        assert_allclose(result.total[row, 0], .5 * qvel[row] @ dense @ qvel[row], rtol=1e-9, atol=1e-12)
    plain = _case(records=False)[-1].query('view_kinetic_partition', membership=MEMBERS[:1])
    assert np.abs(plain.total - result.total).max() > 1e-4


def test_gravity_energy_uses_each_environment_records():
    base, tables, qpos, qvel, sim = _case()
    gravity = np.asarray(base.opt.gravity)
    first = sim.query('gravity_energy_view', members=MEMBERS)
    for row, (_model, data, _) in enumerate(_references(base, tables, qpos, qvel)):
        energy = -tables['body_mass'][row] * (data.xipos @ gravity)
        assert_allclose(first.body_energy[row], energy, rtol=1e-10, atol=1e-12)
        assert_allclose(first.group_energy[row], [energy[group].sum() for group in MEMBERS], rtol=1e-10, atol=1e-12)
    # A record mass changed between two frames shows as the mass delta of the groups holding that body.
    arm = _id(base, 'arm')
    solver = sim.solver('rigid')
    mass = solver.read('body_mass')['body_mass']
    mass[:, arm] += .25
    solver.write(body_mass=mass)
    second = sim.query('gravity_energy_view', members=MEMBERS, previous=first.frame)
    specific = -(sim.read('xipos')['xipos'][:, arm] @ gravity)
    assert_allclose(second.mass_delta, .25 * specific[:, None] * MEMBERS[:, arm][None], rtol=1e-10, atol=1e-12)
    assert_allclose(second.position_delta, 0, atol=1e-12)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['body_group_momentum', 'view_kinetic_partition', 'gravity_energy_view'])
def test_simulator_queries_follow_the_records(name):
    """The same query on a simulator Sim gives the cpu Sim's values on the same records."""
    arguments = {'members': MEMBERS} if name == 'gravity_energy_view' else {'membership': MEMBERS}
    want = _case()[-1].query(name, **arguments)
    got = _case('simulator', np.float32)[-1].query(name, **arguments)
    if name == 'body_group_momentum':
        pairs = [(got[key], want[key]) for key in ('mass', 'com', 'linvel', 'angmom')]
    elif name == 'view_kinetic_partition':
        pairs = [(getattr(got, key), getattr(want, key)) for key in ('mass', 'center', 'center_velocity', 'total')]
    else:
        pairs = [(got.body_energy, want.body_energy), (got.group_energy, want.group_energy)]
    for actual, expected in pairs:
        assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
