"""Compare fixed USD slots with independently inspected MuJoCo C rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_limit_provenance import usd_limit_provenance
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from tests.support.cases.usd_compare_frames import SCENES
from tests.io.usd.test_usd_step_extension_behaviour import BODY


def _check(model, data, sim, env, expected):
    mujoco.mj_forward(model, data)
    reference = {}
    for row in range(data.nefc):
        if data.efc_type[row] != mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
            continue
        owner = data.efc_id[row]
        distance = data.qpos[model.jnt_qposadr[owner]] - model.jnt_range[owner, 0]
        side = 'lower' if distance < model.jnt_margin[owner] else 'upper'
        reference[row] = (model.joint(owner).name, side)
    assert set(reference.values()) == expected
    compact = usd_limit_provenance(model, data)
    assert compact.by_row == reference
    fixed = usd_limit_provenance(sim._model, sim._data, env=env)
    assert fixed.by_name == compact.by_name
    assert set(fixed.row_for) == expected
    for snapshot in (compact, fixed):
        assert snapshot.row_for == {source: row for row, source in snapshot.by_row.items()}
        for owner in range(model.njnt):
            name = model.joint(owner).name
            joint = snapshot.by_name[name]
            assert joint == (name, owner, model.jnt_qposadr[owner], model.jnt_dofadr[owner],
                             bool(model.jnt_limited[owner]))
            assert snapshot.by_id[owner] == joint
            assert joint in snapshot.by_path[name.partition(':')[0]]
    for row, (name, side) in fixed.by_row.items():
        assert sim._data.efc_active[env, row]
        assert sim._data.efc_type[env, row] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
        assert sim._data.efc_id[env, row] == model.joint(name).id
        assert sim._data.efc_J[env, row, fixed.by_name[name].jnt_dofadr] == (1 if side == 'lower' else -1)
    return fixed


@pytest.mark.parametrize('scene', ['guide', 'slider'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sparse', [False, True])
def test_switch_and_release(scene, dtype, sparse):
    source = SCENES[scene][0]
    model = compile_usd(source)
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE if sparse else mujoco.mjtJacobian.mjJAC_DENSE
    data = mujoco.MjData(model)
    sim = load_usd(source, nenv=3, dtype=dtype)
    name = '/Guide:transZ' if scene == 'guide' else '/Slide:transZ'
    positions = np.array([[0, 0], [.5, -2], [.2, -.5]], dtype=dtype)[:, :model.nq]
    expected = [{(name, 'lower')}, {(name, 'upper')}, set()]
    if scene == 'guide':
        expected[0].add(('/Guide:rotY', 'upper'))
        expected[1].add(('/Guide:rotY', 'lower'))
    snapshots = []
    for frame in range(3):
        inputs = np.roll(positions, -frame, axis=0)
        sim.write(qpos=inputs)
        sim.step()
        for env, coords in enumerate(inputs):
            data.qpos[:] = coords
            view = _check(model, data, sim, env, expected[(env + frame) % 3])
            if env == 0:
                snapshots.append(view)
    assert [set(view.row_for) for view in snapshots] == expected
    if scene == 'guide':
        assert [joint.name for joint in view.by_path['/Guide']] == [name, '/Guide:rotY']


def _mixed(order):
    parts = ['#usda 1.0\n(metersPerUnit=1 upAxis="Z")']
    for label in order:
        parts.append(f'''def Scope "{label}" {{
            def Sphere "Body" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {{
                double radius = 0.1 float physics:mass = 1 }}''')
        if label != 'Free':
            limits = '' if label == 'Loose' else 'float physics:lowerLimit = -1 float physics:upperLimit = 1'
            parts.append(f'''def PhysicsPrismaticJoint "Rail" {{
                rel physics:body1 = </{label}/Body> token physics:axis = "X" {limits} }}''')
        parts.append('}')
    return '\n'.join(parts)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [('Free', 'Left', 'Loose', 'Right'), ('Right', 'Loose', 'Free', 'Left')])
def test_same_compact_row_changes_owner(order, dtype):
    source = _mixed(order)
    model = compile_usd(source)
    data = mujoco.MjData(model)
    sim = load_usd(source, dtype=dtype)
    for label in ('Left', 'Right', 'Left'):
        name = f'/{label}/Rail:transX'
        data.qpos[:] = model.qpos0
        data.joint(name).qpos[:] = -2
        data.joint('/Loose/Rail:transX').qpos[:] = 5
        sim.write(qpos=data.qpos[None].astype(dtype))
        sim.step()
        view = _check(model, data, sim, 0, {(name, 'lower')})
        assert data.nefc == 1 and data.efc_id[0] == order.index(label)
        assert not view.by_name['/Loose/Rail:transX'].limited
        assert not view.by_name['/Free/Body'].limited
        assert view.by_name['/Left/Rail:transX'].jnt_qposadr != view.by_name['/Left/Rail:transX'].jnt_dofadr


def test_contact_and_limit_share_numeric_id():
    other = BODY.replace('Ball', 'Other').replace('double radius', '''
        double3 xformOp:translate = (20,0,0)
        uniform token[] xformOpOrder = ["xformOp:translate"] double radius''')
    source = SCENES['slider'][0] + other
    model = compile_usd(source)
    data = mujoco.MjData(model)
    sim = load_usd(source)
    sim.step()
    _check(model, data, sim, 0, {('/Slide:transZ', 'lower')})
    assert data.ncon == 1 and data.nefc > 1
    assert np.all(data.efc_id == 0)
    assert sim._data.efc_active.sum() > 1


def test_no_limit_slots():
    source = _mixed(('Loose', 'Free'))
    model = compile_usd(source)
    sim = load_usd(source)
    sim.step()
    view = _check(model, mujoco.MjData(model), sim, 0, set())
    assert not view.by_row and len(view.by_name) == 2


def test_permuted_slots_ignore_inactive_and_other_families():
    sim = load_usd(SCENES['guide'][0])
    sim.step()
    data = sim._data
    for field in (data.efc_active, data.efc_type, data.efc_id, data.efc_J):
        field[:] = field[:, [3, 2, 0, 1]]
    data.efc_active[0, 1] = True
    data.efc_type[0, 1] = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    data.efc_id[0, 3] = -1
    view = usd_limit_provenance(sim._model, data)
    assert view.by_row == {0: ('/Guide:rotY', 'upper'), 2: ('/Guide:transZ', 'lower')}


@pytest.mark.parametrize('fault', ['negative', 'overflow', 'unlimited', 'direction', 'duplicate'])
def test_invalid_active_source(fault):
    sim = load_usd(_mixed(('Left', 'Loose')))
    sim.write(qpos=np.array([[-2, 0]], dtype=np.float32))
    sim.step()
    data = sim._data
    if fault == 'direction':
        data.efc_J[0, 0] = 0
    elif fault == 'duplicate':
        data.efc_active[0, 1] = True
        data.efc_J[0, 1] = data.efc_J[0, 0]
    else:
        data.efc_id[0, 0] = {'negative': -1, 'overflow': 2, 'unlimited': 1}[fault]
    with pytest.raises(ValueError, match='limit'):
        usd_limit_provenance(sim._model, data)
