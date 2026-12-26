"""Solved contacts on an off-centre pad against three perpendicular planes."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench

POSES = {
    'single': ((1, 1, .23), 1, 1),
    'full': ((.21, .22, .24), 3, 3),
    'gap': ((.21, .32, .24), 3, 2),
    'pair': ((.24, 1, .20), 2, 2),
    'empty': ((1, 1, 1), 0, 0),
}


def _scene(cone):
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="{cone}"/><default><geom contype="0" conaffinity="0"/></default>
        <worldbody>
          <geom name="wall_x" type="plane" size="2 2 .1" quat="1 0 1 0"/>
          <geom name="wall_y" type="plane" size="2 2 .1" quat="1 -1 0 0"/>
          <geom name="floor" type="plane" size="2 2 .1"/>
          <body name="pad"><freejoint/>
            <inertial mass="2" diaginertia="1 1 1" pos=".5 -.25 .125"/>
            <geom name="tip" size=".25"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="wall_x" geom2="tip" condim="6" adhesion="128"/>
          <pair geom1="wall_y" geom2="tip" condim="3" gap=".125"/>
          <pair geom1="floor" geom2="tip" condim="4" adhesion="256"/>
        </contact>
        <actuator><adhesion body="pad" gain="8" ctrlrange="0 1"/></actuator>
      </mujoco>''')


def _solve(scene, source, case, dtype):
    pose, count, active = POSES[case]
    source.qpos[:3] = np.asarray(pose, dtype=dtype)
    source.ctrl[:] = .5
    mujoco.mj_forward(scene, source)
    assert source.ncon == count and np.count_nonzero(source.contact.efc_address >= 0) == active
    assert source.actuator_force[0] == 4
    if active > 1:
        np.testing.assert_array_equal(np.sort(source.contact.adhesion[source.contact.adhesion > 0]), [128, 256])
        assert len(np.unique(source.contact.pos, axis=0)) == count
    for field in (source.efc_force, source.subtree_com, source.contact.adhesion, source.contact.pos,
                  source.contact.frame, source.contact.friction, source.contact.dist):
        field[:] = field.astype(dtype)


def _reference(scene, source, only=None, omit_pull=False):
    snapshot = copy.copy(source)
    if only is not None:
        snapshot.contact.efc_address[np.arange(snapshot.ncon) != only] = -1
        if omit_pull:
            snapshot.contact[only].adhesion = 0
    snapshot.cfrc_ext.fill(np.nan)
    mujoco.mj_rnePostConstraint(scene, snapshot)
    return snapshot.cfrc_ext.copy()


def _compare(actual, expected, dtype):
    assert actual.dtype == dtype
    testing.assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)


def _check_frame(scene, model, sources, dtype, table):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    data = loader.put_data(scene, sources, model, dtype)
    records = [mjref.contacts(scene, source) for source in sources]
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(scene, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)]
    match = metrics.match_contacts(scene, records, loader.get_data(model, data), 'contact_assemble',
                                   table, data.dtype.name, dtype, params=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()

    starts = make_constraint_layout(model).contact_efc_address
    adhesion = np.zeros_like(data.contact_dist)
    local = contact_force(model, data)
    assert local.dtype == dtype
    for env, source in enumerate(sources):
        slots = slot_of_contact(scene, source, model)
        assert np.all(slots >= 0) and len(np.unique(slots)) == source.ncon
        np.testing.assert_array_equal(data.contact_geom[env, slots], source.contact.geom)
        adhesion[env, slots] = source.contact.adhesion
        for index, slot in enumerate(slots):
            contact = source.contact[index]
            start = starts[slot]
            if contact.efc_address < 0:
                assert contact.exclude and not data.efc_active[env, start]
                np.testing.assert_array_equal(local[env, slot], 0)
                continue
            rows = np.flatnonzero(source.efc_id == index)
            assert rows[0] == contact.efc_address and local[env, slot, 0] > 0
            np.testing.assert_array_equal(data.efc_force[env, start + np.arange(rows.size)], source.efc_force[rows])
            local[env, slot, 0] -= adhesion[env, slot]
            isolated = np.zeros_like(local)
            isolated[env, slot] = local[env, slot]
            contribution = postconstraint_contact_wrench(model, data, isolated)
            expected = np.zeros(contribution.shape)
            expected[env] = _reference(scene, source, index)
            _compare(contribution, expected, dtype)
            if contact.adhesion:
                body = scene.body('pad').id
                delta = expected[env, body] - _reference(scene, source, index, omit_pull=True)[body]
                assert np.any(delta[:3]) and np.any(delta[3:])
        result = metrics.check_contact_force(scene, source, local[env, slots], data.dtype.name,
                                             ids=np.arange(source.ncon))
        assert result.ok, result.line()

    actual = postconstraint_adhesion(model, data, adhesion)
    _compare(actual, np.stack([_reference(scene, source) for source in sources]), dtype)
    np.testing.assert_array_equal(actual, postconstraint_contact_wrench(model, data, local))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('cases', [('single',), ('full',), ('gap',), ('full', 'pair', 'single')],
                         ids=['single', 'full', 'gap', 'changing'])
def test_multi_adhesion(monkeypatch, dtype, cone, cases):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    scene = _scene(cone)
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    sources = [mujoco.MjData(scene) for _ in cases]
    table = metrics.Tolerances.load()
    frames = [cases]
    if len(cases) > 1:
        frames.extend([('gap', 'single', 'empty'), ('single', 'empty', 'pair'), ('pair', 'full', 'gap')])
    for frame in frames:
        for source, case in zip(sources, frame, strict=True):
            _solve(scene, source, case, dtype)
        _check_frame(scene, model, sources, dtype, table)
