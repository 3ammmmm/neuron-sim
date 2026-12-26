"""Compare the public mixed height-field collision schedule with MuJoCo C."""

from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, SEPARATED, TETRA_XML

BOTH, BALL, SOLID, NONE = (True, True), (True, False), (False, True), (False, False)
PAIRS = ((0, 2), (0, 1))


def _scene(xml, dtype, radius):
    from tests.support.mujoco_reference import mjref

    root = ElementTree.fromstring(xml)
    root.find('asset/hfield').attrib.update(nrow='2', ncol='3', size='1 .5 1 .1', elevation='0 0 0 0 0 0')
    root.find('worldbody').append(ElementTree.fromstring(
        f'<body><freejoint/><geom name="ball" type="sphere" size="{radius}"/></body>'))
    root.append(ElementTree.fromstring('<default><geom contype="0" conaffinity="0"/></default>'))
    root.append(ElementTree.fromstring('''<contact>
      <pair geom1="ground" geom2="solid" friction=".8 .7 .01 .001 .001"/>
      <pair geom1="ground" geom2="ball"/></contact>'''))
    mjm = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding='unicode'))
    return mjref.round_model_f32(mjm) if dtype == np.float32 else mjm


def _frame(mjm, data, batch, side, dtype):
    from tests.support.mujoco_reference import mjref

    refs = []
    for env, (ball, solid) in enumerate(batch):
        state = mujoco.MjData(mjm)
        state.qpos[:7] = PENETRATING if solid else SEPARATED
        state.qpos[0] += side * .5
        if side == 0:
            state.qpos[1] = .06
        state.qpos[7:10] = (-side * .46, .02, .09 if ball else 2.)
        state.qpos[:] = state.qpos.astype(dtype)
        mujoco.mj_kinematics(mjm, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        mujoco.mj_collision(mjm, state)
        refs.append(mjref.contacts(mjm, state))
    return refs


def _check_slots(layout, data, refs, batch):
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert layout.ncand == layout.ncon_max == 8
    active = data.cand_dist < 0
    for pair, geom in enumerate(PAIRS):
        assert layout.candidates[(*geom, 3)] == ((pair, pair * 4, 4),)
        slots = slice(pair * 4, pair * 4 + 4)
        counts = [np.all(ref['geom'] == geom, axis=1).sum() for ref in refs]
        np.testing.assert_array_equal(np.asarray(counts) > 0, np.asarray(batch)[:, pair])
        np.testing.assert_array_equal(active[:, slots].sum(axis=1), counts)
        np.testing.assert_array_equal(data.contact_geom[:, slots], np.broadcast_to(geom, (len(batch), 4, 2)))
    np.testing.assert_array_equal(data.pair_hit, [(ball, True) for ball, _ in batch])
    np.testing.assert_array_equal(data.broadphase_geom, np.where(data.pair_hit[..., None], PAIRS, -1))
    np.testing.assert_array_equal(data.ncon, [len(ref['geom']) for ref in refs])
    np.testing.assert_array_equal(data.contact_dim, 3)
    np.testing.assert_array_equal(data.contact_cand, np.where(active, np.arange(layout.ncand), -1))
    np.testing.assert_array_equal(data.overflow_count, 0)
    for field in ('dist', 'pos', 'frame'):
        candidates = getattr(data, 'cand_' + field)
        np.testing.assert_array_equal(candidates[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
        np.testing.assert_array_equal(getattr(data, 'contact_' + field), candidates)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('xml', [BOX_XML, TETRA_XML], ids=['box', 'tetra'])
@pytest.mark.parametrize('frames', [((-1, [BOTH]),), ((-1, [BALL]),), ((-1, [SOLID]),), ((-1, [NONE]),),
                                    ((-1, [BOTH, BALL, SOLID, BOTH]), (1, [NONE, SOLID, BALL, BOTH])),
                                    ((0, [BOTH]),)],
                         ids=['both', 'ball', 'solid', 'none', 'cross-cell', 'center'])
def test_hfield_ball_convex_plan(monkeypatch, dtype, xml, frames):
    from tests.support.mujoco_reference import metrics

    centered = frames[0][0] == 0
    mjm = _scene(xml, dtype, .4 if centered else .125)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    data = loader.make_data(model, len(frames[0][1]), dtype)
    for side, batch in frames:
        refs = _frame(mjm, data, batch, side, dtype)
        replay = [metrics.replay32_source(mjm, data.geom_xpos[env], data.geom_xmat[env], ref)
                  for env, ref in enumerate(refs)] if dtype == np.float32 else None
        for step in plan.COLLISION_STEPS:
            data = run_segment(model, data, step.name, device='reference')
        assert data.contact_dist.dtype == data.cand_dist.dtype == dtype
        _check_slots(layout, data, refs, batch)
        if centered:
            assert data.ncon[0] == layout.ncand
        match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                       metrics.Tolerances.load(), np.dtype(dtype).name, dtype,
                                       params=True, pointwise=dtype == np.float64, replay=replay)
        errors = [check.line() for check in match.results if not check.ok]
        assert not errors, errors
