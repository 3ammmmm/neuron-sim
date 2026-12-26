"""Four successive plane/box assemblies with resident candidate and contact slots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


@pytest.fixture(params=[np.float64, np.float32])
def scene(request, monkeypatch, boxes):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    body = '<body><freejoint/><geom type="box" size=".25 .1875 .125" contype="2" conaffinity="1"/></body>'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option integrator="RK4"/>
      <worldbody><geom type="plane" size="8 8 .1"/>{body * boxes}</worldbody></mujoco>''')
    if request.param == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(request.param)
    return mjm, model, metrics.Tolerances.load()


def _source(mjm, dtype, stage, env):
    source = mujoco.MjData(mjm)
    poses = source.qpos.reshape(-1, 7)
    phase = (stage + env) % 4
    owner = (env + (phase == 3)) % len(poses)
    counts = [0] * len(poses)
    if env % 5 != 4:
        counts[owner] = (4, 1, 0, 4)[phase]
        if len(poses) > 1 and env % 5 == 3 and env % 4 and phase == 0:
            counts[:] = [4] * len(poses)
    for index, count in enumerate(counts):
        pose = poses[index]
        pose[:3] = [stage + env / 256, 2 * index, .25 if env % 2 else .75]
        if count == 4:
            pose[2] = .117 - stage / 1024
        elif count == 1:
            pose[3:] = np.array([9., 2., 3., 1.]) / np.sqrt(95.)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, pose[3:])
            pose[2] = np.abs(rotation[6:]) @ mjm.geom_size[index + 1] - .009
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_kinematics(mjm, source)
    source.geom_xpos[:] = source.geom_xpos.astype(dtype)
    source.geom_xmat[:] = source.geom_xmat.astype(dtype)
    mujoco.mj_collision(mjm, source)
    np.testing.assert_array_equal(np.bincount(source.contact.geom[:, 1], minlength=mjm.ngeom)[1:], counts)
    return source


def _check(scene, data, expected, replay):
    from tests.support.mujoco_reference import metrics

    mjm, model, table = scene
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    assert data.cand_dist.shape == (data.nenv, layout.ncand)
    assert data.contact_cand.shape == (data.nenv, layout.ncon_max)
    assert layout.ncand == layout.ncon_max and not data.flags.any() and not data.overflow_count.any()
    assert data.cand_dist.dtype == data.contact_dist.dtype == model.dtype
    solid = layout.pair_geom[:, 1]
    hit = data.geom_xpos[:, solid, 2] <= mjm.geom_rbound[solid]
    np.testing.assert_array_equal(data.pair_hit, hit)
    np.testing.assert_array_equal(data.broadphase_geom, np.where(hit[..., None], layout.pair_geom, -1))
    valid = data.cand_dist < params.includemargin
    for index, pair in enumerate(layout.pair_geom):
        owned = np.all(params.geom == pair, axis=1)
        counts = [np.all(record['geom'][record['active']] == pair, axis=1).sum() for record in expected]
        np.testing.assert_array_equal(valid[:, owned].sum(axis=1), counts, err_msg='candidate count by pair')
        assert not valid[~hit[:, index]][:, owned].any()
        offset = data.cand_pos[:, owned, 0] - data.geom_xpos[:, pair[1], None, 0]
        assert np.all(np.abs(offset) <= mjm.geom_rbound[pair[1]]), 'stale candidate position'
    np.testing.assert_array_equal(data.ncon, valid.sum(axis=1), err_msg='compact count')
    np.testing.assert_array_equal(data.contact_cand, np.where(valid, np.arange(layout.ncand), -1),
                                  err_msg='valid slots')
    np.testing.assert_array_equal(data.contact_dist < data.contact_includemargin, valid)
    np.testing.assert_array_equal(data.contact_geom, np.broadcast_to(params.geom, data.contact_geom.shape),
                                  err_msg='pair owner')
    for field in ('dist', 'pos', 'frame'):
        contact = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(contact[valid], getattr(data, 'cand_' + field)[valid])
        np.testing.assert_array_equal(contact[~valid], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    match = metrics.match_contacts(mjm, expected, loader.get_data(model, data), 'contact_assemble', table,
                                   model.dtype.name, model.dtype.type, params=True, pointwise=model.dtype == np.float64,
                                   replay=replay)
    for report in match.results:
        assert report.ok, report.line()


def _trace(scene, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, model, _ = scene
    workspace = loader.make_data(model, nenv, model.dtype)
    for stage in range(4):
        sources = [_source(mjm, model.dtype, stage, env) for env in range(nenv)]
        expected = [mjref.contacts(mjm, source) for source in sources]
        replay = None
        if model.dtype == np.float32:
            replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                      for source, record in zip(sources, expected, strict=True)]
        clean = loader.make_data(model, nenv, model.dtype)
        for name in ('geom_xpos', 'geom_xmat'):
            poses = np.array([getattr(source, name) for source in sources], dtype=model.dtype)
            for data in (clean, workspace):
                target = getattr(data, name)
                np.copyto(target, poses.reshape(target.shape))
        fresh = contact_assemble.run(model, clean)
        _check(scene, fresh, expected, replay)
        updated = contact_assemble.run(model, workspace)
        for name in contact_assemble.BINDING.writes:
            np.copyto(getattr(workspace, name), getattr(updated, name))
        _check(scene, workspace, expected, replay)
        for name in ('pair_hit', 'contact_cand', 'ncon'):
            np.testing.assert_array_equal(getattr(workspace, name), getattr(fresh, name))
        inactive = fresh.contact_cand < 0
        np.testing.assert_array_equal(workspace.cand_dist[inactive], fresh.cand_dist[inactive])
        yield workspace, expected, replay


@pytest.mark.parametrize('boxes', [1, 2])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_workspace_reuse(scene, nenv):
    counts = np.stack([data.ncon.copy() for data, _, _ in _trace(scene, nenv)])
    np.testing.assert_array_equal(counts[:, 0], [4, 1, 0, 4])
    if nenv > 1:
        np.testing.assert_array_equal(counts[:, 4], 0)
        assert counts.max() == make_contact_layout(scene[1]).ncand
    if nenv == 129:
        np.testing.assert_array_equal(counts[:, -1], [4, 1, 0, 4])


@pytest.mark.parametrize('boxes', [2])
@pytest.mark.parametrize(('fault', 'message'), [('old_candidate', 'candidate count by pair'),
                                               ('old_position', 'stale candidate position'),
                                               ('old_bit', 'valid slots'), ('clear_new', 'candidate count by pair'),
                                               ('old_owner', 'pair owner')])
def test_reject_stale_workspace(scene, fault, message):
    trace = _trace(scene, 1)
    initial, _, _ = next(trace)
    previous = initial.replace(**{name: getattr(initial, name).copy() for name in contact_assemble.BINDING.writes})
    current, expected, replay = next(trace)
    revoked = (previous.contact_cand >= 0) & (current.contact_cand < 0)
    assert revoked.sum() == 3
    if fault == 'old_candidate':
        for name in ('cand_dist', 'cand_pos', 'cand_frame'):
            getattr(current, name)[revoked] = getattr(previous, name)[revoked]
    elif fault == 'old_position':
        current.cand_pos[revoked] = previous.cand_pos[revoked]
    elif fault == 'old_bit':
        current.contact_cand[revoked] = previous.contact_cand[revoked]
    else:
        next(trace)
        current, expected, replay = next(trace)
        active = current.contact_cand >= 0
        if fault == 'clear_new':
            current.cand_dist[active] = CONTACT_INACTIVE_DIST
        else:
            current.contact_geom[active] = previous.contact_geom[previous.contact_cand >= 0]
    with pytest.raises(AssertionError, match=message):
        _check(scene, current, expected, replay)
