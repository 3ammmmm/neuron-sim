"""Assembled fixed slots through the four velocity reference ports.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.iterative_step_state import BINDING, IterativeStepState, PGSHistory
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.solver.pgs.pgs_mixed_history.reference import pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step.reference import pgs_rigid_step
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step
from neuron_sim.types import ConstraintType

equal = np.testing.assert_array_equal


def scene(cone='elliptic', dim=3):
    bodies = []
    pairs = []
    for slot in range(3):
        limit = 'range=".234375 .75" frictionloss="2"' if not slot else ''
        bodies.append(f'<body pos="{slot} 0 0"><joint type="slide" axis="0 0 1" {limit}/>'
                      f'<geom name="ball{slot}" size=".25" mass="1"/></body>')
        pairs.append(f'<pair geom1="floor" geom2="ball{slot}" condim="{dim}" friction=".5 .5 .25 .125 .0625"/>')
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" timestep=".125"/>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom type="plane" name="floor" size="4 4 1"/>{''.join(bodies)}</worldbody>
      <contact>{''.join(pairs)}</contact></mujoco>''')
    return source, loader.put_model(source)


def assemble(models, heights, dtype=np.float32, speeds=None):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    source, model = models
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    snapshots = []
    for env, height in enumerate(np.atleast_2d(heights)):
        snapshot = mujoco.MjData(source)
        snapshot.qpos[:] = np.asarray(height, dtype)
        snapshot.qvel[:] = np.asarray([-1, -2, -3] if speeds is None else speeds[env], dtype)
        mujoco.mj_forward(source, snapshot)
        snapshots.append(snapshot)
    data = loader.put_data(source, snapshots, model, dtype)
    data = contact_assemble.run(model, data.replace(contact_cand=np.full_like(data.contact_cand, -1)))
    records = [mjref.contacts(source, snapshot) for snapshot in snapshots]
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(source, snapshot.geom_xpos, snapshot.geom_xmat, record)
                  for snapshot, record in zip(snapshots, records, strict=True)]
    match = metrics.match_contacts(source, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=dtype == np.float64, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    rows = constraint_assemble.run(model, data.replace(efc_active=np.zeros_like(data.efc_active),
                                                       efc_J=np.zeros_like(data.efc_J)))
    return IterativeStepState(model, rows)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('cone', 'width'), [('pyramidal', 4), ('elliptic', 3)])
def test_assembled_sources_and_ports(dtype, cone, width):
    state = assemble(scene(cone), [.21875, .5, .1875], dtype)
    data = state.data
    equal(data.efc_active[0], [True, True, False] + [True] * (2 * width))
    equal(state.direction, [0, 1, -1] + list(range(width)) * 2)
    equal(state.source[0], [0, 0, 0] + [2] * width + [0] * width)
    equal(data.efc_id[0, 3:], [0] * width + [1] * width)
    rigid = state.rigid(1)
    equal(rigid['body_id'][0], [[0, 3], [0, 1]])
    equal(rigid['arm'][0, :, 1, 2], [-.21875, -.234375])
    equal(rigid['inv_mass'][0], [0, 1, 1, 1])
    equal(rigid['inv_inertia'][0, 1], 40 * np.eye(3))
    equal(rigid['friction'][0], [[.5, 0, 0, 0]] * 2)
    equal(rigid['cvel'][0, :, 5], [0, -1, -2, -3])
    mixed = state.mixed(np.eye(3, dtype=dtype)[None], 1)
    equal(mixed['efc_type'][0], [ConstraintType.FRICTION_DOF, ConstraintType.LIMIT_JOINT,
                                 ConstraintType.LIMIT_JOINT])
    equal(mixed['efc_J'][0], [[1, 0, 0], [1, 0, 0], [0, 0, 0]])
    equal(mixed['target_vel'][0], [-1, -1, 0] + dtype(.125) * data.efc_aref[0, :3])
    assert not BINDING.writes and all(hasattr(data, name) for name in BINDING.reads)
    assert rigid['inv_inertia'].dtype == mixed['target_vel'].dtype == dtype


@pytest.mark.parametrize('dim', [1, 3, 4, 6])
def test_contact_components(dim):
    state = assemble(scene(dim=dim), [.5, .21875, .5])
    args = state.rigid(1)
    equal(args['friction'][0, 0], [.5 if dim >= 3 else 0, .25 if dim >= 4 else 0,
                                    .125 if dim == 6 else 0, .0625 if dim == 6 else 0])
    equal(args['friction'][0, 1], 0)
    result = pgs_rigid_step(**args)
    equal(result.impulse[0, :, 0], [2, 0])
    equal(result.cvel[0, :, 5], [0, -1, 0, -3])


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_reorder_replace_exit(cone):
    models = scene(cone)
    first = assemble(models, [.1875, .21875, .5])
    solved = pgs_rigid_step(**first.rigid(1))
    equal(solved.impulse[0, :, 0], [1, 2])
    history = PGSHistory(rigid=solved.history)
    for heights, expected, seed in [([.21875, .1875, .5], [1, 0], [2, 1]),
                                    ([.21875, .5, .1875], [-1, 1], [0, 1]),
                                    ([.5, .5, .5], [-1, -1], [0, 0]),
                                    ([.21875, .5, .1875], [-1, -1], [0, 0])]:
        state = assemble(models, heights)
        result = pgs_rigid_step(**state.rigid(0, history))
        equal(result.source[0], expected)
        equal(result.impulse[0, :, 0], seed)
        history = PGSHistory(rigid=result.history)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_tail_reset_and_velocity_ownership(nenv):
    speed = -np.arange(1, nenv + 1, dtype=np.float32)
    speeds = np.column_stack((speed, speed * 2, speed * 3))
    state = assemble(scene(), np.tile([.21875, .5, .5], (nenv, 1)), speeds=speeds)
    free = state.data.cvel.copy()
    result = pgs_rigid_step(**state.rigid(1))
    reset = np.arange(nenv) % 3 == 1
    history = PGSHistory(rigid=result.history).reset(reset)
    warm = pgs_rigid_step(**state.rigid(0, history))
    equal(warm.source[:, 0], np.where(reset, -1, 0))
    equal(warm.impulse[:, 0, 0], np.where(reset, 0, -speed))
    equal(warm.cvel[:, 1, 5], np.where(reset, speed, 0))
    equal(warm.cvel[:, 2:, 5], speeds[:, 1:])
    equal(state.data.cvel, free)
    equal(result.history.valid[:, 0], True)
    trace = tgs_contact_step(**state.temporal(2, 1))
    final = state.temporal_exit(trace)
    equal(final.cvel[:, 1, 5], .5)
    equal(final.cvel[:, 2:, 5], speeds[:, 1:])
    equal(final.xpos[:, 2:, 2], .5 + .125 * speeds[:, 1:])
    equal(state.data.cvel, free)


def test_mixed_permutation_and_limit_side():
    models = scene()
    first = assemble(models, [[.21875, .5, .5]] * 2)
    mass = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1))
    result = pgs_mixed_history(**first.mixed(mass, 1))
    equal(result.impulse[:, 0], .25)
    assert np.all(result.impulse[:, 1] > 0)
    next_frame = assemble(models, [[.21875, .5, .5], [.8125, .5, .5]])
    history = PGSHistory(mixed=result.history)
    order = np.array([[1, 2, 0], [2, 0, 1]])
    warm = pgs_mixed_history(**next_frame.mixed(mass, 0, history, order))
    equal(warm.source, [[1, -1, 0], [-1, 0, -1]])
    equal(warm.seed_impulse[:, 0], [result.impulse[0, 1], 0])
    equal(warm.qvel[1], [-.75, -2, -3])
    cold = pgs_mixed_history(**next_frame.mixed(mass, 0, history.reset(np.array([True, False])), order))
    equal(cold.source, [[-1, -1, -1], [-1, 0, -1]])
    equal(cold.qvel[0], [-1, -2, -3])


@pytest.mark.parametrize('joints', [False, True])
@pytest.mark.parametrize('substeps', [2, 4])
def test_temporal_clock_and_no_seed(joints, substeps):
    state = assemble(scene(), [.21875, .5, .5])
    args = state.temporal(substeps, 2, joints=joints)
    equal(args['anchor'][0, 0, :, 2], [-.015625, -.234375])
    equal(args['gap0'][0], [-.03125, 0])
    if joints:
        equal(args['side'][0], [1, -1])
        equal(args['joint_body'][0], [[0, 1], [0, 1]])
        equal(args['joint_valid'][0], [True, False])
        equal(args['target'][0], [.015625, 0])
    solve = tgs_contact_joint if joints else tgs_contact_step
    trace = solve(**args)
    exit_state = state.temporal_exit(trace)
    duration = .125 / substeps
    equal(exit_state.entry[0], np.arange(substeps) * duration)
    equal(exit_state.end[0], np.arange(1, substeps + 1) * duration)
    equal(trace.gap[0, 0], np.arange(-1, substeps - 1) * .03125)
    equal(exit_state.cvel[0, :, 5], [0, .03125 / duration, -2, -3])
    equal(exit_state.xpos[0, 1, 2], .21875 + substeps * .03125)
    if joints:
        equal(trace.joint_impulse[0, 0], [1] + [0] * (substeps - 1))
        equal(trace.contact_impulse[0, 0, :, 0], [.03125 / duration] + [0] * (substeps - 1))
    else:
        equal(trace.impulse[0, 0, :, 0], [1 + .03125 / duration] + [0] * (substeps - 1))
    trace.linear.fill(99)
    equal(exit_state.cvel[0, 1, 5], .03125 / duration)
    fresh = state.temporal(substeps, 2, joints=joints)
    equal(fresh['linear'][0, :, 2], [0, -1, -2, -3])
    restart = solve(**fresh)
    if joints:
        equal(restart.joint_impulse[0, 0, 0], 1)
    else:
        equal(restart.impulse[0, 0, 0, 0], 1 + .03125 / duration)
    equal(restart.gap[0, 0, 0], -.03125)
    equal(restart.linear[0, 1, 0, 2], .03125 / duration)


@pytest.mark.parametrize('error', ['object', 'candidate', 'partial'])
def test_reject_bad_source(error):
    state = assemble(scene(), [.21875, .5, .5])
    data = state.data
    if error == 'object':
        data.efc_id[0, 0] = 1
    elif error == 'candidate':
        data.contact_cand[0, 0] = 2
    else:
        data.efc_active[0, 4] = False
    with pytest.raises(ValueError, match='source|partial'):
        IterativeStepState(state.model, data)


def test_empty_tables():
    source = mujoco.MjModel.from_xml_string('<mujoco/>')
    model = loader.put_model(source)
    data = loader.put_data(source, [mujoco.MjData(source)], model, np.float32)
    state = IterativeStepState(model, constraint_assemble.run(model, data))
    mixed = pgs_mixed_history(**state.mixed(np.empty((1, 0, 0), np.float32), 1))
    rigid = pgs_rigid_step(**state.rigid(1))
    assert mixed.history.valid.shape == rigid.history.valid.shape == (1, 0)
    trace = tgs_contact_joint(**state.temporal(2, 1, joints=True))
    equal(state.temporal_exit(trace).cvel, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capacity_tie(dtype):
    state = assemble(scene(), [.1875, .21875, .21875], dtype)
    ids = state.rigid(1)['contact_id'][0]
    assert ids[0] == 0
    assert ids[1] in ((1, 2) if dtype == np.float32 else (1,))
    equal(state.source[0, 3:], np.repeat(ids, 3))
    equal(pgs_rigid_step(**state.rigid(1)).impulse[0, :, 0], ids + 1)


def test_no_response_replaces_mixed_cache():
    state = assemble(scene(), [.21875, .5, .5])
    mass = np.eye(3, dtype=np.float32)[None]
    first = pgs_mixed_history(**state.mixed(mass, 1))
    frozen = pgs_mixed_history(**state.mixed(np.zeros_like(mass), 1, PGSHistory(mixed=first.history)))
    equal(frozen.source, -1)
    equal(frozen.history.valid, False)
    equal(frozen.qvel, [[-1, -2, -3]])
    again = pgs_mixed_history(**state.mixed(mass, 0, PGSHistory(mixed=frozen.history)))
    equal(again.seed_impulse, 0)


def test_history_ports_do_not_alias():
    models = scene()
    state = assemble(models, [.21875, .5, .5])
    rigid = pgs_rigid_step(**state.rigid(1))
    mixed = pgs_mixed_history(**state.mixed(np.eye(3, dtype=np.float32)[None], 1))
    trace = tgs_contact_step(**state.temporal(2, 1))
    with pytest.raises(TypeError, match='PGS history'):
        PGSHistory(mixed=rigid.history)
    with pytest.raises(TypeError, match='PGS history'):
        PGSHistory(rigid=mixed.history)
    with pytest.raises(TypeError, match='PGS history'):
        PGSHistory(rigid=trace)
    batch = assemble(models, [[.21875, .5, .5]] * 2)
    with pytest.raises(ValueError, match='batch'):
        batch.rigid(0, PGSHistory(rigid=rigid.history))


def test_rotated_com_and_equality_components():
    source = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".125"/>
        <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="2 2 1"/>
        <body name="root"><freejoint/><geom name="ball" size=".25" mass="1"/>
        <body pos="1 0 0"><geom size=".125" mass="1"/></body></body></worldbody>
        <contact><pair geom1="floor" geom2="ball"/></contact>
        <equality><connect body1="root" anchor="0 0 0"/></equality></mujoco>''')
    state = assemble((source, loader.put_model(source)), [0, 0, .21875, 0, 1, 0, 0],
                     speeds=[[1, 2, -1, 0, 1, 0]])
    rigid = state.rigid(1)
    equal(rigid['cvel'][0, 1:], [[0, -1, 0, 1, 2, -1], [0, -1, 0, 1, 2, 0]])
    equal(rigid['arm'][0, 0, 1], [0, 0, -.234375])
    temporal = state.temporal(2, 1)
    equal(temporal['anchor'][0, 0, 1], [0, 0, .234375])
    equal(temporal['angular'][0, 1], [0, -1, 0])
    equal(temporal['linear'][0, 1], [1, 2, -1])
    mass = np.eye(6, dtype=np.float32)[None]
    mixed = pgs_mixed_history(**state.mixed(mass, 1))
    equal(mixed.history.direction, [[0, 1, 2]])
    order = np.array([[2, 0, 1]])
    warm = pgs_mixed_history(**state.mixed(mass, 0, PGSHistory(mixed=mixed.history), order))
    equal(warm.source, order)


def test_inverse_tensor_keeps_a_diverged_body_in_its_row():
    """A body whose record inertia is not finite gets a NaN inverse, as the device adjugate gives; the eigen
    solver never converges on NaN and once stopped the whole batch. Finite tensors are unchanged."""
    from neuron_sim.solver.core import iterative_step_state as iss

    root = np.random.default_rng(0).normal(size=(2, 3, 3, 3))
    tensor = root @ root.swapaxes(-1, -2) + np.eye(3)
    moving = np.array([False, True, True])
    clean = iss._inverse_tensor(tensor, moving)
    moments, axes = np.linalg.eigh(tensor)
    scale = np.divide(1, moments, out=np.zeros_like(moments), where=moving[:, None] & (moments > 0))
    equal(clean, (axes * scale[..., None, :]) @ axes.swapaxes(-1, -2))
    np.testing.assert_allclose(clean[:, 1:], np.linalg.inv(tensor[:, 1:]), rtol=1e-9, atol=1e-12)
    equal(clean[:, 0], 0)
    poisoned = tensor.copy()
    poisoned[0, 1, 2, 2] = np.nan
    result = iss._inverse_tensor(poisoned, moving)
    assert np.isnan(result[0, 1]).all()
    equal(result[0, [0, 2]], clean[0, [0, 2]])
    equal(result[1], clean[1])
