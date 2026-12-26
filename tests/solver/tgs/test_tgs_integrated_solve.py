"""Check the physical outputs at the assembled Data boundary.

The reference cases cover independent rigid transforms and fixed-sweep replay at the Data boundary.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.runtime import launcher
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as integrated
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as numpy_ref
from neuron_sim.types import ConstraintType
from tests.support.cases.tgs_substep_reference import tgs_substep_reference

equal = np.testing.assert_array_equal
BOUND = 16 * np.finfo(np.float32).eps


def check(actual, expected, name, scale=None):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape and np.isfinite(actual).all(), name
    error = np.abs(actual.astype(np.float64) - reference)
    ratio = error / (BOUND * (1 + (np.abs(reference) if scale is None else scale)))
    peak = ratio.max(initial=0.)
    assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))


def compare(actual, expected, entry, dt):
    assert type(actual) is type(entry) and actual is not entry
    for name in numpy_ref.BINDING.writes:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.dtype == reference.dtype and value.shape == reference.shape, name
        if name in ('solver_niter', 'time'):
            equal(value, reference, err_msg=name)
        elif name in ('qacc', 'qacc_warmstart'):
            scale = abs(expected.qvel.astype(float)) + abs(entry.qvel.astype(float))
            check(value.astype(float) * dt, reference.astype(float) * dt, name + ' delta', scale)
            check(value, (actual.qvel - entry.qvel) / dt, name + ' quotient')
        else:
            check(value, reference, name)
    assert not np.shares_memory(actual.qacc, actual.qacc_warmstart)
    equal(actual.qacc, actual.qacc_warmstart)
    for name in set(numpy_ref.BINDING.reads) - set(numpy_ref.BINDING.writes):
        equal(getattr(actual, name), getattr(entry, name), err_msg=name)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_integrated_solve import kernel as integrated
    from tests.support import kernel_contract_checks as _testing

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            from tests.support import compiled

            from tests.support.chip_probe import resources

            compile_neff = compiled._compile_bir_to_neff

            def observe(graph, options, inputs):
                args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
                return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

            patch.setattr(compiled, '_compile_bir_to_neff', observe)

        def launch(kernel, *args):
            folder = tmp_path_factory.mktemp('integrated')
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            return outputs

        def run(model, data, substeps=1, iterations=1, G=1, free=False, **options):
            """free=True: the kernel built with free=True against the reference solve with
            free = timestep * qacc_smooth (the step's form)."""
            assert integrated.BINDING == numpy_ref.BINDING
            initial = {name: getattr(data, name).copy() for name in numpy_ref.BINDING.writes}
            kick = data.dtype.type(model.opt.timestep) * data.qacc_smooth if free else None
            expected = numpy_ref.run(model, data, substeps, iterations, free=kick, **options)
            kernel = integrated.build(model, G=G, substeps=substeps, iterations=iterations, free=free)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if request.param == 'trn2':
                actual = kernel.run(data, launch, **options)
            else:
                with _testing.simulator_only():
                    if substeps == iterations == G == 1 and not options and not free:
                        actual = launcher.run_segment(model, data, integrated.BINDING.segment, device='sim')
                        info = launcher.last_run()
                        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
                            'tgs_integrated_solve', 'kernel')
                    else:
                        actual = kernel.simulate(data, **options)
            compare(actual, expected, data, model.opt.timestep)
            for name, value in initial.items():
                equal(getattr(data, name), value)
            return actual

        yield run


@pytest.fixture(scope='module', params=[1, 7, 129])
def free(runner, request):
    count = request.param
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body><freejoint/><inertial pos=".25 -.125 .375" mass="2" diaginertia=".5 .625 .75"/></body>
      </worldbody></mujoco>''', np.float32, count)
    data.qpos[:] = [.125, .25, -.5, .5, .5, .5, .5]
    data.qvel[:] = [.25, -.5, .375, 1, 0, 0]
    data.qvel[:, 3] += np.arange(count) / 256
    data.qacc_smooth[:] = 100
    entry = assemble(model, data)
    result = runner(model, entry)
    return entry, result


def test_eccentric_pose(free):
    entry, result = free
    angle = entry.qvel[:, 3].astype(float) / 8
    cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
    check(result.qpos[:, 3:], .5 * np.stack([cosine - sine, cosine + sine, cosine + sine, cosine - sine], 1),
          'quaternion')
    arm = np.stack([.375 * np.cos(angle) - .125 * np.sin(angle), np.full_like(angle, .25),
                    -.375 * np.sin(angle) - .125 * np.cos(angle)], 1)
    spin = np.zeros_like(arm)
    spin[:, 1] = angle * 8
    speed = entry.qvel[:, :3] + np.cross(spin, [.375, .25, -.125])
    check(result.qpos[:, :3], entry.xipos[:, 1] + speed / 8 - arm, 'origin')
    check(result.qvel[:, :3], speed - np.cross(spin, arm), 'linear')


def test_spin_and_clock(free):
    entry, result = free
    check(result.qvel[:, 3:], entry.qvel[:, 3:], 'spin')
    equal(result.time, entry.time + .125)
    equal(result.qfrc_constraint, 0)
    equal(result.solver_niter, 1)
    equal(result.qacc, (result.qvel - entry.qvel) * 8)


@pytest.mark.parametrize('fault', ['advance', 'spin', 'anchor'])
def test_reject_bad_commit(free, fault):
    entry, result = free
    position, velocity = result.qpos.copy(), result.qvel.copy()
    if fault == 'advance':
        position[:, :3] += velocity[:, :3] / 8
    elif fault == 'spin':
        velocity[:, 3:] = 0
    else:
        position[:, :3] = entry.xipos[:, 1] + entry.cvel[:, 1, 3:] / 8 - (entry.xipos[:, 1] - entry.qpos[:, :3])
    with pytest.raises(AssertionError, match='qvel' if fault == 'spin' else 'qpos'):
        compare(result.replace(qpos=position, qvel=velocity), result, entry, .125)


def test_kernel_moving_parent(runner):
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body><freejoint/><geom size=".125" pos=".125 0 0" mass="1"/>
        <body pos=".5 -.125 .125" quat=".5 .5 .5 .5">
          <joint type="slide" axis="1 0 0" ref=".375" range="-1 1"/>
          <geom size=".125" pos=".25 0 0" mass="2"/>
        </body></body></worldbody></mujoco>''', np.float32, 2)
    data.qpos[:, 7] = .5
    data.qvel[:, :6] = [.375, -.75, .25, 0, 0, .75]
    data.qvel[:, 6] = [0, .5]
    result = runner(model, assemble(model, data), 2)
    axis = [-np.sin(.75 / 8), np.cos(.75 / 8), 0]
    rate = np.array([[-.1875, .28125, 0], [-.1875, .78125, 0]])
    final = [.375, .25, .125] + rate / 8
    check(result.qpos[:, 7], .25 + final @ axis, 'slide')
    check(result.qvel[:, 6], (rate - np.cross([0, 0, .75], final)) @ axis, 'relative')


def test_kernel_rotated_limits(runner):
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body pos=".25 -.5 .75" quat=".5 .5 .5 .5">
        <joint type="slide" axis=".6 0 .8" ref=".125" range="-.25 .75"/>
        <geom size=".125" pos=".25 0 .125" mass="2"/>
      </body></worldbody></mujoco>''', np.float32, 3)
    data.qpos[:, 0] = [-.28125, .78125, .25]
    data.qvel[:, 0] = [-.125, .125, -.25]
    result = runner(model, assemble(model, data))
    speed = np.array([.25, -.25, -.25])
    check(result.qvel[:, 0], speed, 'speed')
    check(result.qpos[:, 0], data.qpos[:, 0] + speed / 8, 'limit')
    check(result.qfrc_constraint[:, 0], 16 * (speed - data.qvel[:, 0]), 'force')


def test_full_step_rates(runner):
    model, data = scene('''<mujoco><option timestep=".06"/><worldbody>
      <body><joint type="slide" axis="1 0 0" range="0 1"/>
        <geom size=".125" mass="2"/></body></worldbody></mujoco>''', np.float32)
    data.qpos[:] = -.015
    data.qvel[:] = -.25
    result = runner(model, assemble(model, data), substeps=2)
    check(result.qvel, [[.5]], 'limit release velocity')
    check(result.qpos, [[.015]], 'after release')
    check(result.qacc, [[12.5]], 'full-step acceleration')
    check(result.qfrc_constraint, [[25.]], 'frame-average force')


def test_impact_then_release(runner):
    model, data = scene('''<mujoco><option timestep=".125" cone="elliptic"/>
      <default><geom condim="1"/></default><worldbody><geom type="plane" size="2 2 .1"/>
      <body pos="0 0 .234375" quat=".5 .5 .5 .5"><freejoint/><geom size=".25"/>
        <inertial pos="0 0 .125" mass="1" diaginertia=".125 .125 .125"/>
      </body></worldbody></mujoco>''', np.float32)
    data.qvel[:, 2] = -1
    first = runner(model, assemble(model, data), restitution=.6875)
    check(first.qfrc_constraint, [[0, 0, 12, 0, 0, 0]], 'impact')
    second = assemble(model, first)
    equal(second.efc_active, False)
    result = runner(model, second, restitution=.6875)
    equal(result.qfrc_constraint, 0)
    check(result.qvel[:, 3:], [[1.5, 0, 0]], 'released spin')
    equal(result.time, data.time + .25)


def test_rebuild_rotating_contact(runner):
    model, data = scene('''<mujoco><option timestep=".125" cone="elliptic"/><default><geom condim="1"/></default>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom type="plane" size="2 2 .1"/>
        <geom pos="0 0 .609375" quat="0 1 0 0" type="plane" size="2 2 .1"/>
        <body><freejoint/><geom size=".25" mass="1"/></body></worldbody></mujoco>''', np.float32, 7)
    data.qpos[:, 2] = .2421875
    data.qvel[:, 2] = -2
    spin = data.qvel[:, 3] = np.arange(7) / 8 + .25
    first = assemble(model, data)
    equal(first.contact_cand, 0)
    initial = runner(model, first, 2, G=2, restitution=.5)
    check(initial.qvel[:, 2], np.ones(7), 'floor rebound')
    second = assemble(model, initial)
    equal(second.contact_cand, 1)
    final = runner(model, second, 2, G=2, restitution=.5)
    check(final.qvel[:, 2], np.full(7, -.5), 'ceiling rebound')
    check(final.qvel[:, 3], spin, 'spin')
    args = IterativeStepState(model, second).temporal(2, 1, joints=True, restitution=.5)
    args['anchor'] = IterativeStepState(model, first).temporal(2, 1, joints=True)['anchor']
    stale = tgs_contact_joint(**args)
    with pytest.raises(AssertionError, match='stale anchor'):
        check(stale.angular[:, 1, -1, 0], spin, 'stale anchor')


def test_rebuild_joint_and_contact(runner):
    model, data = scene('''<mujoco><option timestep=".125" cone="elliptic"/>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom type="plane" size="2 2 .1"/>
        <geom pos="0 0 .609375" quat="0 1 0 0" type="plane" size="2 2 .1"/>
        <body><joint name="z" type="slide" axis="0 0 1" range=".25 .359375"/>
          <geom size=".25" mass="1"/></body></worldbody>
      <actuator><general joint="z" dyntype="integrator" actrange="0 1"/>
        <general joint="z" dyntype="filterexact" dynprm=".25"/></actuator></mujoco>''', np.float32)
    data.qpos[:] = .2421875
    data.qvel[:] = -2
    data.act[:] = [.625, .125]
    data.act_dot[:] = [2, -.5]
    for frame, side in enumerate((1, -1)):
        entry = assemble(model, data)
        equal(entry.contact_cand, [[frame]])
        equal(entry.efc_active[:, :2], [[side == 1, side == -1]])
        entry.efc_force[:] = 77
        entry.qacc_warmstart[:] = -99
        reference = replay(entry, 2, side)
        data = runner(model, entry, 2, 2, restitution=.5)
        equal(data.time, reference.exit['time'])
        equal(data.qpos, reference.exit['xpos'][:, 1, 2:])
        equal(data.qvel, reference.exit['linear'][:, 1, 2:])
        equal(data.solver_niter, 4)
        equal(data.qfrc_constraint, data.qacc)
        assert np.abs(data.efc_force).max() > 0  # the kernel writes the slide-limit and contact rows
        check(data.act, [[min(1, .625 + .25 * (frame + 1)), .125 - (frame + 1) * .125 * (1 - np.exp(-.5))]], 'act')


FREE_KICK = '''<mujoco><option timestep=".125" gravity="0 0 -9.81" cone="elliptic"/>
  <default><geom condim="1"/></default><worldbody><geom type="plane" size="2 2 .1"/>
    <body pos="0 0 .2421875"><freejoint/><geom size=".25" pos=".125 0 0" mass="1"/>
      <body pos=".5 0 0"><joint type="slide" axis="0 0 1" range="-.25 .25"/><geom size=".125" mass="2"/></body>
    </body></worldbody></mujoco>'''


def test_kernel_free_velocity(runner):
    """Built with free=True the kernel starts the sweeps from the entry velocity plus timestep * qacc_smooth
    through the COM Jacobians (a free body carrying a slide child, on the floor), as the reference solve with
    free does; without it the same entry leaves qacc_smooth unread."""
    model, data = scene(FREE_KICK, np.float32, 3)
    data.qvel[:, :6] = [[.125, .25, -.375, .5, -.25, .75]]
    data.qvel[:, 6] = [-.5, 0, .5]
    data.qacc_smooth[:] = np.array([[1, -2, -9.81, .5, 3, -1, 4], [0, 0, -9.81, 0, 0, 0, -9.81],
                                    [-1, 2, 0, -.5, 0, 2, 0]], np.float32)
    entry = assemble(model, data)
    assert entry.efc_active.any()
    kicked = runner(model, entry, 2, 2, free=True)
    plain = runner(model, entry, 2, 2)
    assert np.abs(kicked.qvel - plain.qvel).max() > .1
    # in free fall (no contact, the slide inside its range) the bodies take exactly the kick
    model, data = scene(FREE_KICK.replace('pos="0 0 .2421875"', 'pos="0 0 2"'), np.float32)
    data.qacc_smooth[:] = [[0, 0, -9.81, 0, 0, 0, 0]]
    falling = runner(model, assemble(model, data), free=True)
    check(falling.qvel, [[0, 0, -9.81 / 8, 0, 0, 0, 0]], 'falling')
    equal(falling.qfrc_constraint, 0)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def scene(xml, dtype, count=1):
    source = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(source).cast(np.dtype(dtype))
    snapshot = mujoco.MjData(source)
    mujoco.mj_forward(source, snapshot)
    data = loader.put_data(source, [snapshot] * count, model, dtype)
    return model, data.replace(time=np.arange(count, dtype=dtype) / 8 + 2)


def assemble(model, data):
    for stage in (kinematics, com_pos, com_vel, contact_assemble, constraint_assemble):
        data = stage.run(model, data)
    return data


def matrix(quat):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return rotation.reshape(3, 3)


@pytest.mark.parametrize(('count', 'steps'), [(1, 1), (7, 3), (129, 5)])
def test_eccentric_free(dtype, count, steps):
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body><freejoint/><inertial pos=".25 -.125 .375" quat=".5 -.5 .5 .5"
        mass="2" diaginertia=".5 .625 .75"/></body></worldbody></mujoco>''', dtype, count)
    data.qpos[:] = [.125, .25, -.5, -.5, .5, .5, -.5]
    data.qvel[:] = [.25, -.5, .375, .75, -.25, .5]
    data.qvel[:, 3] += np.arange(count) / 256
    data = assemble(model, data)
    initial = {name: getattr(data, name).copy() for name in integrated.BINDING.writes}
    result, end = integrated.solve(model, data, steps, 2)
    positions, velocities = [], []
    for pose, speed in zip(data.qpos.astype(float), data.qvel.astype(float), strict=True):
        quat = pose[3:].copy()
        offset = matrix(quat) @ model.body_ipos[1]
        spin = matrix(quat) @ speed[3:]
        linear = speed[:3] + np.cross(spin, offset)
        center = pose[:3] + offset + .125 * linear
        mujoco.mju_quatIntegrate(quat, speed[3:], .125)
        arm = matrix(quat) @ model.body_ipos[1]
        positions.append(np.r_[center - arm, quat])
        velocities.append(np.r_[linear - np.cross(spin, arm), speed[3:]])
    reference_check(result.qpos, positions)
    reference_check(result.qvel, velocities)
    equal(result.qpos[:, 3:], end.xquat[:, 1])
    equal(result.qfrc_constraint, 0)
    equal(result.time, data.time + .125)
    equal(result.qacc, (result.qvel - data.qvel) / .125)
    equal(result.qacc_warmstart, result.qacc)
    assert not np.shares_memory(result.qacc_warmstart, result.qacc)
    for name, value in initial.items():
        equal(getattr(data, name), value)


def test_off_center_impact_then_release(dtype):
    model, data = scene('''<mujoco><option timestep=".125" cone="elliptic"/>
      <default><geom condim="1"/></default><worldbody><geom type="plane" size="2 2 .1"/>
      <body pos="0 0 .234375" quat=".5 .5 .5 .5"><freejoint/><geom size=".25"/>
        <inertial pos="0 0 .125" mass="1" diaginertia=".125 .125 .125"/>
      </body></worldbody></mujoco>''', dtype)
    data.qvel[:, 2] = -1
    data = assemble(model, data)
    result = integrated.run(model, data, restitution=.6875)
    equal(result.qfrc_constraint, [[0, 0, 12, 0, 0, 0]])
    quat = np.full(4, .5)
    for frame in (1, 2):
        mujoco.mju_quatIntegrate(quat, np.array([1.5, 0, 0]), .125)
        arm = matrix(quat)[:, 2] * .125
        origin = [.125, 0, .234375 + frame * .0625] - arm
        linear = [0, 0, .5] - np.cross([0, 1.5, 0], arm)
        reference_check(result.qpos[0], np.r_[origin, quat])
        reference_check(result.qvel[0], np.r_[linear, 1.5, 0, 0])
        if frame == 1:
            released = assemble(model, result)
            equal(released.efc_active, False)
            result, end = integrated.solve(model, released, 3, 2, restitution=.6875)
            equal(end.trace.contact_impulse, 0)
            equal(result.qfrc_constraint, 0)


@pytest.mark.parametrize('spin', [0., .75])
def test_reference_moving_parent(dtype, spin):
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body><freejoint/><geom size=".125" pos=".125 0 0" mass="1"/>
        <body pos=".5 -.125 .125" quat=".5 .5 .5 .5">
          <joint type="slide" axis="1 0 0" ref=".375" range="-1 1"/>
          <geom size=".125" pos=".25 0 0" mass="2"/>
        </body></body></worldbody></mujoco>''', dtype, 2)
    data.qpos[:, 7] = .5
    data.qvel[:, :6] = [.375, -.75, .25, 0, 0, spin]
    data.qvel[:, 6] = [0, .5]
    data = assemble(model, data)
    result = integrated.run(model, data, 3, 2)
    angle = spin * .125
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    axis = rotation[:, 1]
    relative = np.array([.375, .25, .125])
    rate = np.cross([0, 0, spin], relative) + np.array([[0, 0, 0], [0, .5, 0]])
    final = relative + .125 * rate
    reference_check(result.qpos[:, 7], .375 + final @ axis + .125 - .25)
    reference_check(result.qvel[:, 6], (rate - np.cross([0, 0, spin], final)) @ axis)
    if spin == 0:
        equal(result.qvel[:, 6], [0, .5])


@pytest.mark.parametrize('steps', [1, 2, 4])
def test_reference_rotated_limits(dtype, steps):
    model, data = scene('''<mujoco><option timestep=".125"/><worldbody>
      <body pos=".25 -.5 .75" quat=".5 .5 .5 .5">
        <joint type="slide" axis=".6 0 .8" ref=".125" range="-.25 .75"/>
        <geom size=".125" pos=".25 0 .125" mass="2"/>
      </body></worldbody></mujoco>''', dtype, 3)
    data.qpos[:, 0] = [-.28125, .78125, .25]
    data.qvel[:, 0] = [-.125, .125, -.25]
    data = assemble(model, data)
    result, end = integrated.solve(model, data, steps, 2)
    speed = np.array([.25 * steps, -.25 * steps, -.25])
    reference_check(result.qvel[:, 0], speed)
    reference_check(result.qpos[:, 0], data.qpos[:, 0] + .125 * speed)
    reference_check(result.qfrc_constraint[:, 0], 16 * (speed - data.qvel[:, 0]))
    equal(end.trace.joint_active[:, :, 0], [[True, False], [False, True], [False, False]])
    reference_check(end.trace.axis[0, 0, 0], [.8, .6, 0])


def replay(data, steps, side):
    def slot(value):
        return np.asarray([[value]], float)

    center = data.xipos[0, 1].astype(float)
    point = data.contact_pos[0, 0].astype(float)
    bound = .25 if side == 1 else .359375
    return tgs_substep_reference(
        data.time, timestep=.125, substeps=steps, iterations=2,
        xpos=data.xipos, xquat=data.xquat, linear=data.cvel[..., 3:], angular=data.cvel[..., :3],
        inv_mass=np.array([[0., 1.]]), inv_inertia=np.array([[np.zeros((3, 3)), 40 * np.eye(3)]]),
        body=np.array([[[0, 1]]]), anchor=slot([point, point - center]), frame=data.contact_frame,
        friction=slot(1), gap0=data.contact_dist, valid=slot(True).astype(bool), restitution=slot(.5),
        threshold=slot(0), joint_body=np.array([[[0, 1]]]), local_anchor=slot([center, np.zeros(3)]),
        local_axis=slot([0, 0, 1]), target=slot(bound - center[2]), side=slot(side),
        joint_valid=slot(True).astype(bool), beta=slot(1), max_impulse=slot(np.inf))


def row_forces(model, entry, trace, dt):
    """efc_force of a frame from its trace: slide-limit and contact impulses summed over the substeps / dt.

    The slide-limit rows are signed (+ at the lower limit, - at the upper one); an elliptic contact of
    dimension 3 takes its normal and two sliding components.
    """
    layout = make_constraint_layout(model)
    expected = np.zeros_like(entry.efc_force)
    rows = np.flatnonzero(layout.efc_type == ConstraintType.LIMIT_JOINT)
    lower = [layout.starts[ConstraintType.LIMIT_JOINT, obj] for obj in layout.efc_id[rows]]
    side = np.where(rows == lower, 1, -1).astype(entry.dtype)
    expected[:, rows] = side * trace.joint_impulse.sum(axis=2) / dt
    for slot, address in enumerate(layout.contact_efc_address):
        live = entry.efc_active[:, address]
        expected[:, address:address + 3] = np.where(live[:, None], trace.contact_impulse[:, slot].sum(axis=1) / dt, 0)
    return expected


@pytest.mark.parametrize('steps', [1, 2, 4])
def test_two_frames(dtype, steps):
    model, data = scene('''<mujoco><option timestep=".125" cone="elliptic"/>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom type="plane" size="2 2 .1"/>
        <geom pos="0 0 .609375" quat="0 1 0 0" type="plane" size="2 2 .1"/>
        <body><joint name="z" type="slide" axis="0 0 1" range=".25 .359375"/>
          <geom size=".25" mass="1"/></body></worldbody>
      <actuator><general joint="z" dyntype="integrator" actrange="0 1"/>
        <general joint="z" dyntype="filterexact" dynprm=".25"/></actuator></mujoco>''', dtype)
    data.qpos[:] = .2421875
    data.qvel[:] = -2
    data.act[:] = [.625, .125]
    data.act_dot[:] = [2, -.5]
    for frame, side in enumerate((1, -1)):
        data = assemble(model, data)
        equal(data.contact_cand, [[frame]])
        equal(data.efc_active[:, :2], [[side == 1, side == -1]])
        reference = replay(data, steps, side)
        entry = data.replace(efc_force=np.full_like(data.efc_force, 77),
                             qacc_warmstart=np.full_like(data.qacc_warmstart, -99))
        result, end = integrated.solve(model, entry, steps, 2, restitution=.5)
        equal(end.entry + data.time[:, None], reference.time[:, :-1])
        equal(end.end + data.time[:, None], reference.time[:, 1:])
        equal(result.time, reference.exit['time'])
        equal(result.solver_niter, 2 * steps)
        reference_check(result.efc_force, row_forces(model, entry, end.trace, dtype(.125)))
        equal(entry.efc_force, 77)
        equal(end.trace.joint_impulse[:, frame:frame + 1], reference.joint_impulse)
        equal(end.trace.joint_impulse[:, 1 - frame], 0)
        equal(end.trace.contact_impulse, reference.contact_impulse)
        equal(end.trace.contact_target, reference.contact_target)
        equal(end.trace.xpos, reference.xpos)
        equal(end.trace.linear, reference.linear)
        equal(result.qpos, reference.exit['xpos'][:, 1, 2:])
        equal(result.qvel, reference.exit['linear'][:, 1, 2:])
        equal(result.qacc, (result.qvel - data.qvel) * 8)
        equal(result.qfrc_constraint, result.qacc)
        equal(result.qacc_warmstart, result.qacc)
        reference_check(result.act, [[min(1, .625 + .25 * (frame + 1)), .125 - (frame + 1) * .125 * (1 - np.exp(-.5))]])
        data = result


def test_reject_hinge(dtype):
    model, data = scene('''<mujoco><worldbody><body><joint/><geom size=".125"/></body></worldbody></mujoco>''', dtype)
    with pytest.raises(NotImplementedError, match='free or slide'):
        integrated.run(model, data)


RECORDED = '''<mujoco><option timestep=".002"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="0 0 .1" euler="10 20 30"><freejoint/><geom type="box" size=".1 .1 .1" mass="2"/></body>
  </worldbody></mujoco>'''


def test_diverged_record_environment_stays_in_its_row():
    """With per-environment body records, an environment whose record inertia went NaN stays in its own row
    (NaN inverse inertia, as on the device); the other environment steps as in a clean batch."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from neuron_sim.solver.solver import Options

    sim = Sim(RECORDED, 2, 'cpu', np.float64,
              options=(Options(method='tgs', iterations=4), ns.rigid.Options(body_override=True)))
    sim.forward()
    model = sim._model.cast(sim._data.dtype)
    # the stored contact-slot keys are 0 (docs/topics/constraints.md); the step entry hands the solve the
    # model's layout keys, and so does this direct call
    layout = make_constraint_layout(model)
    data = sim._data.replace(**{name: np.broadcast_to(getattr(layout, name), getattr(sim._data, name).shape).copy()
                                for name in ('efc_type', 'efc_id')})
    assert data.efc_active.any()
    clean = integrated.run(model, data, 1, 4)
    cinert = data.cinert.copy()
    cinert[0] = np.nan
    poisoned = data.replace(cinert=cinert)
    result = integrated.run(model, poisoned, 1, 4)
    for name in integrated.BINDING.writes:
        equal(getattr(result, name)[1], getattr(clean, name)[1], err_msg=name)
    assert IterativeStepState(model, poisoned).records() is not None


@pytest.mark.simulator
@pytest.mark.parametrize('substeps', [1, 2])
def test_step_starts_from_free_velocity(substeps):
    """A step with Options(method='tgs') on the simulator runs the tgs_integrated_solve kernel with the frame's
    gravity kick: a falling box gains timestep * g per step, and a box on the floor matches the reference device."""
    from neuron_sim.runtime import launcher
    from neuron_sim.sim import Sim
    from neuron_sim.solver.solver import Options

    xml = '''<mujoco><option timestep=".01" cone="elliptic"/><worldbody><geom type="plane" size="4 4 .1"/>
      <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" mass="2"/></body>
      <body pos="1 0 .099"><freejoint/><geom type="box" size=".1 .1 .1" mass="2"/></body>
      </worldbody></mujoco>'''
    options = Options(method='tgs', substeps=substeps, iterations=4)
    results = {}
    for device in ('sim', 'reference'):
        sim = Sim(xml, 2, device, np.float32, options=(options,))
        sim.step(3)
        if device == 'sim':
            records = [record for record in launcher.last_run()['steps']
                       if record['segment'] == 'tgs_integrated_solve']
            assert records and all(record['execution'] != 'host' for record in records)
        results[device] = sim.read('qpos', 'qvel')
    actual, expected = results['sim'], results['reference']
    np.testing.assert_allclose(actual['qvel'][:, 2], -3 * .01 * 9.81, rtol=1e-5)
    for field in ('qpos', 'qvel'):
        np.testing.assert_allclose(actual[field], expected[field], rtol=1e-4, atol=1e-5, err_msg=field)
