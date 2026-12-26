"""Run the resident TGS handle rotation with real NKI leaves at both simulation levels."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.primitives.support import reference as support
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as numpy_ref
from tests.support.chip_probe import resources
from tests.solver.pgs.test_pgs_resident_plan import _snapshot, _stage, _tensor
from tests.solver.tgs.test_tgs_integrated_solve import check, compare
from tests.solver.tgs.test_tgs_integrated_solve import assemble, scene

equal = np.testing.assert_array_equal
FREE = '<body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>'
SLIDE = '<body><joint type="slide" axis="1 0 0" range="0 1"/><geom mass="2" size=".125"/></body>'
FLOOR = '''<geom type="plane" size="1 1 .1"/><body><freejoint/><geom size=".25" mass="1"/></body>'''


def batch(world, count):
    return scene(f'''<mujoco><option timestep=".125" cone="elliptic"/><default><geom condim="1"/></default>
                  <worldbody>{world}</worldbody></mujoco>''', np.float32, count)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv, device as _device, resident_plan as _resident_plan
    from neuron_sim.solver.tgs import tgs_resident_plan
    from tests.support import kernel_contract_checks as _testing

    from tests.support import compiled

    captures = []

    def launch(kernel, inputs, outputs):
        args = [inputs[name].reshape(shape) for name, shape in zip(kernel.input_names, kernel.shapes, strict=True)]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                results = kernel.simulate_batch(*args)
        else:
            folder = tmp_path_factory.mktemp('resident_tgs')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, results = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            report = resources(folder)
            assert Path(neff).stat().st_size and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, result in zip(kernel.output_names, results, strict=True):
            np.copyto(outputs[name], result.reshape(outputs[name].shape), casting='no')
        captures.append({name: value.copy() for name, value in outputs.items()})

    def prepare(step, specs):
        return (SimpleNamespace(model_ref=step.kernel), {name: name for name in step.kernel.input_names},
                {name: name for name in step.kernel.output_names})

    monkeypatch.setattr(_device, '_runtime', lambda: (None, SimpleNamespace(execute=launch)))
    monkeypatch.setattr(_resident_plan, '_compile', prepare)
    monkeypatch.setattr(_resident_plan, '_allocate',
                        lambda name, spec: _tensor(np.full((128, *spec.shape),
                                                          np.nan if spec.dtype.kind == 'f' else -99, spec.dtype)))

    def bind(model, data, **options):
        plan = tgs_resident_plan.build(model, **options)
        device = _device.DeviceData(data.nenv, np.float32, {}, {}, {})
        _stage(device, data, plan.inputs.keys() | plan.outputs.keys())
        bound = _resident_plan.bind(model, device, plan)
        assert set(plan.outputs) == {name for name in numpy_ref.BINDING.writes if getattr(data, name).size}
        assert not (plan.inputs.keys() & {'qacc', 'qacc_warmstart', 'efc_force'})
        assert not (set(plan.outputs.values()) & plan.workspace.keys())

        def run(frame):
            _stage(device, frame, plan.inputs.keys() - plan.outputs.keys())
            entry = _snapshot(device, frame)
            for name in plan.outputs:
                equal(getattr(entry, name), getattr(frame, name))
            old = device.tensors.copy()
            captures.clear()
            events = bound.run()
            assert device.written == plan.outputs.keys()
            for name, value in plan.outputs.items():
                assert bound.tensors(value) is old[name] and device.tensors[name] is not old[name]
            assert [(event['path'], event['batch']) for event in events] == [
                (stage.name, index) for stage in plan.steps for index in range(bound.batches)]
            trace = []
            for start in range(0, len(captures), bound.batches):
                group = captures[start:start + bound.batches]
                trace.append({key: np.concatenate([part[key] for part in group])[:data.nenv] for key in group[0]})
            actual = _snapshot(device, frame)
            equal(actual.time, entry.time + np.float32(model.opt.timestep))
            return actual, trace

        return run, bound

    return bind


def verify(model, entry, result, substeps, iterations=1, free=None, **options):
    """``free``: the free velocity increment of a plan built with ``free=True``, or None."""
    actual, stages = result
    expected, end = numpy_ref.solve(model, entry, substeps, iterations, free=free, **options)
    args = IterativeStepState(model, entry).temporal(substeps, iterations, joints=True, **options)
    if free is not None:
        linear, angular = support.jac(model, entry, entry.xipos, np.arange(model.nbody))
        args['angular'] += np.einsum('ebvi,ev->ebi', angular, free)
        args['linear'] += np.einsum('ebvi,ev->ebi', linear, free)
    args.update(pair_ids=args['body'], motion=np.concatenate((args['linear'], args['angular']), axis=-1),
                displacement=np.zeros_like(args['xpos']), closed=np.zeros_like(args['valid']))
    for name, value in stages[0].items():
        reference = args[name].reshape(value.shape)
        if reference.dtype.kind in 'biu':
            equal(value, reference)
        else:
            check(value, reference, name)
    assert len(stages) == substeps + 2
    trace = end.trace
    closed = np.zeros_like(args['valid'])
    for index, step in enumerate(stages[1:-1]):
        check(step['motion'][:, :, :3], trace.linear[:, :, index], 'linear')
        check(step['motion'][:, :, 3:], trace.angular[:, :, index], 'angular')
        for port, name in [('arms', 'arm'), ('xipos', 'xpos'), ('xquat', 'xquat'), ('normal_gap', 'gap'),
                           ('contact_load', 'contact_impulse'), ('joint_points', 'joint_anchor'),
                           ('joint_load', 'joint_impulse')]:
            reference = getattr(trace, name)[:, :, index]
            if reference.size:
                check(step[port], reference.reshape(step[port].shape), port)
        if 'arms' in step:
            check(step['initial_arm'], trace.arm[:, :, 0].reshape(step['arms'].shape), 'initial_arm')
            linear = args['linear'] if not index else trace.linear[:, :, index - 1]
            angular = args['angular'] if not index else trace.angular[:, :, index - 1]
            pair = np.arange(entry.nenv)[:, None, None], args['body']
            points = linear[pair] + np.cross(angular[pair], trace.arm[:, :, index])
            incoming = np.sum((points[:, :, 1] - points[:, :, 0]) * args['frame'][:, :, 0], axis=2)
            gap = trace.gap[:, :, index] + incoming * (args['timestep'] / np.float32(substeps))
            closed |= (trace.normal_response[:, :, index] > 0) & (incoming < 0) & (gap <= 0)
            equal(step['closed'][..., 0], closed)
        check(step['displacement'], trace.xpos[:, :, index] - entry.xipos, 'displacement')
    compare(actual, expected, entry, np.float32(model.opt.timestep))
    return actual


@pytest.mark.parametrize(('count', 'steps'), [(1, 1), (129, 3)])
def test_free(execute, count, steps):
    model, data = batch(FREE, count)
    data.qvel[:, 0] = np.arange(count) / 128 + .25
    data.qvel[:, 4] = .75
    data.qacc_warmstart[:] = 123
    entry = assemble(model, data)
    run, _ = execute(model, entry, substeps=steps)
    result = verify(model, entry, run(entry), steps)
    check(result.qpos[:, 0], entry.qvel[:, 0] / 8, 'one advance')
    check(result.qpos[:, 5], np.full(count, np.sin(.75 / 16)), 'spin')


def test_slide_entry_release(execute):
    model, data = batch(SLIDE, 128)
    data.qpos[:, 0] = np.resize([-.015625, 1.015625, .015625, .5], data.nenv)
    data.qvel[:, 0] = np.resize([-.25, .25, -.25, 0], data.nenv)
    entry = assemble(model, data)
    run, _ = execute(model, entry, substeps=2, iterations=2)
    first = verify(model, entry, run(entry), 2, 2)
    check(first.qvel[:4, 0], [.25, -.25, -.25, 0], 'first limit response')
    second = assemble(model, first)
    equal(second.efc_active[:4].any(axis=1), [False, False, True, False])
    final = verify(model, second, run(second), 2, 2)
    check(final.qvel[:4, 0], [.25, -.25, .25, 0], 'second limit response')
    equal(final.time, data.time + .25)


def test_moving_contact(execute):
    model, data = batch(FLOOR, 4)
    data.qpos[:, 2] = [.2421875, .5, .234375, .75]
    data.qvel[:, 2] = -1
    data.qvel[:, 3] = [.5, .75, 1, 1.25]
    entry = assemble(model, data)
    run, _ = execute(model, entry, substeps=2, restitution=.5)
    result = run(entry)
    assert not np.array_equal(result[1][1]['arms'], result[1][2]['arms'])
    first = verify(model, entry, result, 2, restitution=.5)
    second = assemble(model, first)
    final = verify(model, second, run(second), 2, restitution=.5)
    equal(final.time, data.time + .25)


def test_free_velocity_with_restitution(execute):
    """Built for a step (free=True), the entry adds the smooth kick timestep * qacc_smooth to the entry
    twists; qacc stays the whole velocity difference of the frame."""
    model, data = batch(FLOOR, 4)
    data.qpos[:, 2] = [.2421875, .5, .234375, .75]
    data.qvel[:, 2] = -1
    data.qvel[:, 3] = [.5, .75, 1, 1.25]
    data.qacc_smooth[:] = [.5, -.25, -9.8125, .75, -.5, .25]
    entry = assemble(model, data)
    run, _ = execute(model, entry, substeps=2, restitution=.5, free=True)
    free = np.float32(model.opt.timestep) * entry.qacc_smooth
    result = verify(model, entry, run(entry), 2, free=free, restitution=.5)
    flying = numpy_ref.run(model, entry, 2, restitution=.5)
    assert np.abs(result.qvel - flying.qvel)[[1, 3]].min() > .01
    check(result.qvel[[1, 3]], entry.qvel[[1, 3]] + free[[1, 3]], 'no contact: the free velocity')


def test_joint_and_contact(execute):
    model, data = batch(FLOOR.replace('<freejoint/>', '<joint type="slide" axis="0 0 1" range=".25 1"/>'), 4)
    data.qpos[:, 0] = [.234375, .5, .21875, 1.03125]
    data.qvel[:, 0] = [-1, .25, -.5, .25]
    entry = assemble(model, data)
    assert entry.efc_active[0].sum() == 2
    run, _ = execute(model, entry, substeps=2, iterations=2)
    verify(model, entry, run(entry), 2, 2)


def test_withdraw_load(execute):
    model, data = batch(FREE, 4)
    data.xfrc_applied[:, 1, 0] = [8, -4, 0, 2]
    entry = assemble(model, data)
    run, _ = execute(model, entry, substeps=4, load_steps=(0, 2))
    first, stages = run(entry)
    kick = entry.xfrc_applied[:, 1, 0] / 64
    short = replace(model, opt=replace(model.opt, timestep=1 / 32))
    reference = entry
    for index, step in enumerate(stages[1:-1]):
        speed = reference.qvel.copy()
        if index in (0, 2):
            speed[:, 0] += kick
        reference = numpy_ref.run(short, assemble(short, reference.replace(qvel=speed)))
        equal(step['motion'][:, 1, :3], reference.qvel[:, :3])
        equal(step['xipos'][:, 1], reference.qpos[:, :3])
    for step, count, distance in zip(stages[1:-1], [1, 1, 2, 2], [1, 2, 4, 6], strict=True):
        equal(step['motion'][:, 1, 0], kick * count)
        equal(step['xipos'][:, 1, 0], kick * distance / 32)
    equal(first.qacc[:, 0], kick * 16)
    equal(first.qfrc_constraint, 0)
    second = assemble(model, first.replace(xfrc_applied=np.zeros_like(entry.xfrc_applied)))
    final = verify(model, second, run(second), 4)
    equal(final.qpos[:, 0], kick * 14 / 32)
    equal(final.time, data.time + .25)


@pytest.mark.parametrize('steps', [1, 2])
def test_free_velocity(execute, steps):
    """free=True: the entry adds timestep * qacc_smooth through the COM Jacobians, as the reference solve with
    free; the commit's constraint force leaves the kick out and qacc keeps it."""
    model, data = batch(FLOOR.replace('<freejoint/>', '<freejoint/><body pos=".5 0 0"><joint type="slide" '
                                      'axis="0 0 1" range="-.25 .25"/><geom size=".125" mass="2"/></body>'), 4)
    data.qpos[:, 2] = [.2421875, .5, .234375, .75]
    data.qvel[:, 2] = -1
    data.qvel[:, 3:6] = [[.5, -.25, .75]]
    data.qacc_smooth[:] = np.array([[0, 0, -9.81, 0, 0, 0, 0], [1, -2, -9.81, .5, 3, -1, 4],
                                    [-1, 2, 0, -.5, 0, 2, -4], [0, 0, -9.81, 0, 0, 0, 0]], np.float32)
    entry = assemble(model, data)
    assert entry.efc_active.any()
    run, _ = execute(model, entry, substeps=steps, iterations=2, free=True)
    actual, stages = run(entry)
    free = np.float32(model.opt.timestep) * entry.qacc_smooth
    expected, end = numpy_ref.solve(model, entry, steps, 2, free=free)
    plain = numpy_ref.run(model, entry, steps, 2)
    assert np.abs(expected.qvel - plain.qvel).max() > .1
    for index, step in enumerate(stages[1:-1]):
        check(step['motion'][:, :, :3], end.trace.linear[:, :, index], 'linear')
        check(step['motion'][:, :, 3:], end.trace.angular[:, :, index], 'angular')
    compare(actual, expected, entry, np.float32(model.opt.timestep))
    # the last environment does not touch the floor: its free body falls by exactly the kick
    check(actual.qvel[3, :3], entry.qvel[3, :3] + free[3, :3], 'falling')


@pytest.mark.parametrize(('steps', 'loads'), [(1, (0,)), (4, (0, 2))])
def test_free_velocity_with_load_steps(execute, steps, loads):
    """free=True with load_steps: qacc_smooth holds xfrc_applied (the acceleration segment adds it), and the load
    substeps apply it again, so the entry kick leaves its part out and the wrench counts once, at the load
    substeps. A free body with unit inertia under gravity: the kick is gravity only, each load substep adds
    (timestep / steps) * (force / mass, torque); with every substep loaded the frame is the reference solve with
    free = timestep * qacc_smooth (cpu and simulator, which hold xfrc_applied in qacc_smooth only)."""
    from neuron_sim.rigid.core.acceleration import reference as acceleration

    model, data = batch(FREE, 3)
    data.qvel[:, :3] = [[.25, -.5, .125]]
    data.xfrc_applied[:, 1] = [[4, -2, 8, .5, -.25, 1], [0, 0, 0, 0, 0, 0], [-6, 1, -3, -1, .75, .5]]
    entry = acceleration.run(model, assemble(model, data))
    gravity = acceleration.run(model, entry.replace(xfrc_applied=np.zeros_like(entry.xfrc_applied))).qacc_smooth
    dt = np.float32(model.opt.timestep)
    assert np.abs(entry.qacc_smooth - gravity).max() > 1
    run, _ = execute(model, entry, substeps=steps, load_steps=loads, free=True)
    actual, stages = run(entry)
    impulse = entry.xfrc_applied[:, 1] / np.array([2, 2, 2, 1, 1, 1], np.float32) * (dt / steps)
    check(stages[0]['motion'][:, 1], entry.qvel + dt * gravity, 'entry: the gravity kick only')
    check(actual.qvel, entry.qvel + dt * gravity + len(loads) * impulse, 'counted once per load substep')
    equal(actual.qfrc_constraint, 0)
    if len(loads) == steps:
        expected = numpy_ref.run(model, entry, steps, free=dt * entry.qacc_smooth)
        compare(actual, expected, entry, dt)


@pytest.mark.simulator
@pytest.mark.parametrize('execute', ['nki'], indirect=True)
@pytest.mark.parametrize(('fault', 'field'), [('advance', 'xipos'), ('backedge', 'linear'),
                                            ('anchor', 'arms'), ('load', 'linear')])
def test_reject_fault(execute, fault, field):
    model, data = batch(FLOOR, 4)
    data.qpos[:, 2] = .2421875
    data.qvel[:, 2] = -1
    data.qvel[:, 3] = .75
    data.xfrc_applied[:, 1, 0] = 2
    entry = assemble(model, data)
    run, bound = execute(model, entry, substeps=2, restitution=.5,
                         load_steps=(0, 1) if fault == 'load' else ())
    second = bound.program.steps[2]
    if fault == 'advance':
        second.inputs['origin_com'] = 'step_0_xipos'
    elif fault == 'backedge':
        second.inputs['motion'] = 'entry_motion'
    elif fault == 'anchor':
        second.inputs['xquat'] = 'xquat'
    result = run(entry)
    if fault == 'load':
        with pytest.raises(AssertionError, match=field):
            check(result[1][2]['motion'][:, 1, 0], np.full(4, .125), field)
    else:
        with pytest.raises(AssertionError, match=field):
            verify(model, entry, result, 2, restitution=.5)


@pytest.mark.simulator
@pytest.mark.parametrize('options', [dict(G=2), dict(substeps=0), dict(iterations=True),
                                     dict(load_steps=(0, 0)), dict(load_steps=(1,)), dict(free=1)])
def test_invalid_budget(options):
    from neuron_sim.solver.tgs import tgs_resident_plan

    model, _ = batch(FREE, 1)
    with pytest.raises(ValueError):
        tgs_resident_plan.build(model, **options)
