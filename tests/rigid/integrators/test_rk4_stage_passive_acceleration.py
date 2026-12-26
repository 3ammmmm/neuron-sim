"""Trace spring and damping contributions through the RK4 smooth forward prefix."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader, plan
from tests.support import compiled
from tests.support import fixtures as testing
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.rigid.core.passive import reference as passive
from neuron_sim.rigid.core.solve_m import reference as solve_m

XML = '''<mujoco>
  <compiler angle="radian"/>
  <option integrator="RK4" timestep=".125"><flag constraint="disable"/></option>
  <worldbody><body>
    <joint axis="0 0 1" stiffness="6" springref="-.25" damping="1.5" armature=".5"/>
    <inertial pos=".25 0 0" mass="2" diaginertia=".25 .375 .5"/>
    <body pos=".75 0 0">
      <joint axis="0 0 1" stiffness="9" springref=".125" damping=".625" armature=".25"/>
      <inertial pos=".375 0 0" mass="1" diaginertia=".125 .125 .1875"/>
    </body>
  </body></worldbody>
</mujoco>'''


@pytest.fixture(scope='module')
def reference():
    from tests.support.mujoco_reference import kernel_compare

    yield kernel_compare, kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(leaf, *args):
        if request.param == 'nki':
            with _testing.simulator_only():
                return leaf.simulate_batch(*args)
        folder = tmp_path_factory.mktemp(leaf.segment)
        neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    mjm = loader.compile_source(XML)
    model = loader.put_model(mjm).cast(np.float32)
    steps = plan.build_plan(model, through='acceleration').steps
    assert all(step.kind == 'segment' for step in steps)
    leaves = [ops.locate(step.name, 'kernel').build(model) for step in steps]

    def run(data, kernels=leaves):
        for leaf in kernels:
            data = data.replace(**_rk4_plan._bind(leaf, data, launch))
        return data

    return mjm, model, launch, run, leaves[-1]


@pytest.fixture(scope='module', params=[1, 7, 129])
def stages(backend, request):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage

    mjm, model, launch, run, _ = backend
    nenv = request.param
    offset = np.arange(nenv, dtype=np.float32)[:, None] / 1024
    initial = loader.make_data(model, nenv, np.float32).replace(
        qpos=offset + np.array([.5, -.75], np.float32),
        qvel=offset + np.array([1., -1.5], np.float32),
        qfrc_applied=offset + np.array([-.5, .75], np.float32), time=.25 + offset[:, 0])
    first = np.full_like(initial.qvel, [8, -4])
    second = np.full_like(first, [-12, 16])
    second[1::3] = first[1::3]
    rate = initial.qvel.copy()
    rate[np.arange(nenv) % 3 != 2] += [-2., 3.]
    probes = ((.5, initial.qvel, first), (.5, rate, second), (1., -initial.qvel, -first))
    results = [run(initial)]
    for fraction, position_rate, previous_qacc in probes:
        interval = fraction * mjm.opt.timestep
        trial = _rk4_smooth_stage._state_kernel(model, 1, interval)
        state = _rk4_plan._bind(trial, initial, launch, position_rate=position_rate, previous_qacc=previous_qacc)
        expected = dict(qpos=initial.qpos.astype(np.float64) + interval * position_rate,
                        qvel=initial.qvel.astype(np.float64) + interval * previous_qacc,
                        time=initial.time.astype(np.float64) + interval)
        testing.assert_fields(state, expected, 'integrate_rk4', dtype=np.float32)
        results.append(run(results[-1].replace(**state)))
    return results


def _reference(mjm, data):
    frames = []
    for env in range(data.nenv):
        frame = mujoco.MjData(mjm)
        frame.time = data.time[env]
        frame.qpos[:] = data.qpos[env]
        frame.qvel[:] = data.qvel[env]
        frame.qfrc_applied[:] = data.qfrc_applied[env]
        mujoco.mj_forward(mjm, frame)
        frames.append(frame)
    spring = -mjm.jnt_stiffness * (data.qpos - mjm.qpos_spring)
    damper = -mjm.dof_damping * data.qvel
    bias = np.stack([frame.qfrc_bias for frame in frames])
    return frames, spring + damper - bias + data.qfrc_applied


def _residual(reference, mass, solution, force):
    kernel_compare, bounds = reference
    error = kernel_compare.metrics.backward_error(mass, solution, force)
    floor, tol = bounds.lookup('solve_m', 'solve_m_residual', 'kernel')
    return kernel_compare.metrics.check_array('solve_m_residual', error, np.zeros_like(error), floor, tol, np.float64)


@pytest.mark.parametrize('stage', range(4))
def test_current_stage(backend, stages, reference, stage):
    mjm, model, *_ = backend
    kernel_compare, bounds = reference
    data = stages[stage]
    frames, force = _reference(mjm, data)
    for module in (passive, acceleration):
        name = module.BINDING.segment
        segment = kernel_compare.seglib.get(name)
        numpy_ref = module.run(model, data)
        got = {field: getattr(data, field) for field in segment.writes}
        want = {field: getattr(numpy_ref, field) for field in segment.writes}
        snapshots = [kernel_compare.runner.snapshot(segment, mjm, frame, None) for frame in frames]
        case = kernel_compare.runner.Case(segment, name, 'rk4_passive', XML, '', data.nenv, 0, 1, 1,
                                          mjm, mjm, frames, snapshots, {})
        for checks in (kernel_compare.kernel_vs_reference(case, got, want, bounds),
                       kernel_compare.runner.compare(case, got, bounds, 'float32', np.float32)):
            assert {check.field.split(':')[-1] for check in checks} == set(segment.writes)
            assert all(check.ok for check in checks), [check.line() for check in checks]

    mass = loader.get_data(model, data)['M']
    dense = np.empty_like(mass, dtype=np.float64)
    for matrix, frame in zip(dense, frames, strict=True):
        mujoco.mj_fullM(mjm, frame, matrix)
    testing.assert_fields({'M': mass}, {'M': dense}, 'crb', dtype=np.float32)
    factored = solve_m.solve(model, data.qLD, data.qLDiagInv, force.astype(np.float32))
    testing.assert_fields(vars_from_acceleration(data), {'qfrc_smooth': force, 'qacc_smooth': factored},
                          'acceleration', dtype=np.float32)
    for solution in (data.qacc_smooth, factored):
        check = _residual(reference, mass, solution, force)
        assert check.ok, check.line()


def vars_from_acceleration(data):
    return {name: getattr(data, name) for name in acceleration.BINDING.writes}


def test_equal_time_interventions(stages):
    left, right = stages[1:3]
    np.testing.assert_array_equal(left.time, right.time)
    mode = np.arange(left.nenv) % 3
    for field, changed in (('qpos', mode != 2), ('qfrc_spring', mode != 2), ('qvel', mode != 1),
                           ('qfrc_damper', mode != 1), ('qfrc_passive', mode >= 0), ('qacc_smooth', mode >= 0)):
        different = getattr(left, field) != getattr(right, field)
        np.testing.assert_array_equal(different, np.broadcast_to(changed[:, None], different.shape), err_msg=field)


@pytest.mark.parametrize('stale', ['qfrc_spring', 'qfrc_damper'])
def test_reject_previous_component(backend, stages, reference, stale):
    mjm, model, _, run, kernel = backend
    previous, current = stages[1:3]
    other = 'qfrc_damper' if stale == 'qfrc_spring' else 'qfrc_spring'
    wrong = getattr(previous, stale) + getattr(current, other)
    replay = run(current.replace(qfrc_passive=wrong), [kernel])
    frames, force = _reference(mjm, current)
    changed = np.any(getattr(previous, stale) != getattr(current, stale), axis=1)
    assert changed.any()
    for name, value in vars_from_acceleration(replay).items():
        expected = np.stack([getattr(frame, name) for frame in frames])
        with pytest.raises(AssertionError, match=f'^{name}:'):
            testing.assert_fields({name: value[changed]}, {name: expected[changed]}, 'acceleration', dtype=np.float32)
        np.testing.assert_array_equal(value[~changed], getattr(current, name)[~changed])
    mass = loader.get_data(model, current)['M']
    assert not _residual(reference, mass, replay.qacc_smooth, force).ok
