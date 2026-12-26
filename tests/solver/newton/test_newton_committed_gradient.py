# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Newton endpoint (MuJoCo 4.1.0 MJX solver.py) to PrimalUpdateGrad (engine_solver.c)."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton.newton_generalized_gradient import GeneralizedGradient, newton_generalized_gradient
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.linesearch.test_solver_linesearch import scalar_problem
from tests.solver.newton.test_newton_commit_point import run
from tests.solver.newton.test_newton_commit_point import trajectory as scalar_trajectory
from tests.support import fixtures as testing


@dataclass
class Replay:
    index: int
    acc: np.ndarray
    force: np.ndarray
    numpy_ref: GeneralizedGradient
    reference: GeneralizedGradient


def trajectory(start, budget, monkeypatch):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" ls_iterations="{budget}"/>
      <worldbody><body><joint name="outer" type="slide"/><geom size=".1" mass="1"/>
        <body><joint name="inner" type="slide"/><geom size=".1" mass="2"/></body>
      </body></worldbody>
      <equality><joint joint1="outer" joint2="inner"/><joint joint1="outer"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [1, -2]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, np.float32)
    data = data.replace(efc_D=np.ones_like(data.efc_D))
    start = np.array([start], np.float32)
    direction = np.array([[1, 0]], np.float32)
    ctx = replace(init_context(model, data, start), search=direction)
    trace, alpha, _ = observe((model, data, ctx), monkeypatch)
    steps = [step for _, _, step in trace]
    assert alpha in steps
    if budget:
        steps.append(steps[1] / 2)
    selected = steps.index(alpha)
    acc = start + np.array(steps, np.float32)[:, None] * direction
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    force = (source.efc_aref - acc @ jac.T).astype(np.float32)
    if alpha:
        stale = 0 if selected == len(steps) - 1 else -1
        assert np.any(acc[stale] != acc[selected]) and np.any(force[stale] != force[selected])
    point = newton_commit_point(model, data, start, direction, np.array([alpha], np.float32))
    numpy_ref = newton_generalized_gradient(model, data, *point)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    endpoint = start[0] + alpha * direction[0]
    ma = mass @ endpoint
    constraint = jac.T @ (source.efc_aref - jac @ endpoint)
    reference = GeneralizedGradient(ma, constraint, ma - source.qfrc_smooth - constraint)
    return model, data, Replay(selected, acc, force, numpy_ref, reference)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_committed_gradient(count, level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import newton_committed_gradient as gradient

    model, data, first = trajectory((-2, 1), 1, monkeypatch)
    _, _, last = trajectory((-3, 6), 0, monkeypatch)
    _, _, retain = trajectory((1, -4), 1, monkeypatch)
    assert 0 < first.index < len(first.acc) - 1 and last.index == len(last.acc) - 1 > 0 and retain.index == 0
    np.testing.assert_array_equal(first.reference.grad, [0, 5])
    np.testing.assert_array_equal(last.reference.grad, [0, 19])
    np.testing.assert_array_equal(retain.reference.grad, [0, -9])
    cases = (first, last, retain)
    lanes = np.arange(count) % len(cases)
    capacity = max(len(case.acc) for case in cases)
    kernel = gradient.build(model, (count + 127) // 128, record_count=capacity)

    def bank(field):
        return np.stack([np.pad(getattr(case, field), ((0, capacity - len(case.acc)), (0, 0)),
                                constant_values=17) for case in cases])[lanes]

    inputs = (np.array([case.index for case in cases])[lanes], bank('acc'), np.repeat(data.M, count, axis=0),
              np.repeat(data.qfrc_smooth, count, axis=0), bank('force'), np.repeat(data.efc_J, count, axis=0))
    got = run(kernel, inputs, level, tmp_path)
    expected = {name: np.stack([getattr(case.reference, name) for case in cases])[lanes] for name in kernel.writes}
    np.testing.assert_array_equal(got['grad'], expected['grad'].astype(np.float32), strict=True)
    testing.assert_fields({'qfrc_smooth': got['Ma']}, {'qfrc_smooth': expected['Ma']}, 'acceleration', dtype=np.float32)
    testing.assert_fields({'qfrc_constraint': got['qfrc_constraint']}, {'qfrc_constraint': expected['qfrc_constraint']},
                          'solve_newton@training', dtype=np.float32)
    for name in kernel.writes:
        stacked = np.concatenate([getattr(case.numpy_ref, name) for case in cases])[lanes]
        np.testing.assert_array_equal(got[name], stacked, strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_budget_exit(level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import newton_committed_gradient as gradient

    reject, accept = [scalar_trajectory(budget, False, False, monkeypatch) for budget in (2, 3)]
    final, acc, force, _, _ = accept
    assert reject[0] == 0 and final == len(acc) - 1 == 2
    np.testing.assert_array_equal(reject[1], acc[:2])
    np.testing.assert_array_equal(reject[2], force[:2])
    assert len(set(acc)) == len(set(force)) == len(acc)
    model, data, _ = scalar_problem([.5, .5], [.5, .5], np.float32, iterations=3)
    inputs = ([reject[0], final], [acc, acc], data.M, data.qfrc_smooth, [force, force], data.efc_J)
    got = run(gradient.build(model), inputs, level, tmp_path)
    points = [case[3] for case in (reject, accept)]
    expected = newton_generalized_gradient(model, data, np.concatenate([point.qacc for point in points]),
                                           np.concatenate([point.efc_force for point in points]))
    for name in got:
        np.testing.assert_array_equal(got[name], getattr(expected, name), strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_empty_force_bank(level, tmp_path):
    from neuron_sim.solver.newton import newton_committed_gradient as gradient

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0" ls_iterations="2"/>
      <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = 1
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source] * 2, model, np.float32)
    assert data.efc_force.shape == (2, 0)
    got = run(gradient.build(model), ([0, 1], [[-3, 2]] * 2, data.M, data.qfrc_smooth), level, tmp_path)
    np.testing.assert_array_equal(got['grad'], np.array([[-7], [3]], np.float32), strict=True)
    np.testing.assert_array_equal(got['qfrc_constraint'], np.zeros((2, 1), np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import newton_committed_gradient as gradient
    from tests.support import kernel_contract_checks as _testing

    segment = gradient.BINDING.segment
    assert _testing.check_compiles(segment, 'arm') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'arm', group) > 0
