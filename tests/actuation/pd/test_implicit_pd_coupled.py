"""Independent end-state equations for coupled implicit PD, then the kernel against the reference.

The kernel tests run runtime batches with shared numerical checks on the NKI simulator, and compile and execute
every physical batch in the trn2 compiler simulator.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled
from neuron_sim.actuation.pd import implicit_pd_scalar
from neuron_sim.actuation.pd.implicit_pd_coupled import reference as numpy_ref
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


def _inputs(dtype, nv=2, nenv=1):
    mass = np.array([[3, 1, -0.5], [1, 2, 0.25], [-0.5, 0.25, 4]], dtype=dtype)
    scale = np.arange(1, nenv + 1, dtype=dtype)[:, None]

    def batch(values):
        return np.tile(np.array(values[:nv], dtype=dtype), (nenv, 1))

    return dict(
        inertia=mass[None, :nv, :nv] * scale[:, :, None],
        qpos=batch([1, -1, 0.5]), qvel=batch([-1, 2, 1]),
        target_qpos=batch([3, -2, -1]), target_qvel=batch([2, -1, 3]),
        kp=batch([8, 4, 5]) * scale, kd=batch([2, 3, 1]),
        qfrc_applied=batch([-2, 1, 3]) * scale, timestep=scale[:, 0] / 8,
        force_min=batch([-100, -100, -100]), force_max=batch([100, 100, 100]),
        enabled=np.ones((nenv, nv), dtype=bool),
    )


def _reference(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               force_min, force_max, enabled):
    identity = np.eye(qpos.size)
    zero = np.zeros_like(identity)
    stiffness = np.diag(kp * enabled)
    damping = np.diag(kd * enabled)
    system = np.block([
        [identity, -timestep * identity, zero],
        [zero, inertia, -timestep * identity],
        [stiffness, damping, identity],
    ])
    rhs = np.concatenate([qpos, inertia @ qvel + timestep * qfrc_applied,
                          stiffness @ target_qpos + damping @ target_qvel])
    raw = np.linalg.solve(system, rhs)[-qpos.size:]
    force = np.where(enabled, np.minimum(force_max, np.maximum(force_min, raw)), 0)
    return raw, force, np.linalg.solve(inertia, qfrc_applied + force)


def _expected(inputs):
    rows = [_reference(**{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs["inertia"]))]
    return np.stack(rows, axis=1)


def _check(inputs, expected=None):
    original = {key: value.copy() for key, value in inputs.items()}
    result = implicit_pd_coupled.step(**inputs)
    for key in inputs:
        np.testing.assert_array_equal(inputs[key], original[key])
    if expected is None:
        expected = _expected(inputs)
    fields = [("actuation", "actuator_force"), ("actuation", "actuator_force"), ("solve_m", "qacc_smooth")]
    for actual, reference, (segment, field) in zip(result, expected, fields, strict=True):
        testing.assert_fields({field: actual}, {field: reference}, segment, dtype=inputs["inertia"].dtype)
    _, submitted, qacc = result
    balance = (inputs["inertia"] @ qacc[..., None])[..., 0]
    testing.assert_fields({"solve_m_residual": balance}, {"solve_m_residual": submitted + inputs["qfrc_applied"]},
                          "solve_m", dtype=qacc.dtype)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nv", [2, 3])
def test_coupling(dtype, nv):
    inputs = _inputs(dtype, nv)
    raw, _, qacc = _check(inputs)
    diagonal = inputs["inertia"] * np.eye(nv, dtype=dtype)
    independent = _expected(dict(inputs, inertia=diagonal))
    assert raw[0, 0] < independent[0, 0, 0]
    assert qacc[0, 0] > independent[2, 0, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagonal_scalar_limit(dtype):
    inputs = _inputs(dtype, 3, 3)
    inputs["inertia"] *= np.eye(3, dtype=dtype)
    raw, submitted, qacc = _check(inputs)
    np.testing.assert_array_equal(raw, submitted)
    timestep = inputs["timestep"][:, None]
    pos, vel, force = implicit_pd_scalar.step(
        inputs["inertia"].diagonal(axis1=1, axis2=2), inputs["qpos"], inputs["qvel"],
        inputs["target_qpos"], inputs["target_qvel"], inputs["kp"], inputs["kd"], inputs["qfrc_applied"], timestep,
    )
    next_vel = inputs["qvel"] + timestep * qacc
    testing.assert_fields({"actuator_force": raw}, {"actuator_force": force}, "actuation", dtype=dtype)
    testing.assert_fields({"qpos": inputs["qpos"] + timestep * next_vel, "qvel": next_vel},
                          {"qpos": pos, "qvel": vel}, "integrate_euler", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1])
def test_single_limit_changes_both_accelerations(dtype, axis):
    inputs = _inputs(dtype)
    unlimited = _expected(inputs)
    inputs["force_max"][0, 0] = 1 if axis == 0 else 100
    inputs["force_min"][0, 1] = -2 if axis == 1 else -100
    raw, submitted, qacc = _check(inputs)
    assert submitted[0, axis] == (1, -2)[axis]
    assert submitted[0, 1 - axis] == raw[0, 1 - axis]
    assert np.all(np.abs(qacc - unlimited[2]) > 1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_disabled_axis_moves_from_coupling_alone(dtype):
    inputs = _inputs(dtype)
    inputs["qfrc_applied"].fill(0)
    inputs["enabled"][0, 1] = False
    inputs["force_min"][0, 1] = 3
    raw, submitted, qacc = _check(inputs)
    assert raw[0, 1] == submitted[0, 1] == 0
    assert qacc[0, 1] < 0 < qacc[0, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_disabled_with_load(dtype):
    inputs = _inputs(dtype, 3)
    inputs["enabled"].fill(False)
    raw, submitted, qacc = _check(inputs)
    np.testing.assert_array_equal(raw, 0)
    np.testing.assert_array_equal(submitted, 0)
    assert np.all(qacc != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_velocity_only(dtype):
    inputs = _inputs(dtype, 3)
    inputs["kp"].fill(0)
    inputs["qvel"].fill(0)
    inputs["qfrc_applied"].fill(0)
    raw, _, _ = _check(inputs)
    assert np.all(raw != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_two_steps_mixed_batch(dtype):
    inputs = _inputs(dtype, 3, 7)
    inputs["enabled"][::2, 1] = False
    inputs["force_max"][1::2, 0] = 2
    reference = {name: value.astype(np.float64) for name, value in inputs.items()}
    for _ in range(2):
        expected = _expected(reference)
        _, _, qacc = _check(inputs, expected)
        for state, acceleration in ((inputs, qacc), (reference, expected[2])):
            timestep = state["timestep"][:, None]
            state["qvel"] += timestep * acceleration
            state["qpos"] += timestep * state["qvel"]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("field,value", [("inertia", 0), ("kp", -1), ("kd", -1), ("timestep", 0), ("force_min", 101)])
def test_invalid_environment(dtype, field, value):
    inputs = _inputs(dtype, nenv=2)
    inputs[field][-1] = value
    with pytest.raises(ValueError):
        implicit_pd_coupled.step(**inputs)


def inputs(nv, nenv):
    mass = np.array([[3, 1, -.5], [1, 2, .25], [-.5, .25, 4]], np.float32)[:nv, :nv]
    index = np.arange(nenv)
    scale = 1 + index.astype(np.float32) / 256

    def axes(*values):
        return np.tile(np.array(values[:nv], np.float32), (nenv, 1))

    state = dict(inertia=mass * scale[:, None, None], qpos=axes(1, -1, .5), qvel=axes(-1, 2, 1),
                 target_qpos=axes(3, -2, -1), target_qvel=axes(2, -1, 3), kp=axes(8, 4, 5) * scale[:, None],
                 kd=axes(2, 3, 1), qfrc_applied=axes(-2, 1, 3), timestep=scale / 8,
                 force_min=np.full((nenv, nv), -np.inf, np.float32), force_max=np.full((nenv, nv), np.inf, np.float32),
                 enabled=np.ones((nenv, nv), bool))
    group = index % 7
    state['force_max'][group == 1, 0] = 1
    state['force_min'][group == 2, 1] = -2
    state['enabled'][group == 3, 1] = False
    state['force_min'][group == 3, 1] = 3
    state['qfrc_applied'][group == 3] = 0
    state['kp'][group >= 4] = 0
    state['kd'][group == 4] = 0
    state['force_min'][group == 4, 0] = 0
    state['force_max'][group == 4, 1] = 0
    state['enabled'][group == 6] = False
    state['qfrc_applied'][group == 6] = 0
    return state


def advance(state, acceleration):
    dt = state['timestep'][:, None]
    state['qvel'] += dt * acceleration
    state['qpos'] += dt * state['qvel']
    state['inertia'] *= 1.125
    state['timestep'] *= .5
    state['target_qpos'][:, 0] += .5
    state['target_qvel'][:, 1] -= .25
    state['kd'] *= 1.25
    state['kp'] *= .875
    state['qfrc_applied'] *= .5
    state['force_max'][1::7, 0] = 2
    state['enabled'][5::7, 0] = False


def check(state, outputs):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd

    raw, force, acc, branch, failed = outputs
    with np.errstate(invalid='ignore'):
        expected = numpy_ref.step(**state)
    np.testing.assert_array_equal(failed, False)
    enabled = state['enabled']
    upper = enabled & (expected[0] > state['force_max'])
    lower = enabled & (expected[0] < state['force_min'])
    np.testing.assert_array_equal(branch, upper.astype(np.int32) - lower)
    np.testing.assert_array_equal(force[upper], state['force_max'][upper])
    np.testing.assert_array_equal(force[lower], state['force_min'][lower])
    free = enabled & ~upper & ~lower
    np.testing.assert_array_equal(force[free], raw[free])
    for name, actual, reference in zip(pd.BINDING.writes[:3], (raw, force, acc), expected, strict=True):
        assert actual.dtype == reference.dtype == np.float32 and actual.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        np.testing.assert_array_equal(actual[reference == 0], 0)
        ratio = np.zeros(reference.shape, np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - target) / (abs(target) + 1)
        env, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, env, axis, ratio.max())
    if len(acc) >= 7:
        assert branch[1, 0] == 1 and branch[2, 1] == -1
        for env in (1, 2):
            unlimited = np.linalg.solve(state['inertia'][env], raw[env] + state['qfrc_applied'][env])
            assert np.all(abs(acc[env] - unlimited) > .01)
        assert raw[3, 1] == force[3, 1] == 0 and acc[3, 1] < 0
        np.testing.assert_array_equal(raw[4], 0)
        np.testing.assert_array_equal(acc[6], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nv', [2, 3])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(nv, nenv):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import kernel_contract_checks as _testing

    state = inputs(nv, nenv)
    for frame in range(2):
        with _testing.simulator_only():
            if frame == 0:
                kernel = pd.build(nv=nv)
            result = kernel.simulate(pd.bind(**state))
        check(state, tuple(getattr(result, name) for name in kernel.writes))
        advance(state, result.qacc)


@pytest.mark.simulator
@pytest.mark.parametrize('nv', [2, 3])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_padding(nv, nenv):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        kernel = pd.build(nv=nv)
        args = list(kernel.batches(pd.bind(**inputs(nv, nenv))))[-1]
        valid = nenv % 128
        original = kernel.simulate_batch(*args)
        args[1][valid:] = np.nan
        args[0][valid:] = 0
        changed = kernel.simulate_batch(*args)
    for before, after in zip(original, changed, strict=True):
        np.testing.assert_array_equal(before[:valid], after[:valid])
    np.testing.assert_array_equal(changed[-1][valid:], 1)


@pytest.mark.simulator
def test_broadcast_and_invalid_inertia():
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import kernel_contract_checks as _testing

    args = (np.eye(2, dtype=np.float32)[None], 0, 0, [2, -2], 0, 1, 0, 0, 1)
    with _testing.simulator_only():
        actual = pd.step(*args)
    np.testing.assert_array_equal(actual, [[[1, -1]]] * 3)
    args[0][0, 1, 1] = 0
    with pytest.raises(ValueError, match='positive definite'):
        pd.step(*args)


def bad_inertia(nv):
    state = inputs(nv, 129)
    state['inertia'][[8, 128]] = np.eye(nv, dtype=np.float32)
    state['inertia'][8, -1, -1] = 0
    state['inertia'][128, 0, 0] = -1
    return state


def check_failure(state, outputs):
    invalid = np.isin(np.arange(129), [8, 128])
    np.testing.assert_array_equal(outputs[-1].reshape(-1), invalid)
    check({name: value[~invalid] for name, value in state.items()}, tuple(value[~invalid] for value in outputs))


@pytest.mark.simulator
@pytest.mark.parametrize('nv', [2, 3])
def test_failures(nv):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import kernel_contract_checks as _testing

    state = bad_inertia(nv)
    with _testing.simulator_only():
        result = pd.build(nv=nv).simulate(pd.bind(**state))
    check_failure(state, tuple(getattr(result, name) for name in pd.BINDING.writes))


@pytest.mark.simulator
@pytest.mark.parametrize('nv', [2, 3])
def test_nonfinite(nv):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import kernel_contract_checks as _testing

    state = inputs(nv, 129)
    state['qpos'][[7, 128], 0] = [np.nan, np.inf]
    with _testing.simulator_only(), np.errstate(invalid='ignore'):
        result = pd.build(nv=nv).simulate(pd.bind(**state))
    check(state, tuple(getattr(result, name) for name in pd.BINDING.writes))


def compiled(kernel, state, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd
    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    assert os.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] == 'trn2'
    assert os.environ['NEURON_LOGICAL_NC_CONFIG'] == '1'
    batches = []
    for index, args in enumerate(kernel.batches(pd.bind(**state))):
        path = folder / str(index)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert outputs[3].dtype == outputs[4].dtype == np.int32
        batches.append(outputs)
    nenv, nv = state['qpos'].shape
    assert len(batches) == (nenv + 127) // 128
    return tuple(np.concatenate(parts).reshape(-1, nv if index < 4 else 1)[:nenv]
                 for index, parts in enumerate(zip(*batches, strict=True)))


@pytest.mark.compiled
@pytest.mark.parametrize('nv', [2, 3])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_frames(nv, nenv, tmp_path):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd

    kernel = pd.build(nv=nv)
    state = inputs(nv, nenv)
    for frame in range(2):
        outputs = compiled(kernel, state, tmp_path / str(frame))
        check(state, outputs)
        advance(state, outputs[2])


@pytest.mark.compiled
@pytest.mark.parametrize('nv', [2, 3])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_nonfinite(nv, nenv, tmp_path):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd

    state = inputs(nv, nenv)
    state['qpos'][0, 0] = np.nan
    if nenv > 1:
        state['qpos'][5, 1] = np.inf
    if nenv > 128:
        state['qpos'][128, 0] = np.inf
    check(state, compiled(pd.build(nv=nv), state, tmp_path))


@pytest.mark.compiled
@pytest.mark.parametrize('nv', [2, 3])
def test_compiled_failures(nv, tmp_path):
    from neuron_sim.actuation.pd.implicit_pd_coupled import kernel as pd

    state = bad_inertia(nv)
    check_failure(state, compiled(pd.build(nv=nv), state, tmp_path))
