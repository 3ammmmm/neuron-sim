"""Independent dense end-state equations for transmission PD.

Two independent execution paths for runtime transmission frames.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.transmission_pd import reference as numpy_ref
from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd
from neuron_sim.types import Model, Option
from tests.support import fixtures as testing

LIMIT = 16 * float(np.finfo(np.float32).eps)
CASES = {
    "actuator_moment": (2, 3), "target_length": (3, 2), "target_velocity": (2, 2), "enabled": (3, 2),
    "rank_deficient": (4, 3), "zero_moment": (2, 3), "disabled": (3, 1), "zero_gains": (1, 2),
    "passive": (0, 2), "opposed": (2, 1), "nonfinite": (1, 1),
}


def _inputs(dtype, nu=3, nv=2, nenv=1):
    mass = np.array([[3, 1, -0.5], [1, 2, 0.25], [-0.5, 0.25, 4]], dtype=dtype)
    moment = np.array([[1, -2, 0], [0.5, 1, 2], [-1, 0, 1]], dtype=dtype)
    scale = 1 + np.arange(nenv, dtype=dtype) / 8

    def batch(values):
        return np.tile(np.array(values[:nu], dtype=dtype), (nenv, 1))

    return dict(
        inertia=mass[None, :nv, :nv] * scale[:, None, None],
        actuator_moment=moment[None, :nu, :nv] / scale[:, None, None],
        actuator_length=batch([1, -1, 0.5]), actuator_velocity=batch([-1, 2, 1]),
        target_length=batch([3, -2, -1]), target_velocity=batch([2, -1, 3]),
        kp=batch([8, 4, 5]) * scale[:, None], kd=batch([2, 3, 1]), timestep=scale / 8,
        qfrc_applied=scale[:, None] * np.array([-2, 1, 3][:nv], dtype=dtype),
        force_min=batch([-100, -100, -100]), force_max=batch([100, 100, 100]),
        enabled=np.ones((nenv, nu), dtype=bool),
    )


def _reference(inertia, actuator_moment, actuator_length, actuator_velocity, target_length,
               target_velocity, kp, kd, timestep, qfrc_applied, force_min, force_max, enabled):
    nu, nv = actuator_moment.shape
    identity = np.eye(nu)
    zero = np.zeros_like(identity)
    cross = np.zeros((nu, nv))
    stiffness = np.diag(kp * enabled)
    damping = np.diag(kd * enabled)
    system = np.block([
        [identity, -timestep * identity, zero, cross],
        [zero, identity, zero, -actuator_moment],
        [stiffness, damping, identity, cross],
        [cross.T, cross.T, -timestep * actuator_moment.T, inertia],
    ])
    rhs = np.concatenate([actuator_length, actuator_velocity, stiffness @ target_length + damping @ target_velocity,
                          timestep * qfrc_applied])
    raw = np.linalg.solve(system, rhs)[2 * nu:3 * nu]
    force = np.where(enabled, np.minimum(force_max, np.maximum(force_min, raw)), 0)
    load = force @ actuator_moment
    return raw, force, load, np.linalg.solve(inertia, timestep * (load + qfrc_applied))


def _reference_check(inputs):
    original = {name: value.copy() for name, value in inputs.items()}
    result = transmission_pd.step(**inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, original[name])
    rows = [_reference(**{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs["inertia"]))]
    dtype = inputs["inertia"].dtype
    fields = [("actuation", "actuator_force"), ("actuation", "actuator_force"),
              ("actuation", "qfrc_actuator"), ("integrate_euler", "qvel")]
    for actual, column, (segment, field) in zip(result, zip(*rows, strict=True), fields, strict=True):
        assert actual.dtype == dtype
        testing.assert_fields({field: actual}, {field: np.stack(column)}, segment, dtype=dtype)
    _, _, load, delta = result
    momentum = (inputs["inertia"] @ delta[..., None])[..., 0]
    impulse = inputs["timestep"][:, None] * (load + inputs["qfrc_applied"])
    testing.assert_fields({"solve_m_residual": momentum}, {"solve_m_residual": impulse}, "solve_m", dtype=dtype)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nu,nv", [(1, 3), (2, 3), (3, 2), (3, 1), (2, 2), (0, 2)])
def test_transmission_shapes(dtype, nu, nv):
    _reference_check(_inputs(dtype, nu, nv))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("maximum", [1, 5])
def test_opposed_shared_drives(dtype, maximum):
    raw, force, load, delta = transmission_pd.step(
        np.ones((1, 1, 1), dtype=dtype), [[[1], [-1]]], 0, 0, 0, [4, 0], 0, [1, 2], 1,
        force_max=[maximum, 5],
    )
    np.testing.assert_array_equal(raw, [[3, 2]])
    np.testing.assert_array_equal(force, [[min(maximum, 3), 2]])
    expected = [[-1 if maximum == 1 else 1]]
    np.testing.assert_array_equal(load, expected)
    np.testing.assert_array_equal(delta, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kp,kd", [(0, 0), (4, 0), (0, 3)])
def test_gain_modes(dtype, kp, kd):
    inputs = _inputs(dtype)
    inputs["kp"].fill(kp)
    inputs["kd"].fill(kd)
    raw, _, load, _ = _reference_check(inputs)
    if not kp and not kd:
        np.testing.assert_array_equal(raw, 0)
        np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_moment_keeps_local_force(dtype):
    inputs = _inputs(dtype)
    inputs["actuator_moment"].fill(0)
    raw, _, load, _ = _reference_check(inputs)
    assert np.all(raw != 0)
    np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("disabled", [[1], [0, 1, 2]])
def test_disabled_excluded_before_feedback_and_after_limits(dtype, disabled):
    inputs = _inputs(dtype)
    inputs["enabled"][:, disabled] = False
    inputs["force_min"][:, disabled] = 2
    raw, force, _, delta = _reference_check(inputs)
    np.testing.assert_array_equal(raw[:, disabled], 0)
    np.testing.assert_array_equal(force[:, disabled], 0)
    assert np.any(delta != 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mixed_batch_limits(dtype):
    inputs = _inputs(dtype, nenv=7)
    inputs["enabled"][::2, 2] = False
    inputs["force_max"][1::2, 0] = 1
    inputs["force_min"][::2, 1] = -1
    raw, force, _, _ = _reference_check(inputs)
    assert np.all(raw[1::2, 0] > force[1::2, 0])
    assert np.all(raw[::2, 1] < force[::2, 1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rank_deficient_duplicate_rows(dtype):
    inputs = _inputs(dtype, 3, 3)
    inputs["actuator_moment"][:, 1:] = inputs["actuator_moment"][:, :1]
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("field,value", [("inertia", 0), ("timestep", 0), ("kp", -1), ("kd", -1), ("force_min", 101)])
def test_invalid_environment(dtype, field, value):
    inputs = _inputs(dtype, nenv=2)
    inputs[field][-1] = value
    with pytest.raises(ValueError):
        transmission_pd.step(**inputs)


def _frames(case, nenv):
    nu, nv = CASES[case]
    rng = np.random.default_rng(1230 + nenv)

    def sample(*shape):
        return rng.uniform(-1, 1, (nenv, *shape)).astype(np.float32)

    basis = sample(nv, nv)
    inertia = basis @ basis.swapaxes(1, 2) + 2 * np.eye(nv, dtype=np.float32)
    moment = sample(nu, nv)
    inputs = dict(inertia=inertia, actuator_moment=moment, actuator_length=sample(nu),
                  actuator_velocity=sample(nu), target_length=sample(nu), target_velocity=sample(nu),
                  kp=1 + sample(nu), kd=1 + sample(nu), timestep=(2 + sample()) / 8,
                  force_min=-0.5, force_max=0.75, enabled=sample(nu) > -0.5, qfrc_applied=sample(nv))
    if case == "opposed":
        inertia.fill(1)
        moment[:] = [[1], [-1]]
        inputs.update(actuator_velocity=0, target_velocity=[4, 0], kp=0, kd=[1, 2], timestep=1,
                      enabled=True, force_min=-np.inf, force_max=[1, 5], qfrc_applied=0)
    elif case == "rank_deficient":
        moment[:, 1:] = -moment[:, :1]
        inputs.update(enabled=True, force_min=-np.inf, force_max=np.inf)
    elif case == "zero_moment":
        moment.fill(0)
        inputs.update(qfrc_applied=0, enabled=True, kd=0)
    elif case == "disabled":
        inputs.update(enabled=False, force_min=2, force_max=3)
    elif case == "zero_gains":
        inputs.update(kp=0, kd=0, enabled=True, qfrc_applied=0)
    elif case == "nonfinite":
        inputs.update(enabled=True, kd=1)
        inputs["qfrc_applied"][-1] = np.nan
        if nenv > 1:
            inputs["qfrc_applied"][1:3, 0] = [np.inf, -np.inf]
    elif case in inputs:
        inputs["enabled"][-1] = True
        inputs.update(force_min=-np.inf, force_max=np.inf)
        if case == "enabled":
            inputs.update(force_min=1, force_max=2)
        yield inputs
        changed = inputs[case].copy()
        if case == "enabled":
            changed[-1, 0] = False
        else:
            changed[-1, 0] += 1
        inputs = {**inputs, case: changed}
    yield inputs


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = {name: [] for name in kernel.output_names}
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        start = batch * 128
        count = min(128, data.nenv - start)
        for name, arg in zip(kernel.input_names, args, strict=True):
            source = getattr(data, name)
            actual = arg.reshape(128, *source.shape[1:])
            np.testing.assert_array_equal(actual[:count], source[start:start + count])
            if count < 128:
                np.testing.assert_array_equal(actual[count:], np.broadcast_to(source[0], actual[count:].shape))
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            assert tile.shape == (128, 1, getattr(data, name).shape[1], 1)
            chunks[name].append(tile[:count, 0, :, 0])
    return tuple(np.concatenate(chunks[name]) if name in chunks else np.empty((data.nenv, 0), np.float32)
                 for name in kernel.writes)


def _check(actual, inputs, label, records):
    from neuron_sim.actuation.pd.transmission_pd import kernel as pd

    expected = numpy_ref.step(**inputs)
    for name, got, ref in zip(pd.BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], ref[~finite], strict=True)
        exact = ref == 0
        if name == "actuator_force":
            exact |= (ref == inputs["force_min"]) | (ref == inputs["force_max"])
        np.testing.assert_array_equal(got[exact], ref[exact], strict=True)
        if not finite.any():
            continue
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = abs(got[finite] - target) / (abs(target) + 1)
        env, index = np.unravel_index(ratio.argmax(), ref.shape)
        summary = (f"{label} {name} env={env} index={index} ratio={ratio.max():.10g} "
                   f"bound_fraction={ratio.max()/LIMIT:.8g}")
        records.append((ratio.max(), summary))
        assert ratio.max() <= LIMIT, summary


@pytest.fixture(scope="module")
def records(request):
    results = {"level1": [], "level2": []}
    yield results
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    for level, entries in results.items():
        if entries and reporter:
            reporter.write_line(f"\n{level} max: {max(entries)[1]}")


@pytest.mark.parametrize("level", [pytest.param("level1", marks=pytest.mark.simulator),
                                   pytest.param("level2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("case", CASES)
def test_frames(level, nenv, case, tmp_path, records):
    from neuron_sim.actuation.pd.transmission_pd import kernel as pd
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    nu, nv = CASES[case]
    model = Model(Option(), {"nu": nu, "nv": nv}, {}, {}, np.float32)
    kernel = pd.build(model)
    assert kernel is pd.build(model) and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    previous = None
    for frame, inputs in enumerate(_frames(case, nenv)):
        data = pd.bind(**inputs)
        if level == "level1":
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, "transmission_pd")
            assert info["executed"] == "simulator"
            assert info["instructions"]["DMA"] == kernel.instructions["DMA"] * ((nenv + 127) // 128)
            actual = tuple(getattr(result, name) for name in kernel.writes)
        else:
            actual = _compiled(kernel, data, tmp_path / str(frame))
        _check(actual, inputs, f"{case} nenv={nenv} frame={frame}", records[level])
        if case == "opposed":
            for got, expected in zip(actual, ([3, 2], [1, 2], [-1], [-1]), strict=True):
                np.testing.assert_array_equal(got, np.broadcast_to(expected, got.shape))
        if previous is not None:
            for before, after in zip(previous, actual, strict=True):
                np.testing.assert_array_equal(before[:-1], after[:-1], strict=True)
            assert np.any(previous[0][-1] != actual[0][-1])
        previous = actual
