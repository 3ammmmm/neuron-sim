"""Launcher contract tests with synthetic segments, not physics or NKI."""

import sys
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import ops, runtime
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.types import Binding, Model, Option, make_data_class

State = make_data_class(("qpos", "qacc", "qacc_smooth", "qfrc_constraint", "time"))


@pytest.fixture(autouse=True)
def reset_recorder():
    launcher.set_recorder(None)
    yield
    launcher.set_recorder(None)


@pytest.fixture
def model():
    return Model(Option(), {"nv": 1, "nu": 0, "ntendon": 0, "nsensor": 0,
                            "npair": 0, "ngeom": 0, "neq": 0, "njnt": 0,
                            "ncam": 0, "nlight": 0},
                 {"dof_frictionloss": np.zeros(1), "body_mass": np.ones(1)}, {}, np.float64)


def state(dtype=np.float64, nenv=3):
    return State(nenv, dtype, np.zeros((nenv, 1), dtype), np.full((nenv, 1), -1, dtype),
                 np.full((nenv, 1), 2, dtype), np.ones((nenv, 1), dtype), np.zeros(nenv, dtype))


def install(monkeypatch, name, run, calls=(), role="reference"):
    module = ModuleType(ops.label(name, role))
    module.run = run
    module.BINDING = Binding(name, (), (), calls=calls)
    monkeypatch.setitem(registry._PROVIDED, (role, name), module)
    return module


def install_adapter(monkeypatch, adapter):
    """Make the launcher's import of the simulator adapter return ``adapter``."""
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(runtime, "conv", adapter, raising=False)


def install_plan(monkeypatch, model, events):
    schedule = plan.build_plan(model)
    for step in schedule.steps:
        if step.kind != "segment":
            continue

        def run(m, d, name=step.name):
            events.append(name)
            if name.startswith("integrate_"):
                np.testing.assert_array_equal(d.qacc, d.qacc_smooth)
                np.testing.assert_array_equal(d.qfrc_constraint, 0)
                return d.replace(time=d.time + 1, qpos=d.qpos + d.qacc)
            return d

        install(monkeypatch, step.name, run)
    return schedule


def test_segment_uses_returned_data(monkeypatch, model):
    data = state()
    expected = data.replace(qpos=data.qpos + 5)
    install(monkeypatch, "kinematics", lambda m, d: expected)
    assert launcher.run_segment(model, data, "kinematics", device="reference") is expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reference_cast_is_cached(monkeypatch, model, dtype):
    seen = []

    def run(m, d):
        seen.append(m)
        assert m.dtype == d.dtype
        assert m.body_mass.dtype == d.dtype
        assert m.opt.gravity.dtype == d.dtype
        return d

    install(monkeypatch, "kinematics", run)
    for _ in range(2):
        launcher.run_segment(model, state(dtype), "kinematics", device="reference")
    assert seen[0] is seen[1] is model.cast(dtype)
    assert model.dtype == np.float64


@pytest.mark.parametrize("nstep", [0, 1, 3])
def test_real_plan_order_and_integration(monkeypatch, model, nstep):
    events = []
    schedule = install_plan(monkeypatch, model, events)
    data = state()
    result = launcher.run_plan(model, data, device="reference", nstep=nstep)
    expected = [step.name for step in schedule.steps
                if step.kind == "segment" and (nstep or step.stage != "integrate")]
    assert events == expected * max(1, nstep)
    np.testing.assert_array_equal(result.time, nstep)
    np.testing.assert_array_equal(result.qpos, 2 * nstep)
    np.testing.assert_array_equal(result.qacc, data.qacc_smooth)
    np.testing.assert_array_equal(result.qfrc_constraint, 0)
    assert not np.shares_memory(result.qacc, result.qacc_smooth)
    np.testing.assert_array_equal(data.qacc, -1)
    np.testing.assert_array_equal(data.qfrc_constraint, 1)


def test_default_nstep_is_one(monkeypatch, model):
    events = []
    install_plan(monkeypatch, model, events)
    result = launcher.run_plan(model, state(), device="reference")
    np.testing.assert_array_equal(result.time, 1)


def test_forward_and_step_share_plan_not_state(monkeypatch, model):
    events = []
    schedule = install_plan(monkeypatch, model, events)
    builds = []
    build = plan.build_plan

    def counted(model):
        builds.append(model)
        return build(model)

    monkeypatch.setattr(plan, 'build_plan', counted)
    data = launcher.run_plan(model, state(), device='reference', nstep=0)
    result = launcher.run_plan(model, data, device='reference', nstep=2)
    assert builds == [model]
    expected = plan.forward_steps(schedule) + schedule.steps * 2
    assert events == [step.name for step in expected if step.kind == 'segment']
    np.testing.assert_array_equal(data.time, 0)
    np.testing.assert_array_equal(result.time, 2)


def test_missing_segment_is_not_implemented(model):
    with pytest.raises(launcher.MissingSegment, match="absent_segment.*missing reference implementation") as caught:
        launcher.run_segment(model, state(), "absent_segment", device="reference")
    assert isinstance(caught.value, NotImplementedError)
    assert launcher.last_run() is None


def test_missing_segment_has_plan_step(monkeypatch, model):
    monkeypatch.setitem(registry._PROVIDED, ("reference", "com_pos"), None)
    install(monkeypatch, "kinematics", lambda m, d: d)
    with pytest.raises(launcher.MissingSegment,
                       match=r"step 2 .*position/com_pos.*com_pos.*missing reference implementation"):
        launcher.run_plan(model, state(), device="reference")
    assert launcher.last_run() is None


def test_dependency_import_error_is_not_missing_segment(monkeypatch, model):
    def broken_locate(name, role):
        raise ModuleNotFoundError("No module named 'required_dependency'", name="required_dependency")

    monkeypatch.setattr(ops, "locate", broken_locate)
    with pytest.raises(ModuleNotFoundError, match="required_dependency"):
        launcher.run_segment(model, state(), "kinematics", device="reference")


def test_forward_binding_gets_device_preserving_callback(monkeypatch, model):
    events = []
    install_plan(monkeypatch, model, events)

    def integrate(m, d, *, forward):
        assert callable(forward)
        for _ in range(3):
            d = forward(m, d)
        return d

    install(monkeypatch, "integrate_rk4", integrate, calls=("forward",))
    launcher.run_segment(model, state(np.float32), "integrate_rk4", device="reference")
    expected = [step.name for step in plan.forward_steps(plan.build_plan(model)) if step.kind == "segment"]
    assert events == expected * 3
    assert launcher.last_run()["segment"] == "integrate_rk4"


@pytest.mark.simulator
def test_sim_missing_adapter_is_explicit(monkeypatch, model):
    monkeypatch.setitem(registry._PROVIDED, ("kernel", "kinematics"), None)
    with pytest.raises(launcher.MissingSegment, match=r"kinematics.*the simulator step requires kinematics\.kernel"):
        launcher.run_segment(model, state(), "kinematics", device="sim")


def test_sim_only_calls_adapter_and_preserves_info(monkeypatch, model):
    data = state(np.float32)
    result = data.replace(qpos=data.qpos + 7)
    calls = []
    info = {"kernel": ops.label("kinematics", "kernel"), "instructions": {"vector": 12},
            "sbuf_peak": 256, "bytes_in": 24, "bytes_out": 24, "extra": {"trace": [3]}}
    adapter = ModuleType("neuron_sim.runtime.conv")

    def run_segment(m, d, segment):
        calls.append((m, d, segment))
        return result, info

    adapter.run_segment = run_segment
    install_adapter(monkeypatch, adapter)
    recorder = Recorder()
    launcher.set_recorder(recorder)
    assert launcher.run_segment(model, data, "kinematics", device="sim") is result
    assert len(calls) == 1
    assert calls[0][0] is model and calls[0][1] is data and calls[0][2] == "kinematics"
    record = launcher.last_run()
    assert record["execution"] == "simulator" and record["device"] == "sim"
    for name, value in info.items():
        assert record[name] == value
    report = recorder.report()
    assert report["devices"]["sim"]["instructions"] == {"vector": 12}
    assert report["devices"]["sim"]["sbuf_peak"] == 256


def test_sim_missing_nki_is_clear(monkeypatch, model):
    monkeypatch.setitem(sys.modules, "nki", None)
    monkeypatch.delitem(sys.modules, "neuron_sim.runtime.conv", raising=False)
    monkeypatch.delattr(runtime, "conv", raising=False)
    with pytest.raises(ops.ToolchainMissing, match=r'device="simulator" runs .kinematics.*pip install "\.\[simulator\]"'):
        launcher.run_segment(model, state(), "kinematics", device="sim")


def test_sim_plan_dispatches_every_segment_to_adapter(monkeypatch, model):
    calls = []
    adapter = ModuleType("neuron_sim.runtime.conv")

    def run_segment(m, d, segment):
        assert m is model
        calls.append(segment)
        if segment == "check_state":
            np.testing.assert_array_equal(d.qacc, d.qacc_smooth)
            np.testing.assert_array_equal(d.qfrc_constraint, 0)
        if segment.startswith("integrate_"):
            d = d.replace(time=d.time + 1)
        return d, {"kernel": ops.label(segment, "kernel"), "trace": len(calls)}

    adapter.run_segment = run_segment
    install_adapter(monkeypatch, adapter)
    result = launcher.run_plan(model, state(), device="sim", nstep=3)
    expected = [step.name for step in plan.build_plan(model).steps if step.kind == "segment"]
    assert calls == expected * 3
    np.testing.assert_array_equal(result.time, 3)
    record = launcher.last_run()
    assert record["execution"] == "simulator"
    segments = [step for step in record["steps"] if step["kernel"] is not None]
    assert [step["trace"] for step in segments] == list(range(1, len(calls) + 1))
    assert all(step["execution"] == "simulator" for step in segments)


@pytest.mark.parametrize("operation", ["segment", "plan"])
def test_trn_requires_float32(model, operation):
    with pytest.raises(TypeError, match="float32"):
        if operation == "segment":
            launcher.run_segment(model, state(), "kinematics", device="trn")
        else:
            launcher.run_plan(model, state(), device="trn")


def test_unknown_device_is_rejected(model):
    with pytest.raises(ValueError, match="Unknown device"):
        launcher.run_segment(model, state(), "kinematics", device="gpu")


@pytest.mark.parametrize("nstep,error", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_nstep(model, nstep, error):
    with pytest.raises(error, match="nstep"):
        launcher.run_plan(model, state(), device="reference", nstep=nstep)


def test_last_run_and_recorder_cover_all_plan_steps(monkeypatch, model):
    events = []
    schedule = install_plan(monkeypatch, model, events)
    recorder = Recorder()
    launcher.set_recorder(recorder)
    launcher.run_plan(model, state(), device="reference", nstep=3)
    record = launcher.last_run()
    assert record["segment"] == "plan" and record["nstep"] == 3
    assert record["device"] == "reference" and record["execution"] == "reference"
    assert [step["segment"] for step in record["steps"]] == [step.name for step in schedule.steps] * 3
    for step, expected in zip(record["steps"], schedule.steps, strict=False):
        assert step["kernel"] == (ops.label(expected.name, "reference") if expected.kind == "segment" else None)
    report = recorder.report()
    assert report["total_segments"] == len(schedule.steps) * 3
    assert report["totals"]["seconds"] >= 0
    for entry in report["segments"].values():
        assert entry["calls"] == 3
    record["steps"].clear()
    assert launcher.last_run()["steps"]
    launcher.set_recorder(None)
    launcher.run_segment(model, state(), "kinematics", device="reference")
    assert recorder.report() == report


def test_last_record_is_the_record_itself(monkeypatch, model):
    """last_record gives the record as it is; last_run gives a copy; a later dispatch binds a new record."""
    install_plan(monkeypatch, model, [])
    launcher.run_plan(model, state(), device="reference", nstep=2)
    record = launcher.last_record()
    assert record is launcher.last_record()
    assert record == launcher.last_run()
    assert record is not launcher.last_run()
    assert record["segment"] == "plan" and record["nstep"] == 2
    launcher.run_plan(model, state(), device="reference", nstep=1)
    assert launcher.last_record() is not record
    assert launcher.last_record()["nstep"] == 1
    assert record["nstep"] == 2 and len(record["steps"]) == 2 * len(launcher.last_record()["steps"])
    launcher.run_segment(model, state(), "kinematics", device="reference")
    assert launcher.last_record()["segment"] == "kinematics"
    assert record["segment"] == "plan"


@pytest.mark.parametrize("nenv", [0, 1, 129])
def test_environment_axis_and_float32(monkeypatch, model, nenv):
    install_plan(monkeypatch, model, [])
    result = launcher.run_plan(model, state(np.float32, nenv), device="reference", nstep=np.int64(3))
    assert result.qacc.shape == (nenv, 1)
    assert result.dtype == np.float32
    assert result.qacc.dtype == np.float32
    np.testing.assert_array_equal(result.qpos, np.full((nenv, 1), 6, np.float32))


def test_runtime_failure_does_not_leave_success_record(monkeypatch, model):
    install_plan(monkeypatch, model, [])

    def fail(m, d):
        raise ArithmeticError("segment failed")

    install(monkeypatch, "com_pos", fail)
    with pytest.raises(ArithmeticError, match="segment failed"):
        launcher.run_plan(model, state(), device="reference")
    assert launcher.last_run() is None
    assert launcher.last_record() is None


def test_failed_forward_caller_clears_nested_record(monkeypatch, model):
    install_plan(monkeypatch, model, [])

    def fail_after_forward(m, d, *, forward):
        forward(m, d)
        raise ArithmeticError("failed after forward")

    install(monkeypatch, "integrate_rk4", fail_after_forward, calls=("forward",))
    with pytest.raises(ArithmeticError, match="failed after forward"):
        launcher.run_segment(model, state(), "integrate_rk4", device="reference")
    assert launcher.last_run() is None
