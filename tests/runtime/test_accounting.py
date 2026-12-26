"""Accounting checks use hand-counted launches, not measured physics timings."""

import json

import numpy as np
import pytest

from neuron_sim.runtime.accounting import Recorder


def test_empty_report():
    report = Recorder().report()
    assert report["segments"] == {}
    assert report["devices"] == {}
    assert report["totals"] == {
        "calls": 0,
        "seconds": 0.0,
        "instructions": {},
        "instruction_calls": 0,
        "sbuf_peak": None,
        "bytes_in": 0,
        "bytes_out": 0,
    }
    assert (report["total_segments"], report["device_segments"], report["host_segments"]) == (0, 0, 0)
    assert report["chip_fraction"] == {"segments": None, "instructions": None, "seconds": None}


def test_repeated_launches_aggregate_counts_time_transfers_and_peak():
    recorder = Recorder()
    recorder.record(
        "forward", "sim", 0.25, instructions={"tensor": 3, "vector": 7}, sbuf_peak=512, bytes_in=100, bytes_out=20
    )
    recorder.record(
        "forward", "sim", 0.5, instructions={"tensor": 5, "scalar": 2}, sbuf_peak=256, bytes_in=40, bytes_out=30
    )
    report = recorder.report()
    expected = {
        "calls": 2,
        "seconds": 0.75,
        "instructions": {"tensor": 8, "vector": 7, "scalar": 2},
        "instruction_calls": 2,
        "sbuf_peak": 512,
        "bytes_in": 140,
        "bytes_out": 50,
    }
    assert report["totals"] == expected
    assert report["segments"]["forward"] == {**expected, "devices": {"sim": expected}}
    assert report["devices"] == {"sim": expected}
    assert report["total_segments"] == report["device_segments"] == 2
    assert report["host_segments"] == 0
    assert report["chip_fraction"] == {"segments": 1.0, "instructions": 1.0, "seconds": None}


def test_mixed_devices_and_segments_have_separate_breakdowns():
    recorder = Recorder()
    recorder.record("forward", "sim", 1.0, instructions={"vector": 10}, bytes_in=11)
    recorder.record("forward", "trn", 2.0, instructions={"tensor": 20}, bytes_out=13)
    recorder.record("sensor", "reference", 3.0, instructions={"scalar": 30}, bytes_in=17, bytes_out=19)
    recorder.record("forward", "reference", 4.0, instructions={"scalar": 40})
    report = recorder.report()
    assert (report["total_segments"], report["device_segments"], report["host_segments"]) == (4, 2, 2)
    assert report["chip_fraction"] == {"segments": 0.5, "instructions": 0.3, "seconds": 0.2}
    assert report["totals"]["seconds"] == 10.0
    assert report["totals"]["instructions"] == {"vector": 10, "tensor": 20, "scalar": 70}
    assert report["totals"]["bytes_in"] == 28
    assert report["totals"]["bytes_out"] == 32
    assert report["segments"]["forward"]["calls"] == 3
    assert report["segments"]["forward"]["seconds"] == 7.0
    assert set(report["segments"]["forward"]["devices"]) == {"sim", "trn", "reference"}
    assert report["devices"]["sim"]["instructions"] == {"vector": 10}
    assert report["devices"]["trn"]["instructions"] == {"tensor": 20}
    assert report["devices"]["reference"]["instructions"] == {"scalar": 70}


def test_missing_instruction_counts_are_not_estimated():
    recorder = Recorder()
    recorder.record("forward", "sim", 0.0)
    recorder.record("forward", "sim", 0.5, instructions={"vector": 9}, sbuf_peak=128)
    recorder.record("sensor", "reference", 2.0)
    report = recorder.report()
    assert report["totals"]["instructions"] == {"vector": 9}
    assert report["totals"]["instruction_calls"] == 1
    assert report["totals"]["sbuf_peak"] == 128
    assert report["segments"]["sensor"]["instructions"] == {}
    assert report["segments"]["sensor"]["sbuf_peak"] is None
    assert report["chip_fraction"] == {"segments": 2 / 3, "instructions": None, "seconds": None}


@pytest.mark.parametrize("unknown_device", ["sim", "trn", "reference"])
def test_missing_counts_on_any_device_make_instruction_fraction_unknown(unknown_device):
    recorder = Recorder()
    for device in ("sim", "trn", "reference"):
        recorder.record("forward", device, 0.25, instructions={"vector": 2})
    recorder.record("forward", unknown_device, 0.5)
    report = recorder.report()
    assert report["total_segments"] == 4
    assert report["totals"]["instruction_calls"] == 3
    assert report["totals"]["instructions"] == {"vector": 6}
    assert report["segments"]["forward"]["instruction_calls"] == 3
    assert report["devices"][unknown_device]["calls"] == 2
    assert report["devices"][unknown_device]["instruction_calls"] == 1
    assert report["chip_fraction"]["instructions"] is None
    assert report["chip_fraction"]["seconds"] == (0.75 if unknown_device == "trn" else 0.25) / 1.25


def test_known_zero_instructions_and_zero_peak():
    recorder = Recorder()
    recorder.record("empty", "sim", 0, instructions={}, sbuf_peak=0)
    recorder.record("empty", "sim", 0, instructions={"vector": 0})
    report = recorder.report()
    assert report["totals"]["instruction_calls"] == 2
    assert report["totals"]["instructions"] == {"vector": 0}
    assert report["totals"]["sbuf_peak"] == 0
    assert report["chip_fraction"] == {"segments": 1.0, "instructions": None, "seconds": None}


def test_host_only_is_not_device_execution():
    recorder = Recorder()
    recorder.record("sensor", "reference", 4, instructions={"scalar": 3})
    report = recorder.report()
    assert (report["total_segments"], report["device_segments"], report["host_segments"]) == (1, 0, 1)
    assert report["chip_fraction"] == {"segments": 0.0, "instructions": 0.0, "seconds": None}


def test_reset_clears_all_state_and_allows_reuse():
    recorder = Recorder()
    recorder.record("forward", "trn", 4, instructions={"tensor": 20}, sbuf_peak=300, bytes_in=11, bytes_out=13)
    previous = recorder.report()
    recorder.reset()
    assert recorder.report() == Recorder().report()
    assert previous["totals"]["calls"] == 1
    recorder.record("sensor", "reference", 0.25)
    assert set(recorder.report()["segments"]) == {"sensor"}
    assert recorder.report()["totals"]["instructions"] == {}
    assert recorder.report()["totals"]["sbuf_peak"] is None


def test_json_roundtrip_and_plain_python_numbers():
    recorder = Recorder()
    recorder.record(
        np.str_("forward"),
        np.str_("sim"),
        np.float32(0.125),
        instructions={np.str_("vector"): np.int64(7)},
        sbuf_peak=np.int32(32),
        bytes_in=np.int64(16),
        bytes_out=np.uint64(8),
    )
    report = recorder.report()
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    def check_types(value):
        if isinstance(value, dict):
            for key, child in value.items():
                assert type(key) is str
                check_types(child)
        else:
            assert value is None or type(value) in (int, float)

    check_types(report)


def test_record_copies_inputs_and_report_is_an_independent_snapshot():
    recorder = Recorder()
    instructions = {"vector": 3}
    recorder.record("forward", "sim", 0.5, instructions=instructions)
    instructions["vector"] = 100
    expected = recorder.report()
    changed = recorder.report()
    changed["totals"]["instructions"]["vector"] = 200
    changed["devices"]["sim"]["instructions"].clear()
    changed["segments"]["forward"]["devices"]["sim"]["instructions"]["vector"] = 300
    changed["segments"]["forward"]["instructions"].clear()
    assert recorder.report() == expected
    recorder.record("forward", "sim", 0.5, instructions={"vector": 2})
    assert expected["totals"]["instructions"] == {"vector": 3}
    assert recorder.report()["totals"]["instructions"] == {"vector": 5}
    assert Recorder().report()["total_segments"] == 0


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"device": "gpu"}, ValueError),
        ({"segment": ""}, ValueError),
        ({"seconds": -1}, ValueError),
        ({"seconds": float("nan")}, ValueError),
        ({"seconds": float("inf")}, ValueError),
        ({"seconds": True}, TypeError),
        ({"instructions": 3}, TypeError),
        ({"instructions": {"vector": -1}}, ValueError),
        ({"instructions": {"vector": 1.5}}, TypeError),
        ({"instructions": {"vector": True}}, TypeError),
        ({"instructions": {3: 1}}, ValueError),
        ({"bytes_in": -1}, ValueError),
        ({"bytes_out": 0.5}, TypeError),
        ({"sbuf_peak": -1}, ValueError),
    ],
)
def test_invalid_records_fail_without_partial_updates(kwargs, error):
    recorder = Recorder()
    recorder.record("forward", "sim", 0.25, instructions={"vector": 1})
    expected = recorder.report()
    arguments = {"segment": "forward", "device": "sim", "seconds": 0.5, **kwargs}
    with pytest.raises(error):
        recorder.record(**arguments)
    assert recorder.report() == expected
