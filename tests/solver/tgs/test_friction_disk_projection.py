"""Exact witnesses and independent disk geometry for the NKI kernel of fixed-normal disk projection.

The reference cases are closed-form and geometric checks for fixed-normal disk projection.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection
from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection as reference
from tests.support.mujoco_reference import metrics

_SEGMENTS = json.loads((metrics.assets_dir() / "tolerances.json").read_text())["segments"]
_RULE = _SEGMENTS["constraint_contact_elliptic"]["*"]["efc_frictionloss"]


def _check_error(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected) / (np.abs(expected) + _RULE["floor"])
    maximum = error.max(initial=0)
    assert maximum <= _RULE["kernel"], maximum
    return float(maximum)


def _compare(actual, inputs):
    expected = reference(**inputs)
    assert actual.shape == expected.shape == inputs["trial"].shape
    assert actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[~inputs["valid"]], 0)
    np.testing.assert_array_equal(actual == 0, expected == 0)
    unchanged = (expected == inputs["trial"]).all(axis=-1)
    np.testing.assert_array_equal(actual[unchanged], expected[unchanged])
    return _check_error(actual, expected)


def _simulate(inputs):
    import nki

    from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
    from tests.support import kernel_contract_checks as _testing

    with (
        _testing.simulator_only(),
        patch.object(nki, "simulate", wraps=nki.simulate) as launches,
        np.errstate(divide="raise", invalid="raise", over="raise"),
    ):
        actual = friction_disk_projection.friction_disk_projection(**inputs)
    assert launches.call_count == (len(inputs["valid"]) + 127) // 128
    _compare(actual, inputs)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize("normal, friction, trial, valid, expected", [
    (10, 0.5, (6, -8), True, (3, -4)),
    (2.5, 2, (-8, 6), True, (-4, 3)),
    (5, 1, (-3, -4), True, (-3, -4)),
    (10, 0.5, (1, 2), True, (1, 2)),
    (4, 0.25, (-8, 0), True, (-1, 0)),
    (4, 0.75, (0, 12), True, (0, 3)),
    (0, 2, (1, -1), True, (0, 0)),
    (5, 0, (3, 4), True, (0, 0)),
    (5, 1, (0, 0), True, (0, 0)),
    (0, 0, (0, 0), True, (0, 0)),
    (5, 1, (-6, 8), False, (0, 0)),
    (5, 1, (np.nan, np.inf), False, (0, 0)),
    (0, 1, (np.inf, np.nan), True, (0, 0)),
])
def test_closed_form(normal, friction, trial, valid, expected):
    inputs = dict(normal_impulse=np.array([[normal]], np.float32), friction=np.array([[friction]], np.float32),
                  trial=np.array([[trial]], np.float32), valid=np.array([[valid]]))
    np.testing.assert_array_equal(_simulate(inputs), [[expected]])


@pytest.mark.simulator
def test_kernel_adjacent_to_boundary():
    unit = np.float32(1)
    inside, outside = np.nextafter(unit, np.array([0, 2], np.float32))
    trial = np.array([[[inside, 0], [unit, 0], [outside, 0]]], np.float32)
    normal = np.full((1, 3), 2, np.float32)
    inputs = dict(normal_impulse=normal, friction=normal / 4, trial=trial, valid=np.ones_like(normal, bool))
    np.testing.assert_array_equal(_simulate(inputs), [[[inside, 0], [unit, 0], [unit, 0]]])


@pytest.mark.simulator
@pytest.mark.parametrize("exponent", [-100, 100])
def test_scaled_disk(exponent):
    unit = np.float32(2.**exponent)
    normal = np.full((1, 2), 10 * unit, np.float32)
    trial = np.array([[[6, 8], [-3, 4]]], np.float32) * unit
    inputs = dict(normal_impulse=normal, friction=np.full_like(normal, .5),
                  trial=trial, valid=np.ones_like(normal, bool))
    np.testing.assert_array_equal(_simulate(inputs), np.array([[[3, 4], [-3, 4]]], np.float32) * unit)


def _mixed(nenv):
    env, slot = np.indices((nenv, 6))
    normal = (1 + env / 16 + slot / 8).astype(np.float32)
    friction = ((1 + (env + slot) % 7) / 4).astype(np.float32)
    angle = 0.37 + env * 0.73 - slot * 1.21
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    radius = normal.astype(np.float64) * friction
    exterior = slot % 2 == 1
    trial = direction * (radius * np.where(exterior, 2.75, 0.5))[..., None]
    valid = (env + slot) % 4 != 0
    normal[:, 4] = 0
    friction[:, 5] = 0
    inputs = dict(normal_impulse=normal, friction=friction, trial=trial.astype(np.float32), valid=valid)
    outer = valid & exterior & (slot < 4)
    return inputs, outer, radius[outer], direction[outer]


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_mixed_geometry_and_swap(nenv):
    inputs, outer, radius, direction = _mixed(nenv)
    result = _simulate(inputs)
    boundary = result[outer].astype(np.float64)
    length = np.linalg.norm(boundary, axis=-1)
    _check_error(length, radius)
    _check_error(boundary / length[:, None], direction)
    np.testing.assert_array_equal(result[:, 4:], 0)
    swapped = _simulate(dict(inputs, trial=inputs["trial"][..., ::-1]))
    np.testing.assert_array_equal(swapped, result[..., ::-1])


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["normal_impulse", "friction", "valid"])
def test_isolated_tail_change(field):
    inputs, *_ = _mixed(129)
    before = _simulate(inputs)
    if field == "valid":
        inputs[field][-1, 1] = False
    else:
        inputs[field][-1, 1] *= 2
    after = _simulate(inputs)
    unchanged = np.ones_like(inputs["valid"])
    unchanged[-1, 1] = False
    np.testing.assert_array_equal(before[unchanged], after[unchanged])
    np.testing.assert_array_equal(after[-1, 1], 0 if field == "valid" else 2 * before[-1, 1])


@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs, *_ = _mixed(128)
    kernel = friction_disk_projection.build(nslot=6)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 5
    args, = kernel.batches(SimpleNamespace(nenv=128, **inputs))
    neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _compare(output.reshape(128, 6, 2), inputs)


def _project(normal, friction, trial, valid):
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = friction_disk_projection(normal, friction, trial, valid)
    assert result.shape == trial.shape
    assert result.dtype == trial.dtype
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "normal, friction, trial, valid, expected",
    [
        (10, 0.5, (6, -8), True, (3, -4)),
        (2.5, 2, (-8, 6), True, (-4, 3)),
        (10, 0.5, (-3, -4), True, (-3, -4)),
        (10, 0.5, (1, 2), True, (1, 2)),
        (4, 0.25, (-8, 0), True, (-1, 0)),
        (4, 0.75, (0, 12), True, (0, 3)),
        (0, 2, (1, -1), True, (0, 0)),
        (5, 0, (3, 4), True, (0, 0)),
        (5, 1, (0, 0), True, (0, 0)),
        (0, 0, (0, 0), True, (0, 0)),
        (5, 1, (1, 2), False, (0, 0)),
        (5, 1, (-6, 8), False, (0, 0)),
    ],
)
def test_hand_cases(dtype, normal, friction, trial, valid, expected):
    impulse = np.array([[normal]], dtype=dtype)
    coefficient = np.array([[friction]], dtype=dtype)
    mask = np.array([[valid]])
    result = _project(impulse, coefficient, np.array([[trial]], dtype=dtype), mask)
    np.testing.assert_array_equal(result, [[expected]])
    np.testing.assert_array_equal(_project(impulse, coefficient, result, mask), [[expected]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reference_adjacent_to_boundary(dtype):
    unit = dtype(1)
    inside = np.nextafter(unit, dtype(0))
    outside = np.nextafter(unit, dtype(2))
    trial = np.array([[[inside, 0], [unit, 0], [outside, 0]]], dtype=dtype)
    normal = np.full((1, 3), 2, dtype=dtype)
    result = _project(normal, normal / 4, trial, np.ones_like(normal, dtype=bool))
    np.testing.assert_array_equal(result, [[[inside, 0], [unit, 0], [unit, 0]]])


def _reference_check_error(actual, expected, dtype):
    error = np.abs(actual.astype(np.float64) - expected) / (np.abs(expected) + _RULE["floor"])
    assert np.all(error <= _RULE[np.dtype(dtype).name]), error.max()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_polar_batch(dtype, nenv):
    env, slot = np.indices((nenv, 5))
    normal = (1 + env / 16 + slot / 8).astype(dtype)
    friction = ((1 + (env + slot) % 7) / 4).astype(dtype)
    radius = normal.astype(np.float64) * friction
    angle = 0.37 + env * 0.73 - slot * 1.21
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    valid = (env + slot) % 4 != 0
    exterior = slot % 2 == 1
    distance = radius * np.where(exterior, 2.75, 0.5)
    trial = (direction * distance[..., None]).astype(dtype)
    result = _project(normal, friction, trial, valid)
    np.testing.assert_array_equal(result[~valid], 0)
    interior = valid & ~exterior
    np.testing.assert_array_equal(result[interior], trial[interior])
    outer = valid & exterior
    boundary = result[outer].astype(np.float64)
    length = np.linalg.norm(boundary, axis=-1)
    _reference_check_error(length, radius[outer], dtype)
    _reference_check_error(boundary / length[:, None], direction[outer], dtype)
    _reference_check_error(_project(normal, friction, result, valid), result, dtype)
