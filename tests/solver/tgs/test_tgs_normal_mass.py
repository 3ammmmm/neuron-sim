"""Exercise standalone TGS normal-mass ports against the reference, including physical batch boundaries.

The compiled cases check compiler-side execution against the reference across physical batches.
The reference cases reconstruct the relative anchor velocity after opposite unit impulses.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.support.solver.tgs_anchor_gap.reference import tgs_anchor_gap
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_mass.reference import tgs_normal_mass as reference
from tests.support.mujoco_reference import metrics

_SEGMENTS = json.loads((metrics.assets_dir() / "tolerances.json").read_text())["segments"]
_RULE = _SEGMENTS["constraint_contact_frictionless"]["*"]["efc_invweight"]


def _compare(outputs, inputs):
    expected = reference(**inputs)
    errors = []
    for actual, target in zip(outputs, expected, strict=True):
        assert actual.dtype == target.dtype == np.float32
        assert actual.shape == inputs["valid"].shape
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual == 0, target == 0)
        np.testing.assert_array_equal(actual[~inputs["valid"]], 0)
        error = np.abs(actual - target) / (np.abs(target) + _RULE["floor"])
        errors.append(float(error.max(initial=0)))
        assert errors[-1] <= _RULE["kernel"], errors
    return errors


def _kernel_check(inputs):
    import nki

    from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
    from tests.support import kernel_contract_checks as _testing

    with (
        _testing.simulator_only(),
        patch.object(nki, "simulate", wraps=nki.simulate) as launches,
        np.errstate(divide="raise", invalid="raise", over="raise"),
    ):
        outputs = tgs_normal_mass.tgs_normal_mass(**inputs)
    assert launches.call_count == (len(inputs["valid"]) + 127) // 128
    _compare(outputs, inputs)
    return outputs


def _mixed(nenv):
    rng = np.random.default_rng(106)
    shape = (nenv, 4)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail), dtype=np.float32)

    normal = sample(3)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    inverse = rng.uniform(0.1, 2, (*shape, 2)).astype(np.float32)
    inverse[:, 0] = inertia[:, 0] = 0
    inverse[:, 1, 0] = inertia[:, 1, 0] = 0
    valid = np.ones(shape, dtype=bool)
    valid[::2, 2] = False
    valid[1::2, 1] = False
    return dict(anchor=sample(2, 3), com=sample(2, 3), inv_mass=inverse, inv_inertia=inertia,
                normal=normal, valid=valid)


@pytest.mark.simulator
@pytest.mark.parametrize("case,expected", [("center", 3), ("axial", 3), ("offset", 26), ("static0", 22),
                                           ("static1", 4), ("both_static", 0), ("invalid", 0)])
def test_closed_form(case, expected):
    com = np.array([[[[4, 5, -1], [-3, 2, 1]]]], np.float32)
    normal = np.array([[[0, 0, 1]]], np.float32)
    anchor = com + np.array([[1, 0, 0], [0, 2, 0]], np.float32)
    inverse = np.array([[[1, 2]]], np.float32)
    inertia = np.array([np.diag([2, 3, 4]), np.diag([5, 6, 7])], np.float32)[None, None]
    if case == "center":
        anchor = com.copy()
    if case == "axial":
        anchor = com + normal[..., None, :]
    for side in range(2):
        if case in (f"static{side}", "both_static"):
            inverse[..., side] = inertia[:, :, side] = 0
    response, _ = _kernel_check(dict(anchor=anchor, com=com, inv_mass=inverse, inv_inertia=inertia,
                                     normal=normal, valid=np.array([[case != "invalid"]])))
    assert response.item() == expected


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_mixed_and_swap(nenv):
    inputs = _mixed(nenv)
    original = _kernel_check(inputs)
    swapped = {key: value[:, :, ::-1] for key, value in inputs.items() if key not in ("normal", "valid")}
    swapped.update(normal=-inputs["normal"], valid=inputs["valid"])
    for before, after in zip(original, _kernel_check(swapped), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("field", ["anchor", "inv_inertia", "inv_mass"])
def test_isolated_change(nenv, field):
    inputs = _mixed(nenv)
    before = _kernel_check(inputs)
    changed = np.zeros_like(inputs["valid"])
    changed[-1 if field == "inv_mass" else 0, 3] = True
    inputs[field][changed, 1] *= 3
    for baseline, actual in zip(before, _kernel_check(inputs), strict=True):
        np.testing.assert_array_equal(actual[~changed], baseline[~changed])
        assert actual[changed].item() != baseline[changed].item()


@pytest.mark.simulator
def test_empty_slots():
    from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass

    inputs = {key: value[:, :0] for key, value in _mixed(1).items()}
    _compare(tgs_normal_mass.tgs_normal_mass(**inputs), inputs)


@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs = _mixed(128)
    kernel = tgs_normal_mass.build(nslot=4)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 8
    args, = kernel.batches(SimpleNamespace(nenv=128, **inputs))
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _compare(tuple(value.reshape(128, 4) for value in outputs), inputs)


_SLOTS = 5


def _inputs(nenv, layout):
    rng = np.random.default_rng(206)
    shape = (nenv, _SLOTS)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail), dtype=np.float32)

    normal = sample(3)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    factor = sample(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.diag(np.array([1, 2, 4], np.float32))
    inverse = rng.uniform(0.1, 2, (*shape, 2)).astype(np.float32)
    valid = np.ones(shape, dtype=bool)
    if layout == 'static0':
        inverse[:, :, 0] = inertia[:, :, 0] = 0
    elif layout == 'mixed':
        inverse[:, 0] = inertia[:, 0] = 0
        inverse[:, 1, 0] = inertia[:, 1, 0] = 0
        inverse[:, 2, 1] = inertia[:, 2, 1] = 0
        valid[:, 3] = False
        valid[1::2, 1] = False
    return dict(anchor=sample(2, 3), com=sample(2, 3), inv_mass=inverse, inv_inertia=inertia,
                normal=normal, valid=valid)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
    from tests.support import compiled

    kernel = tgs_normal_mass.build(nslot=_SLOTS)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def execute(inputs, label):
        nenv = len(inputs['valid'])
        batches = []
        for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **inputs))):
            folder = tmp_path / f'{label}-{index}'
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            assert len(outputs) == 2
            assert all(output.shape == (128, 1, _SLOTS, 1) for output in outputs)
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        results = tuple(np.concatenate(parts)[:nenv, 0, :, 0] for parts in zip(*batches, strict=True))
        _compare(results, inputs)
        return results

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('layout', ['dynamic', 'static0', 'mixed'])
def test_compiled_layout(run, nenv, layout):
    run(_inputs(nenv, layout), layout)


@pytest.mark.compiled
def test_runtime_transitions(run):
    inputs = _inputs(129, 'mixed')
    run(inputs, 'initial')
    for field in ('inv_mass', 'inv_inertia'):
        inputs[field] = inputs[field][:, :, ::-1].copy()
    run(inputs, 'exchange-dynamics')
    inputs['com'] += np.array([0.5, -1, 2], np.float32)
    before = run(inputs, 'move-centers')
    order = np.roll(np.arange(129), 1)
    inputs = {name: value[order] for name, value in inputs.items()}
    after = run(inputs, 'reorder')
    for original, reordered in zip(before, after, strict=True):
        np.testing.assert_array_equal(reordered, original[order])

    for field in ('inv_inertia', 'normal', 'anchor'):
        if field == 'normal':
            inputs[field][128, 4] = np.roll(inputs[field][128, 4], 1)
        elif field == 'anchor':
            inputs[field][128, 4, 1] += np.array([1, 2, -1], np.float32)
        else:
            inputs[field][128, 4, 1] *= 3
        before, after = after, run(inputs, f'tail-{field}')
        for original, changed in zip(before, after, strict=True):
            np.testing.assert_array_equal(changed.ravel()[:-1], original.ravel()[:-1])
            assert changed[128, 4] != original[128, 4]


def _reference_check(anchor, com, inv_mass, inv_inertia, normal, valid):
    expected = np.zeros(valid.shape, dtype=anchor.dtype)
    effective = np.zeros_like(expected)
    for slot in np.ndindex(valid.shape):
        if not valid[slot]:
            continue
        velocities = []
        for side, impulse in enumerate((-normal[slot], normal[slot])):
            index = (*slot, side)
            arm = anchor[index] - com[index]
            linear = inv_mass[index] * impulse
            angular = inv_inertia[index] @ np.cross(arm, impulse)
            velocities.append(linear + np.cross(angular, arm))
        expected[slot] = normal[slot] @ (velocities[1] - velocities[0])
        if expected[slot] > 0:
            effective[slot] = 1 / expected[slot]

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = tgs_normal_mass(anchor, com, inv_mass, inv_inertia, normal, valid)
    for actual, want in zip(result, (expected, effective), strict=True):
        assert actual.shape == valid.shape
        assert actual.dtype == anchor.dtype
        np.testing.assert_array_equal(actual[expected == 0], 0)
        error = np.abs(actual - want) / (np.abs(want) + _RULE["floor"])
        assert np.all(error <= _RULE[actual.dtype.name]), error.max()
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "case", ["center", "axial", "offset", "coupled", "static0", "static1", "both_static", "invalid"]
)
def test_impulse(dtype, case):
    com = np.array([[[[2, -1, 3], [-3, 4, 1]]]], dtype=dtype)
    normal = np.array([[[0, 0, 1]]], dtype=dtype)
    anchor = com + np.array([[1, 2, -1], [-2, 1, 3]], dtype=dtype)
    inv_mass = np.array([[[0.25, 2]]], dtype=dtype)
    inv_inertia = np.array([np.diag([2, 3, 4]), np.diag([1, 5, 6])], dtype=dtype)[None, None]
    if case == "center":
        anchor = com.copy()
    elif case == "axial":
        anchor = com + 2 * normal[..., None, :]
    elif case == "coupled":
        inv_inertia[..., 0, 1] = inv_inertia[..., 1, 0] = [0.5, -0.75]
    elif case == "both_static":
        inv_mass.fill(0)
        inv_inertia.fill(0)
    elif case in ("static0", "static1"):
        side = int(case[-1])
        inv_mass[..., side] = 0
        inv_inertia[..., side, :, :] = 0
    _reference_check(anchor, com, inv_mass, inv_inertia, normal, np.array([[case != "invalid"]]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 0), (1, 4), (7, 3), (129, 4)])
def test_world_anchors_and_swap(dtype, nenv, nslot):
    rng = np.random.default_rng(605)
    shape = (nenv, nslot)

    def sample(*tail):
        return rng.standard_normal((*shape, *tail)).astype(dtype)

    def unit(*tail):
        values = sample(*tail)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    valid = np.indices(shape).sum(axis=0) % 3 != 0
    valid[0] = True
    normal = unit(3)
    xpos = sample(2, 3)
    anchor, _ = tgs_anchor_gap(
        sample(2, 3), sample(2, 3), unit(2, 4), xpos, unit(2, 4), normal, sample(), valid
    )
    com = xpos + sample(2, 3)
    inv_mass = rng.uniform(0.1, 2, (*shape, 2)).astype(dtype)
    factor = sample(2, 3, 3)
    inv_inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    inv_mass[:, :2, 0] = 0
    inv_inertia[:, :2, 0] = 0
    inv_mass[:, :1, 1] = 0
    inv_inertia[:, :1, 1] = 0
    original = _reference_check(anchor, com, inv_mass, inv_inertia, normal, valid)
    swapped = _reference_check(
        anchor[:, :, ::-1], com[:, :, ::-1], inv_mass[:, :, ::-1], inv_inertia[:, :, ::-1], -normal, valid
    )
    for before, after in zip(original, swapped, strict=True):
        np.testing.assert_array_equal(before, after)
