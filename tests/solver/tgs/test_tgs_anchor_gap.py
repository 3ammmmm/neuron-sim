"""Fixed TGS anchors against MuJoCo C rotations and the float32 NumPy reference.

Run successive fixed-anchor poses through the trn2 compiler simulator.
Check each anchor and substep against pointwise homogeneous transforms.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.solver.tgs_anchor_gap.reference import tgs_anchor_gap as numpy_ref
from tests.support.solver.tgs_anchor_gap.reference import tgs_anchor_gap

SEGMENT = 'narrowphase_capsule_capsule'


def _kernel_point(local, position, quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion.astype(np.float64))
    return position + matrix.reshape(3, 3) @ local


def _reference(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid):
    world = np.zeros(anchor.shape)
    gap = np.zeros(valid.shape)
    for slot in zip(*np.nonzero(valid), strict=True):
        gap[slot] = gap0[slot]
        for side, sign in enumerate((-1, 1)):
            index = (*slot, side)
            start = _kernel_point(anchor[index], xpos0[index], xquat0[index])
            world[index] = _kernel_point(anchor[index], xpos[index], xquat[index])
            gap[slot] += sign * np.dot(world[index] - start, normal[slot])
    return world, gap


def _fields(world, gap):
    return {'contact_pos': world, 'contact_dist': gap}


def _assert_outputs(inputs, actual):
    from tests.support import kernel_contract_checks as _testing

    valid = inputs[-1]
    for field in actual:
        np.testing.assert_array_equal(field[~valid], 0)
    testing.assert_fields(_fields(*actual), _fields(*_reference(*inputs)), SEGMENT, dtype=np.float32)
    _testing.assert_kernel_fields(SEGMENT, '*', _fields(*actual), _fields(*numpy_ref(*inputs)))


def _kernel_check(inputs, group=1):
    from tests.support.solver.tgs_anchor_gap import kernel as tgs_anchor_gap
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        actual = tgs_anchor_gap.tgs_anchor_gap(*inputs, G=group)
    _assert_outputs(inputs, actual)


def _unit(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['static', 'common', 'side0', 'side1', 'tangent', 'rotate0', 'rotate1', 'both'])
def test_kernel_motion(case):
    anchor = np.array([[[[.4, -.2, .1], [-.1, .3, .2]]]], np.float32)
    xpos0 = np.array([[[[-.2, .1, .5], [.7, -.4, .2]]]], np.float32)
    xquat0 = _unit(np.array([[[[2, 0, 1, 0], [3, -1, 0, 1]]]], np.float32))
    normal = np.array([[[.6, 0, .8]]], np.float32)
    xpos, xquat = xpos0.copy(), xquat0.copy()
    if case == 'common':
        xpos += [.5, -.25, .75]
    if case in ('side0', 'side1'):
        xpos[..., int(case[-1]), :] += .25 * normal
    if case == 'tangent':
        xpos[..., 1, :] += [.8, .5, -.6]
    if case in ('rotate0', 'both'):
        xquat[..., 0, :] = [0, 0, 0, 1]
    if case in ('rotate1', 'both'):
        xquat[..., 1, :] = [.5, -.5, .5, .5]
    _kernel_check((anchor, xpos0, xquat0, xpos, xquat, normal, np.array([[-.08]], np.float32),
                   np.ones((1, 1), bool)))


def _substeps(nenv, nslot):
    rng = np.random.default_rng(400)
    shape = (nenv, nslot)

    def sample(*tail):
        return rng.uniform(-.5, .5, (*shape, *tail)).astype(np.float32)

    anchor, xpos0, xquat0 = sample(2, 3), sample(2, 3), _unit(sample(2, 4))
    normal, gap0 = _unit(sample(3)), sample()
    valid = np.indices(shape).sum(axis=0) % 3 != 0
    if nenv:
        gap0[0] = 0
        valid[0] = True
    translation, rotation = sample(2, 3), sample(2, 4)
    for fraction in (.25, .5, .75, 1., 0.):
        xpos = xpos0 + fraction * translation
        xquat = _unit(xquat0 + fraction * rotation) if fraction else xquat0
        yield anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nslot,group', [(1, 3, 1), (7, 4, 1), (129, 2, 1), (129, 2, 2)])
def test_kernel_substeps(nenv, nslot, group):
    for inputs in _substeps(nenv, nslot):
        _kernel_check(inputs, group)


@pytest.mark.simulator
def test_invalid_nan():
    inputs = next(_substeps(7, 3))
    valid = inputs[-1]
    valid[-1] = False
    for field in inputs[:-1]:
        field[~valid] = np.nan
    _kernel_check(inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nslot', [(1, 0), (0, 2)])
def test_empty(nenv, nslot):
    from tests.support.solver.tgs_anchor_gap import kernel as tgs_anchor_gap

    inputs = next(_substeps(nenv, nslot))
    _assert_outputs(inputs, tgs_anchor_gap.tgs_anchor_gap(*inputs))


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled(tmp_path):
    from tests.support.solver.tgs_anchor_gap import kernel as tgs_anchor_gap

    inputs = next(_substeps(128, 2))
    _kernel_check(inputs)
    kernel = tgs_anchor_gap.build(2)
    args = [field.astype(dtype, copy=False).reshape(shape)
            for field, dtype, shape in zip(inputs, kernel.dtypes, kernel.shapes, strict=True)]
    compiler = compiled.fresh()
    neff, (world, gap) = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _assert_outputs(inputs, (world.reshape(inputs[0].shape), gap.reshape(inputs[-1].shape)))


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    module = compiled.fresh()
    return module


def _check_sequence(compiler, tmp_path, anchor, xpos0, xquat0, normal, gap0, valid, poses):
    from tests.support.solver.tgs_anchor_gap import kernel as tgs_anchor_gap

    nenv, nslot = valid.shape
    kernel = tgs_anchor_gap.build(nslot)
    for step, (xpos, xquat) in enumerate([*poses, (xpos0, xquat0)]):
        inputs = anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid
        data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=True)))
        batches = []
        for batch, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f'step-{step}-batch-{batch}'
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        worlds, gaps = zip(*batches, strict=True)
        world = np.concatenate(worlds).reshape(-1, nslot, 2, 3)[:nenv]
        gap = np.concatenate(gaps).reshape(-1, nslot)[:nenv]
        _assert_outputs(inputs, (world, gap))


@pytest.mark.compiled
@pytest.mark.parametrize('motion', ['rotate0', 'rotate1', 'common', 'both'])
def test_analytic(compiler, tmp_path, motion):
    anchor = np.array([[[[.5, .25, 0], [-.25, .5, .125]]]], np.float32)
    xpos0 = np.array([[[[-.5, 0, .25], [.75, -.25, 0]]]], np.float32)
    xquat0 = np.array([[[[1, 0, 0, 0], [1, 0, 0, 0]]]], np.float32)
    normal = np.array([[[1, 0, 0]]], np.float32)
    gap0 = np.array([[-.125]], np.float32)
    poses = []
    for fraction, rotation in [(.5, [.5, .5, .5, .5]), (1., [0, 0, 0, 1])]:
        xpos, xquat = xpos0.copy(), xquat0.copy()
        if motion == 'common':
            xpos += fraction * np.array([.5, -.25, .125], np.float32)
        elif motion == 'both':
            xquat[...] = rotation
            xquat[..., 1, 1:] *= -1
            xpos[..., 1, 0] -= fraction
        else:
            xquat[..., int(motion[-1]), :] = rotation
        poses.append((xpos, xquat))
    _check_sequence(compiler, tmp_path, anchor, xpos0, xquat0, normal, gap0, np.ones_like(gap0, bool), poses)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,nslot', [(1, 3), (7, 4), (128, 1), (129, 2)])
def test_random_substeps(compiler, tmp_path, nenv, nslot):
    rng = np.random.default_rng(604)
    shape = (nenv, nslot)

    def sample(*tail):
        return rng.uniform(-.5, .5, (*shape, *tail)).astype(np.float32)

    def unit(*tail):
        vectors = rng.standard_normal((*shape, *tail))
        return (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(np.float32)

    anchor, xpos0, xquat0 = sample(2, 3), sample(2, 3), unit(2, 4)
    normal, gap0 = unit(3), sample()
    gap0[0, 0] = 0
    valid = np.indices(shape).sum(axis=0) % 3 != 1
    valid[-1, 0] = True
    poses = [(sample(2, 3), unit(2, 4)) for _ in range(3)]
    _check_sequence(compiler, tmp_path, anchor, xpos0, xquat0, normal, gap0, valid, poses)


_RULES = json.loads((testing._TEST_ASSETS / "tolerances.json").read_text())["segments"]["narrowphase_capsule_capsule"]["*"]


def _reference_point(anchor, pos, quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    transform = np.eye(4)
    transform[:3, :3] = matrix.reshape(3, 3)
    transform[:3, 3] = pos
    return (transform @ np.append(anchor, 1.0))[:3]


def _reference_check(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid):
    points = np.zeros(anchor.shape)
    gaps = np.zeros(valid.shape)
    for slot in np.ndindex(valid.shape):
        if not valid[slot]:
            continue
        gaps[slot] = gap0[slot]
        for side, sign in enumerate((-1, 1)):
            index = (*slot, side)
            initial = _reference_point(anchor[index], xpos0[index], xquat0[index])
            points[index] = _reference_point(anchor[index], xpos[index], xquat[index])
            gaps[slot] += sign * np.dot(normal[slot], points[index] - initial)

    world, gap = tgs_anchor_gap(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid)
    for actual, expected, field in ((world, points, "contact_pos"), (gap, gaps, "contact_dist")):
        assert actual.shape == expected.shape
        assert actual.dtype == gap0.dtype
        np.testing.assert_array_equal(actual[~valid], 0)
        rule = _RULES[field]
        error = np.abs(actual - expected) / (np.abs(expected) + rule["floor"])
        assert np.all(error <= rule[actual.dtype.name]), (field, error.max())


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["static", "common", "side0", "side1", "tangent", "rotate0", "rotate1", "both"])
def test_reference_motion(dtype, case):
    anchor = np.array([[[[0.4, -0.2, 0.1], [-0.1, 0.3, 0.2]]]], dtype=dtype)
    xpos0 = np.array([[[[-0.2, 0.1, 0.5], [0.7, -0.4, 0.2]]]], dtype=dtype)
    xquat0 = _unit(np.array([[[[2, 0, 1, 0], [3, -1, 0, 1]]]], dtype=dtype))
    normal = np.array([[[0.6, 0, 0.8]]], dtype=dtype)
    xpos, xquat = xpos0.copy(), xquat0.copy()
    if case == "common":
        xpos += np.array([0.5, -0.25, 0.75], dtype=dtype)
    if case in ("side0", "side1"):
        xpos[..., int(case[-1]), :] += normal * 0.25
    if case == "tangent":
        xpos[..., 1, :] += [0.8, 0.5, -0.6]
    if case in ("rotate0", "both"):
        xquat[..., 0, :] = [0, 0, 0, 1]
    if case in ("rotate1", "both"):
        xquat[..., 1, :] = [0.5, -0.5, 0.5, 0.5]
    _reference_check(anchor, xpos0, xquat0, xpos, xquat, normal, np.array([[-0.08]], dtype=dtype),
                     np.ones((1, 1), bool))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 0), (7, 4), (129, 2)])
def test_reference_substeps(dtype, nenv, nslot):
    rng = np.random.default_rng(400)
    shape = (nenv, nslot)

    def sample(*tail):
        return rng.uniform(-0.5, 0.5, (*shape, *tail)).astype(dtype)

    anchor, xpos0 = sample(2, 3), sample(2, 3)
    xquat0 = _unit(sample(2, 4))
    normal, gap0 = _unit(sample(3)), sample()
    gap0[0] = 0
    valid = np.indices(shape).sum(axis=0) % 3 != 0
    valid[0] = True
    valid[-1] = False
    translation, rotation = sample(2, 3), sample(2, 4)
    for fraction in (0.25, 0.5, 0.75, 1.0, 0.0):
        xpos = xpos0 + fraction * translation
        xquat = _unit(xquat0 + fraction * rotation) if fraction else xquat0
        _reference_check(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid)
