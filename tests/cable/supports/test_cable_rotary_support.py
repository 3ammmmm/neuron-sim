"""Analytic rotary-support loads, using independent Rodrigues frames.

Compare both device paths to the independent float32 rotary-support state.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_frame_transport import reference as cable_frame_transport
from neuron_sim.cable.supports.cable_rotary_support.reference import run
from neuron_sim.cable.supports.cable_rotary_support.reference import run as reference

IDENTITY = np.eye(3)
FIRST, SECOND, AXIAL = IDENTITY


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def rotation(axis, angle):
    first, second, third = axis
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    angle = np.asarray(angle, float)[..., None, None]
    return IDENTITY + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def reference_check(actual, reference, dtype, terms=None):
    reference = np.asarray(reference, float)
    assert actual.dtype == dtype and actual.shape == reference.shape
    scale = np.abs(reference) if terms is None else np.sum(np.abs(terms), axis=0)
    ratio = np.abs(actual.astype(float) - reference) / (16 * float(np.finfo(dtype).eps) * (1 + scale))
    assert ratio.max() <= 1, (ratio.max(), actual, reference)


@pytest.mark.parametrize('axis', IDENTITY, ids=['bend_x', 'bend_y', 'twist'])
@pytest.mark.parametrize('speed', [-0.5, 0.75])
def test_single_spring(dtype, axis, speed):
    angle = -0.65
    frame = rotation(axis, angle).astype(dtype)[None, None]
    omega = (speed * axis).astype(dtype)[None, None]
    result = run(frame, [0], omega, IDENTITY, 0, 2, 0.5)
    moment = -2 * angle - 0.5 * speed
    reference_check(result.angle, [[angle * axis]], dtype)
    reference_check(result.spin, [[speed * axis]], dtype)
    reference_check(result.torque, [[moment * axis]], dtype)
    reference_check(result.reaction, [[-moment * axis]], dtype)
    reference_check(result.power, [[moment * speed]], dtype)
    np.testing.assert_array_equal(result.active, np.array([[True]]), strict=True)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_following_support(dtype, count):
    rng = np.random.default_rng(43016)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    base = np.array([rotation(axis, rng.uniform(-np.pi, np.pi)) for axis in axes])
    bend = np.linspace(-0.9, 0.75, count)
    twist = rng.uniform(-2, 2, count)
    frame = base @ rotation([0.6, -0.8, 0], bend) @ rotation(AXIAL, twist)
    angles = np.column_stack((0.6 * bend, -0.8 * bend, twist))
    spin = rng.uniform(-0.5, 0.5, (count, 3))
    moving = rng.uniform(-1, 1, (count, 3))
    omega = moving + np.einsum('nij,nj->ni', base, spin)
    stiffness, damping = [0.75, 1.25, 0.5], [0.5, 0.25, 1.5]
    result = run(frame[:, None].astype(dtype), [0], omega[:, None].astype(dtype), base[:, None],
                 moving[:, None], stiffness, damping)
    local = -angles * stiffness - spin * damping
    world = np.einsum('nij,nj->ni', base, local)
    reference_check(result.angle[:, 0], angles, dtype)
    reference_check(result.spin[:, 0], spin, dtype)
    reference_check(result.local_torque[:, 0], local, dtype)
    reference_check(result.node_torque[:, 0], world, dtype)
    reference_check(result.reaction[:, 0], -world, dtype)
    reference_check(result.power[:, 0], np.sum(local * spin, axis=1), dtype)


def test_reference_corotation(dtype):
    base = rotation(SECOND, np.linspace(-3, 3, 129))[:, None].astype(dtype)
    velocity = np.broadcast_to(SECOND, (129, 1, 3)).astype(dtype)
    result = run(base, [0], velocity, base, velocity, 2, 3)
    for field in result[1:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('axis', [SECOND, AXIAL], ids=['bend', 'twist'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_history(dtype, axis, sign):
    sequence = np.arange(11) * np.pi / 4
    previous = None
    for phase in sign * np.r_[sequence, sequence[-2::-1]]:
        frame = rotation(axis, phase)[None, None].astype(dtype)
        previous = run(frame, [0], np.zeros((1, 1, 3), dtype), IDENTITY, 0, 0.5, 0, previous=previous)
        reference_check(previous.angle, [[axis * phase]], dtype)
        reference_check(previous.torque, [[-0.5 * axis * phase]], dtype)


def test_travel_and_rebound(dtype):
    angles = np.array([-1, -1, -0.2, 0.4, 1, 1])
    speed = np.array([-1, 1, -2, 2, 1, -1])
    frame = rotation(AXIAL, angles)[None].astype(dtype)
    omega = (speed[:, None] * AXIAL)[None].astype(dtype)
    result = run(frame, np.arange(6), omega, IDENTITY, 0, 2, 0.25, lower=-0.25, upper=0.5)
    reference_check(result.deflection[0, :, 2], [-0.75, -0.75, 0, 0, 0.5, 0.5], dtype)
    reference_check(result.torque[0, :, 2], [1.75, 1.5, 0, 0, -1.25, -1], dtype)
    np.testing.assert_array_equal(result.torque[0, 2:4], 0)


def test_reference_free_and_locked(dtype):
    frame = (rotation(FIRST, 0.5) @ rotation(AXIAL, 1.1))[None, None].astype(dtype)
    omega = np.array([[[1, -2, 3]]], dtype)
    result = run(frame, [0], omega, IDENTITY, 0, [2, 1, 0], [1, 2, 0], [0.25, 0, 0], [0.25, 0, 0])
    reference_check(result.local_torque, [[[-1.5, 4, 0]]], dtype)
    np.testing.assert_array_equal(result.torque[..., 2], 0)
    reference_check(result.angle, [[[0.5, 0, 1.1]]], dtype)


def test_shared_fixed_node(dtype):
    frames = np.array([[rotation(FIRST, 0.5), rotation(AXIAL, -0.25), rotation(FIRST, -0.375)]], dtype)
    omega = np.zeros((1, 3, 3), dtype)
    result = run(frames, [2, 0, 2], omega, IDENTITY, 0, 2, 0, fixed=[False, False, True])
    reference_check(result.reaction, [[FIRST, -0.5 * AXIAL, -0.75 * FIRST]], dtype)
    reference_check(result.node_torque[0, 2], -0.25 * FIRST, dtype, [-FIRST, 0.75 * FIRST])
    reference_check(result.node_torque[0, 0], 0.5 * AXIAL, dtype)
    reference_check(result.fixed_reaction[0, 2], 0.25 * FIRST, dtype, [FIRST, -0.75 * FIRST])
    np.testing.assert_array_equal(result.node_torque[0, 1], 0)
    np.testing.assert_array_equal(result.fixed_reaction[0, :2], 0)
    np.testing.assert_array_equal(omega, 0)


def test_reference_release_and_rebind(dtype):
    omega = np.ones((3, 1, 3), dtype)
    frame = np.tile(rotation(AXIAL, 3).astype(dtype), (3, 1, 1, 1))
    first = run(frame, [0], omega, IDENTITY, 0, 1, 1)
    frame[1] = 0
    second = run(frame, [0], omega, IDENTITY, 0, 1, 1, enabled=[[False], [True], [True]], previous=first)
    np.testing.assert_array_equal(second.active, np.array([[False], [False], [True]]), strict=True)
    for field in second[1:]:
        np.testing.assert_array_equal(field[:2], 0)
    frame[:] = rotation(AXIAL, -3)
    third = run(frame, [0], omega, IDENTITY, 0, 1, 1, previous=second)
    reference_check(third.angle[:, 0, 2], [-3, -3, 2 * np.pi - 3], dtype)


def test_material_transport(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 1], [1, 0, 1]]], dtype)
    frames = cable_frame_transport.run(position, np.array([[0, 1], [1, 2]]), FIRST, [0.25, -0.5])
    material = np.stack((frames.director, frames.binormal, frames.tangent), axis=-1)
    result = run(material, [0, 2], np.zeros_like(position), IDENTITY, 0, 1, 0)
    reference_check(result.angle, [[[0, 0, 0.25], [0, np.pi / 2, -0.5]]], dtype)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def step(request, tmp_path):
    from neuron_sim.cable.supports.cable_rotary_support import kernel as cable
    from tests.support import compiled

    if request.param == 'trn2':
        compiler = compiled.fresh()
    actual = expected = None
    launches = 0

    def advance(material, nodes, omega, support=IDENTITY, support_omega=0, stiffness=1., damping=.5, **kwargs):
        nonlocal actual, expected, launches
        args = (material.astype(np.float32), nodes, omega.astype(np.float32), support, support_omega,
                stiffness, damping)
        expected = reference(*args, previous=expected, **kwargs)
        if request.param == 'nki':
            actual = cable.run(*args, previous=actual, **kwargs)
        else:
            data = cable.prepare(*args, previous=actual, **kwargs)
            kernel = cable.build(omega.shape[1], nodes)
            batches = []
            for inputs in kernel.batches(data):
                folder = tmp_path / str(launches)
                folder.mkdir()
                launches += 1
                neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                if len(nodes):
                    assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
                batches.append(outputs)
            physical = dict(zip(kernel.output_names or kernel.writes, zip(*batches, strict=True), strict=True))
            arrays = [np.concatenate(physical[name]).reshape(-1, *want.shape[1:])[:data.nenv]
                      if name in physical else np.empty(0, want.dtype).reshape(want.shape)
                      for name, want in expected._asdict().items()]
            actual = cable.CableRotarySupport(arrays[0].astype(bool), *arrays[1:])
        kernel_check(actual, expected, nodes, args[2][:, nodes] - np.asarray(support_omega, np.float32))
        return actual

    return advance


def kernel_check(actual, expected, nodes, delta):
    np.testing.assert_array_equal(actual.active, expected.active, strict=True)
    terms = np.zeros_like(expected.node_torque, dtype=float)
    np.add.at(terms, (slice(None), nodes), np.abs(expected.torque))
    scales = dict(node_torque=terms, fixed_reaction=terms,
                  power=np.abs(expected.torque.astype(float) * delta).sum(axis=-1))
    worst = (0., '', 0)
    for name in expected._fields[1:]:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        if not want.size:
            continue
        scale = scales.get(name, np.abs(want.astype(float)))
        ratio = np.abs(got.astype(float) - want) / (16 * float(np.finfo(np.float32).eps) * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, ratio[index], got[index], want[index])
        if name not in ('node_torque', 'fixed_reaction'):
            np.testing.assert_array_equal(got[~expected.active], 0.)
    np.testing.assert_array_equal(actual.reaction, -actual.torque)


@pytest.mark.parametrize('axis', [SECOND, AXIAL], ids=['bend', 'twist'])
def test_turn_and_reverse(step, axis):
    for phase in (2.7, 3.5, 5.8, 6.6, 4.2, 2.9):
        angles = np.array([phase, -phase])
        result = step(rotation(axis, angles)[None], [1, 0], np.zeros((1, 2, 3)))
        np.testing.assert_allclose(result.angle[0], angles[:, None] * axis,
                                   atol=16 * np.finfo(np.float32).eps, rtol=0)


def test_fold(step):
    for phase in (2.5, np.pi, 3.7):
        step(rotation(SECOND, phase)[None, None], [0], np.zeros((1, 1, 3)))


def test_stops(step):
    angles = [-1, -1, -.2, .4, 1, 1]
    speed = np.array([-1, 1, -2, 2, 1, -1])
    result = step(rotation(AXIAL, angles)[None], np.arange(6), (speed[:, None] * AXIAL)[None],
                  stiffness=2, damping=.25, lower=-.25, upper=.5)
    np.testing.assert_array_equal(result.torque[0, 2:4], 0.)


def test_kernel_free_and_locked(step):
    frame = rotation(FIRST, .5) @ rotation(AXIAL, 1.1)
    result = step(frame[None, None], [0], np.array([[[1, -2, 3]]]), stiffness=[2, 1, 0], damping=[1, 2, 0],
                  lower=[.25, 0, 0], upper=[.25, 0, 0])
    np.testing.assert_array_equal(result.torque[..., 2], 0.)


def test_kernel_release_and_rebind(step):
    for phase, release in ((3., False), (3., True), (-3., False)):
        frame = np.tile(rotation(AXIAL, phase), (7, 1, 1, 1))
        enabled = np.ones((7, 1), bool)
        if release:
            enabled[0] = False
            frame[1] = 0.
        result = step(frame, [0], np.ones((7, 1, 3)), enabled=enabled)
    assert (result.angle[:2, 0, 2] < 0).all() and (result.angle[2:, 0, 2] > 0).all()


def test_kernel_corotation(step):
    base = rotation(SECOND, np.linspace(-3, 3, 7))[:, None]
    speed = np.broadcast_to(SECOND, (7, 1, 3))
    result = step(base, [0], speed, base, speed)
    for field in result[1:]:
        np.testing.assert_array_equal(field, 0.)


def test_shared_fixed(step):
    frames = np.array([[rotation(FIRST, .5), rotation(AXIAL, -.25), rotation(FIRST, -.375)]])
    result = step(frames, [2, 0, 2], np.zeros((1, 3, 3)), stiffness=2, fixed=[False, False, True])
    np.testing.assert_array_equal(result.fixed_reaction[:, :2], 0.)
    np.testing.assert_array_equal(result.fixed_reaction[:, 2], -result.node_torque[:, 2])


def test_no_slots(step):
    result = step(np.empty((7, 0, 3, 3)), np.array([], int), np.ones((7, 2, 3)), fixed=True)
    np.testing.assert_array_equal(result.node_torque, 0.)
    np.testing.assert_array_equal(result.fixed_reaction, 0.)


def following(step, count):
    rng = np.random.default_rng(143)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    base = np.array([rotation(axis, rng.uniform(-3, 3)) for axis in axes])[:, None]
    moving = rng.uniform(-1, 1, (count, 3, 3))
    omega = rng.uniform(-1, 1, (count, 3, 3))
    for shift in (0., .4):
        support = base @ rotation(FIRST, shift)
        relative = rotation([.6, -.8, 0], rng.uniform(-1, 1, (count, 3)))
        material = support @ relative @ rotation(AXIAL, rng.uniform(-1, 1, (count, 3)))
        step(material, [2, 0, 2], omega, support, moving + shift, rng.uniform(.1, 1., (count, 3, 3)),
             [.5, .25, .75], fixed=rng.random((count, 3)) > .5, lower=-shift, upper=shift)


def test_following_tail(step):
    following(step, 129)
