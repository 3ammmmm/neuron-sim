"""Independent axial dynamics and pairwise momentum checks for soft stops.

Both NKI execution levels against the float32 contract.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_slider_stop import reference as cable_slider_stop
from neuron_sim.cable.supports.cable_slider_stop.reference import run
from neuron_sim.cable.supports.cable_slider_stop.reference import run as reference
from neuron_sim.cable.supports.cable_slider_stop.static import BINDING, STAGES
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def axial(values, dtype):
    return np.asarray(values, dtype=dtype)[..., None] * np.array([1, 0, 0], dtype=dtype)


def test_ports():
    assert STAGES == ()
    assert BINDING is cable_slider_stop.BINDING
    assert BINDING.segment == 'cable_slider_stop'
    assert BINDING.reads == tuple(inspect.signature(run).parameters)
    assert BINDING.writes == cable_slider_stop.CableSliderStop._fields


@pytest.mark.parametrize('side', [0, 1])
def test_enter_rebound_release_reenter(dtype, side):
    position = axial([[0, 2]], dtype)
    direction = 1 - 2 * side
    arc = [[0.625 if side == 0 else 1.375]]
    speed = axial([[-direction]], dtype)
    history = 99
    for distance, rate, load, heat, memory, released in [
        (0.375, -1, 0, 0, 0, False),
        (0.3125, -0.25, 3, 0.25, 0.25, False),
        (0.453125, 0.5625, 3.25, 1/64, 17/64, False),
        (0.60546875, 0.609375, 0.1875, 81/1024, 0, True),
        (0.7578125, 0.609375, 0, 0, 0, False),
    ]:
        result = run(position, position * 0, arc, speed, 1, 0, 0.5, 16, 1, 0.25, history)
        np.testing.assert_array_equal(result.arc_length, [[2 * side + direction * distance]])
        np.testing.assert_array_equal(result.slider_velocity, axial([[direction * rate]], dtype))
        np.testing.assert_array_equal(result.force[0, 0], [load, 0][::direction])
        np.testing.assert_array_equal(result.dissipation[0, 0], [heat, 0][::direction])
        np.testing.assert_array_equal(result.history[0, 0], [memory, 0][::direction])
        np.testing.assert_array_equal(result.released[0, 0], [released, False][::direction])
        np.testing.assert_array_equal(result.support_reaction, -result.node_force)
        arc, speed, history = result.arc_length, result.slider_velocity, result.history
    for _ in range(3):
        result = run(position, position * 0, arc, [-direction, 0, 0], 1, 0, 0.5, 16, 1, 0.25, history)
        arc, history = result.arc_length, result.history
    np.testing.assert_array_equal(history[0, 0], [0.25, 0][::direction])


@pytest.mark.parametrize('boost', [[0, 0, 0], [8, -4, 2]])
def test_moving_shared_ends(dtype, boost):
    shift = np.asarray(boost, dtype=dtype)
    position = axial([[0, 1, 4]], dtype) + shift
    velocity = axial([[1, 0, -2]], dtype) + shift
    slider = axial([[-1, 1, 0, 1]], dtype) + shift
    result = run(position, velocity, [[0.25, 0.5, 2, 3.75]], slider, 2, [0.5, 1, 0.25],
                 [1, 0.5], [4, 8], [2, 1], 0.125)
    np.testing.assert_array_equal(result.force, [[[7, 0], [2, 0], [0, 0], [0, 5]]])
    np.testing.assert_array_equal(result.node_force, axial([[-9, 0, 5]], dtype))
    np.testing.assert_array_equal(result.velocity, velocity + axial([[-9/16, 0, 5/32]], dtype))
    np.testing.assert_array_equal(result.position, position + result.velocity / 8)
    np.testing.assert_array_equal(result.slider_velocity, slider + axial([[7, 2, 0, -5]], dtype) / 16)
    np.testing.assert_array_equal(result.dissipation, [[[1, 0], [0, 0], [0, 0], [0, 9/8]]])
    np.testing.assert_array_equal(result.support_reaction, 0)
    new_length = 4 + ((-2 + 5/32) - (1 - 9/16)) / 8
    np.testing.assert_array_equal(result.arc_length, [[0.125, 0.5859375, 1.9453125, new_length]])


def test_reverse_chain(dtype):
    position = axial([[0, 1, 2]], dtype)
    velocity = axial([[0.5, 0, -1]], dtype)
    arc = np.array([[0.25, 1, 1.75]], dtype=dtype)
    slider = axial([[-1, 0, 0.5]], dtype)
    forward = run(position, velocity, arc, slider, 1, [0.5, 1, 0], [1, 0.5], [2, 4], [1, 2], 0.125, [3, 4])
    reverse = run(position[:, ::-1], velocity[:, ::-1], 2 - arc, slider, 1, [0, 1, 0.5],
                  [0.5, 1], [4, 2], [2, 1], 0.125, [4, 3])
    for field in ('position', 'velocity', 'node_force', 'support_reaction'):
        np.testing.assert_array_equal(getattr(reverse, field), getattr(forward, field)[:, ::-1])
    for field in ('compression', 'closing_speed', 'force', 'dissipation', 'history', 'released'):
        np.testing.assert_array_equal(getattr(reverse, field), getattr(forward, field)[..., ::-1])
    np.testing.assert_array_equal(reverse.slider_velocity, forward.slider_velocity)
    np.testing.assert_array_equal(reverse.slider_force, forward.slider_force)
    np.testing.assert_array_equal(reverse.arc_length + forward.arc_length, 2 - (0.5 - 3/16) / 8)


def test_no_attraction_or_gap_damping(dtype):
    position = axial([[0, 4]], dtype)
    result = run(position, position * 0, [[0.375, 1, 3, 3.625]], axial([[4, -3, 3, -4]], dtype),
                 1, 1, 0.5, 8, 2, 0.0625, 7)
    np.testing.assert_array_equal(result.force, 0)
    np.testing.assert_array_equal(result.node_force, 0)
    np.testing.assert_array_equal(result.dissipation, [[[0.25, 0], [0, 0], [0, 0], [0, 0.25]]])
    np.testing.assert_array_equal(result.history, 0)
    np.testing.assert_array_equal(result.position, position)


def test_exact_touch(dtype):
    position = axial(np.tile([0, 2], (129, 1)), dtype)
    arc = np.ones((129, 1), dtype=dtype)
    arc[-1] = 0.5
    result = run(position, position * 0, arc, [-1, 0, 0], 1, 1, 0.5, 8, 1, 0.125, 5)
    np.testing.assert_array_equal(result.force, 0)
    np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(result.history, 0)
    np.testing.assert_array_equal(result.arc_length, arc - 0.125)


def test_bent_chain_zero_edges_and_supports(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 0], [0, 2, 0], [0, 2, 3], [0, 2, 3]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[:, [0, -1]] = 13
    result = run(position, velocity, [[0.25, 4.75]], [7, -1, 2], 2, [1, 1, 1, 1, 0],
                 0.5, 4, 1, 0.125, fixed=[True, False, False, False, False])
    np.testing.assert_array_equal(result.compression, [[[0.25, 0], [0, 0.25]]])
    np.testing.assert_array_equal(result.slider_force, [[[0, 2, 0], [0, 0, -3]]])
    np.testing.assert_array_equal(result.node_force[:, [0, -1]], -result.slider_force)
    np.testing.assert_array_equal(result.node_force[:, 1:-1], 0)
    np.testing.assert_array_equal(result.support_reaction, -result.node_force)
    np.testing.assert_array_equal(result.position, position)
    np.testing.assert_array_equal(result.velocity, velocity)
    np.testing.assert_array_equal(result.arc_length, [[0.140625, 4.9765625]])


def test_collapsed_and_disabled(dtype):
    position = axial([[0, 0], [0, 2]], dtype)
    speed = axial([[-1, 1], [-1, 1]], dtype)
    result = run(position, position * 0, [[0, 0], [0, 2]], speed, 1, 1, [[[1]], [[0]]], 5, 1, 0.25, 8)
    for value in (result.compression, result.force, result.history, result.dissipation, result.node_force):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.slider_velocity, speed)
    np.testing.assert_array_equal(result.arc_length, [[0, 0], [0, 2]])


def test_zero_step_overlapping_buffers(dtype):
    position = axial([[0, 1]], dtype)
    result = run(position, position * 0, [[0.25]], [-1, 0, 0], 1, 1, 1, 8, 1, 0, [2, 3])
    np.testing.assert_array_equal(result.force, [[[7, 1]]])
    np.testing.assert_array_equal(result.slider_force, [[[6, 0, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[-7, 0, 0], [1, 0, 0]]])
    np.testing.assert_array_equal(result.history, [[[2, 3]]])
    np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(result.arc_length, [[0.25]])
    np.testing.assert_array_equal(result.slider_velocity, [[[-1, 0, 0]]])
    np.testing.assert_array_equal(result.position, position)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_momentum(dtype, nenv):
    rng = np.random.default_rng(5301)
    shape = (nenv, 6)
    position = axial(np.column_stack((np.zeros(nenv), rng.uniform(2, 2.25, nenv))), dtype)
    velocity = axial(rng.uniform(-0.5, 0.5, (nenv, 2)), dtype)
    inv_mass = rng.uniform(0.25, 1, (nenv, 2)).astype(dtype)
    inv_mass[1::3, 0] = 0
    fixed = np.zeros((nenv, 2), bool)
    fixed[2::3, 1] = True
    arc = (rng.uniform(0.1, 0.9, shape) * position[:, 1, :1]).astype(dtype)
    slider = axial(rng.uniform(-1, 1, shape), dtype)
    mass = rng.uniform(0.5, 2, shape).astype(dtype)
    travel, stiffness, damping = rng.uniform(0.5, 1.5, (3, *shape, 2)).astype(dtype)
    dt = rng.uniform(0.01, 0.05, nenv).astype(dtype)
    history = rng.random((*shape, 2)).astype(dtype)
    inputs = (position, velocity, arc, slider, mass, inv_mass, travel, stiffness, damping, dt, history, fixed)
    result = run(*(value.copy() for value in inputs))
    reference = {name: np.zeros(value.shape, np.float64) for name, value in result._asdict().items()}
    balance = np.zeros(nenv)
    scale = np.zeros(nenv)
    unit = 16 * np.finfo(dtype).eps
    near = 0
    for row in range(nenv):
        step = float(dt[row])
        length = float(position[row, 1, 0])
        pinned = fixed[row] | (inv_mass[row] == 0)
        end_rate = np.where(pinned, 0, velocity[row, :, 0]).astype(float)
        for index in range(shape[1]):
            speed = float(slider[row, index, 0])
            distance = float(arc[row, index])
            weight = float(mass[row, index])
            momentum = weight * speed
            for side, gap, sign in [(0, distance, 1), (1, length - distance, -1)]:
                key = row, index, side
                near += int(abs(float(travel[key]) - gap) < unit * (1 + float(travel[key])))
                depth = max(0, float(travel[key]) - gap)
                rate = sign * (end_rate[side] - speed)
                elastic = float(stiffness[key]) * depth
                load = max(0, elastic + float(damping[key]) * rate) if depth else 0
                reference['compression'][key] = depth
                reference['closing_speed'][key] = rate
                reference['force'][key] = load
                reference['dissipation'][key] = (load - elastic) * rate * step
                reference['slider_force'][row, index, 0] += sign * load
                reference['node_force'][row, side, 0] -= sign * load
                momentum += sign * step * load
            reference['slider_velocity'][row, index, 0] = momentum / weight
            balance[row] += weight * (float(result.slider_velocity[row, index, 0]) - speed)
            scale[row] += abs(momentum) + abs(weight * speed)
        for side in range(2):
            load = reference['node_force'][row, side, 0]
            speed = float(velocity[row, side, 0])
            origin = float(position[row, side, 0])
            if pinned[side]:
                reference['support_reaction'][row, side, 0] = -load
                balance[row] -= step * float(result.support_reaction[row, side, 0])
                scale[row] += abs(step * load)
            else:
                weight = 1 / float(inv_mass[row, side])
                momentum = weight * speed + step * load
                balance[row] += weight * (float(result.velocity[row, side, 0]) - speed)
                scale[row] += abs(momentum) + abs(weight * speed)
                speed = momentum / weight
                origin += step * speed
            reference['position'][row, side, 0] = origin
            reference['velocity'][row, side, 0] = speed
        left, right = reference['position'][row, :, 0]
        for index in range(shape[1]):
            point = float(arc[row, index]) + step * reference['slider_velocity'][row, index, 0]
            reference['arc_length'][row, index] = point - left
            for side, gap in enumerate((point - left, right - point)):
                key = row, index, side
                near += int(abs(float(travel[key]) - gap) < unit * (1 + float(travel[key])))
                if reference['compression'][key] > 0:
                    if gap < float(travel[key]):
                        reference['history'][key] = float(history[key]) + reference['dissipation'][key]
                    else:
                        reference['released'][key] = True

    assert near <= 0.01 * 2 * travel.size
    ratios = {'momentum': np.max(abs(balance) / (unit * (1 + scale)))}
    for name, value in result._asdict().items():
        expected = reference[name]
        if name == 'released':
            assert value.dtype == np.bool_
            np.testing.assert_array_equal(value, expected)
            continue
        assert value.dtype == dtype and value.shape == expected.shape
        np.testing.assert_array_equal(value[expected == 0], 0)
        ratios[name] = np.max(abs(value.astype(float) - expected) / (unit * (1 + abs(expected))))
    pinned = fixed | (inv_mass == 0)
    np.testing.assert_array_equal(result.position[pinned], position[pinned])
    np.testing.assert_array_equal(result.velocity[pinned], velocity[pinned])
    assert np.all(result.dissipation >= 0)
    assert all(ratio <= 1 for ratio in ratios.values())


def _case(case):
    count = {'mixed': 129, 'moving': 7, 'swap': 9, 'clipped': 9}.get(case, 1)
    chain = [[0, 0, 0], [2, 0, 0]]
    if case in ('corner', 'knots'):
        chain = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, -1, 1]]
    if case == 'empty_ends':
        chain = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0]]
    if case == 'oblique':
        chain = [[0, 0, 0], [.6, .8, 0], [1, 1, .8]]
    if case == 'collapsed':
        chain = [[1, 1, 1]] * 3
    position = np.tile(np.array(chain, np.float32), (count, 1, 1))
    velocity = np.zeros_like(position)
    arc = np.tile(np.array([.125, 1.875, .25, 1.], np.float32), (count, 1))
    speed = np.zeros((*arc.shape, 3), np.float32)
    speed[..., 0] = [-.5, .25, -.25, 1.5]
    inv_mass = np.ones(position.shape[:2], np.float32)
    fixed = np.zeros(inv_mass.shape, bool)
    travel = np.full((*arc.shape, 2), .375, np.float32)
    dt = np.full(count, .03125, np.float32)
    damping = [1., .5]
    if case == 'translation':
        velocity[:] = speed[:] = [3, -2, .5]
    elif case == 'moving':
        velocity[:, 0, 0] = np.linspace(-.75, .75, count)
        velocity[:, -1, 0] = -.25
    elif case == 'fixed':
        fixed[:, 0] = True
        inv_mass[:, -1] = 0
        velocity[:] = [8, 3, -2]
    elif case == 'release':
        speed[..., 0] = [4, -4, 3, 0]
        dt[:] = .125
    elif case == 'swap':
        fixed[:] = True
        dt[:] = .5
        speed[..., 0] = [3.5, -3.5, 3, 0]
        arc[1] = arc[0, ::-1]
        speed[1] = speed[0, ::-1]
        speed[2] = 0
        dt[3:] = np.linspace(.41, .59, count - 3)
    elif case == 'gap':
        arc[:] = [.45, .75, 1.1, 1.55]
    elif case == 'clipped':
        arc[:] = [-1, 4, .25, .75]
        speed[..., 0] = [6, -5, 4, 1]
        dt[1:] = np.linspace(.01, .08, count - 1)
    elif case == 'overlap':
        travel[:] = [1.5, 1.25]
    elif case == 'zero_dt':
        dt[:] = 0
        velocity[:] = [.5, .25, .125]
    elif case in ('corner', 'knots', 'empty_ends', 'oblique', 'collapsed'):
        velocity[0, 1] = [.5, -.25, .125]
        speed[..., 1:] = [.25, -.5]
        if case in ('corner', 'knots'):
            arc[:] = [.1, 2.9, 1, 2] if case == 'knots' else [.2, 2.8, .7, 1.6]
    elif case == 'mixed':
        rng = np.random.default_rng(153)
        velocity[:] = rng.uniform(-.4, .4, velocity.shape)
        speed[:] = rng.uniform(-1, 1, speed.shape)
        arc[:] = rng.uniform(-.1, 2.1, arc.shape)
        dt[:] = rng.uniform(.01, .15, count)
        fixed[::3, 0] = True
        inv_mass[1::4, -1] = 0
        damping = rng.uniform(.1, 1, travel.shape)
    return (position, velocity, arc, speed, [1, 2, 1.5, .75], inv_mass, travel, [4, 3], damping,
            dt, [.25, .5], fixed)


def _compiled(inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.supports.cable_slider_stop import kernel as stops
    from tests.support import compiled

    data = stops._pack(*inputs)
    kernel = stops.build(data.position.shape[1], data.arc_length.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        stats = resources(artifacts)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['Vector'] > 0
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(parts)[:data.nenv]
        assert physical.dtype == (np.int32 if host.dtype == bool else host.dtype)
        if host.dtype == bool:
            assert np.isin(physical, [0, 1]).all()
        result.append(physical.reshape(host.shape).astype(host.dtype, copy=False))
    return stops.CableSliderStop(*result)


def _check(actual, expected, inputs):
    from neuron_sim.cable.supports.cable_slider_stop import kernel as stops

    worst = (0., '')
    assert actual._fields == expected._fields == stops.BINDING.writes
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        ratio = abs(got.astype(float) - want) / ((1 + abs(want.astype(float))) * (16 * np.finfo(np.float32).eps))
        worst = max(worst, (float(ratio.max()), name))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if name in ('history', 'force', 'compression', 'dissipation', 'node_force', 'support_reaction'):
            np.testing.assert_array_equal(got[want == 0], 0, err_msg=name)
    pinned = inputs[11] | (inputs[5] == 0) | (inputs[9][:, None] == 0)
    for got, want in zip(actual[:2], inputs[:2], strict=True):
        np.testing.assert_array_equal(got[pinned].view(np.uint32), want[pinned].view(np.uint32))
    near = 0
    travel = inputs[6]
    for position, arc in ((inputs[0], inputs[2]), (expected.position, expected.arc_length)):
        total = np.hypot.reduce(np.diff(position, axis=1), axis=-1).cumsum(axis=1)[:, -1:]
        bounded = np.clip(arc, 0, total)
        distance = np.stack((bounded, total - bounded), axis=-1)
        near += np.count_nonzero(abs(travel - distance) < 16 * np.finfo(np.float32).eps * (1 + travel))
    assert near <= .01 * 2 * travel.size


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['shared', 'translation', 'moving', 'fixed', 'release', 'swap', 'gap', 'clipped',
                                  'overlap', 'zero_dt', 'corner', 'knots', 'empty_ends', 'collapsed', 'oblique',
                                  'mixed'])
def test_stops(case, level, tmp_path):
    from neuron_sim.cable.supports.cable_slider_stop import kernel as stops
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case)
    for frame in range(2 if case == 'swap' else 1):
        if level == 'nki':
            with simulator_only():
                result = stops.run(*inputs)
        else:
            result = _compiled(inputs, tmp_path / str(frame))
        _check(result, reference(*inputs), inputs)
        if case == 'translation':
            np.testing.assert_array_equal(result.closing_speed, 0)
        if case == 'release':
            assert result.released.any() and np.any(result.dissipation[result.released] > 0)
            np.testing.assert_array_equal(result.history[result.released], 0)
        if case == 'swap':
            assert result.compression[0, 0, frame] > 0 and result.compression[0, 1, 1 - frame] > 0
            inputs = (*result[:4], *inputs[4:10], result.history, inputs[11])
