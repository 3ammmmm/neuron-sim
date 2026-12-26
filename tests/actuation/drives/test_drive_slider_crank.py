"""Full runtime slider-crank outputs at both CPU validation levels."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_slider_crank import reference as numpy_ref
from neuron_sim.actuation.drives.drive_slider_crank import reference as drive_slider_crank
from tests.support import compiled
from tests.support.chip_probe import resources


def _compiled(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return outputs


def _compare(actual, expected):
    assert actual._fields == expected._fields
    for name, value, reference in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == np.bool_ or name == 'actuator_force':
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all()
        error = abs(value.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(np.float64))))
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst])
        np.testing.assert_array_equal(value[reference == 0], 0, err_msg=name)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_slider_crank import kernel as drive

    def execute(*args):
        spec, data = drive.bind(*args)
        kernel = drive.build(spec)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for index, inputs in enumerate(kernel.batches(data)):
            outputs = (kernel.simulate_batch(*inputs) if request.param == 'nki'
                       else _compiled(kernel, inputs, tmp_path / str(index)))
            for tile in outputs:
                assert tile.shape == (128, 1, spec.nu, 1) and tile.dtype == np.float32
            for mask in outputs[7:]:
                assert np.isin(mask, [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        values = [np.concatenate(parts)[:data.nenv, 0, :, 0] for parts in zip(*batches, strict=True)]
        result = drive.SliderCrankResult(*values[:7], *(mask.astype(bool) for mask in values[7:]))
        _compare(result, numpy_ref.run(*args))
        return result

    return execute


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic_geometry(check, nenv):
    rng = np.random.default_rng(173)
    shape = (nenv, 4)
    angle, speed, ctrl = (rng.uniform(-limit, limit, shape).astype(np.float32) for limit in (9, 2, 5))
    crank = rng.uniform(.25, 1, shape)
    rod = rng.uniform(1.75, 3, shape)
    offset = rng.uniform(-.5, .5, shape)
    branch = np.where(np.indices(shape).sum(axis=0) % 2, -1, 1)
    result = check(angle, speed, ctrl, crank, rod, offset, branch, [-4, 4], [-2, 3], .125)
    assert result.valid.all()


def test_branch_moment_sign(check):
    angle = np.zeros((1, 4), np.float32)
    speed = np.array([[1, 1, -1, -1]], np.float32)
    result = check(angle, speed, np.ones_like(angle), 1, 1.25, .75, [1, -1, 1, -1], [-3, 3], [-2, 2], .5)
    np.testing.assert_array_equal(result.actuator_moment, [[.75, -.75, .75, -.75]])
    np.testing.assert_array_equal(result.work, [[.375, -.375, -.375, .375]])


def test_dead_center(check):
    angle = np.array([[-1e-4, 0, 1e-4]] * 2, np.float32)
    ones = np.ones_like(angle)
    result = check(angle, -ones, ones, 1, 2, 0, [[1], [-1]], [-4, 4], [-3, 3], 0)
    assert result.valid.all()
    np.testing.assert_array_equal(np.sign(result.actuator_moment), [[1, 0, -1]] * 2)


def test_tangent_and_unreachable(check):
    angle = np.zeros((2, 4), np.float32)
    ones = np.ones_like(angle)
    result = check(angle, ones, ones, .5, 1, [[1, -1, 1.25, .75], [-1.5, 1, -.75, -1]],
                   [[1], [-1]], [.5, 1], [-2, 2], .25)
    np.testing.assert_array_equal(result.reachable[0], [True, True, False, True])
    np.testing.assert_array_equal(result.valid[0], [False, False, False, True])
    np.testing.assert_array_equal(result.actuator_length[0, :3], [.5, .5, 0])


def test_angle_crosses_reachability_boundary(check):
    angle = np.linspace(-np.pi, np.pi, 129, dtype=np.float32)[:, None]
    speed = np.ones_like(angle)
    result = check(angle, speed, -speed, 1, .75, .25, -1, [-1, .5], [-2, 2], .125)
    assert not result.reachable[32, 0] and result.valid[64, 0]
    assert result.reachable[96, 0] and not result.valid[96, 0]
    assert result.lower.any() and result.upper.any()


def test_stops_and_return(check):
    angle = np.zeros((2, 5), np.float32)
    ctrl = np.full_like(angle, 5)
    ctrl[0] *= -1
    stroke = [[2, 3], [0, 2], [2.5, 3], [0, 1.5], [2, 2]]
    result = check(angle, np.ones_like(angle), ctrl, 1, 1.25, .75, 1, stroke, [-2, 3], .25)
    np.testing.assert_array_equal(result.actuator_force, [[0, -2, 0, -2, 0], [3, 0, 3, 0, 0]])


@pytest.mark.simulator
def test_runtime_dispatch(monkeypatch):
    from neuron_sim.actuation.drives.drive_slider_crank import kernel as drive

    state = np.arange(129, dtype=np.float32)[:, None] / 16
    args = (state, -state, np.ones_like(state), .5, 2, -.25, -1, [-4, 4], [-1, 1], .1)
    expected = numpy_ref.run(*args)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('unexpected reference fallback'))
    _compare(drive.run(*args), expected)


def _check(actual, reference):
    error = np.abs(actual.astype(np.longdouble) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    ratio = (error / bound).max()
    assert ratio <= 1


def _position(angle, crank, rod, offset, branch):
    inclination = np.arcsin((offset - crank * np.sin(angle)) / rod)
    return crank * np.cos(angle) + branch * rod * np.cos(inclination)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_closure_and_virtual_work(dtype, nenv):
    rng = np.random.default_rng(73)
    shape = (nenv, 3)
    angle, speed, command = (rng.uniform(-limit, limit, shape).astype(dtype) for limit in (4, 2, 6))
    crank = np.array([0.75, 0.5, 1], dtype)
    rod = np.array([2, 1.5, 2.5], dtype)
    offset = np.array([0.5, -0.25, 0], dtype)
    branch = np.array([-1, 1, 1])
    args = (angle, speed, command, crank, rod, offset, branch)
    before = [value.copy() for value in args]
    with np.errstate(all='raise'):
        result = drive_slider_crank.run(*args, [-5, 5], [-2, 3], 0.125)
    for value, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(value, original)
    for index, value in enumerate(result):
        assert value.shape == shape and value.dtype == (dtype if index < 7 else np.bool_)
    assert result.valid.all() and result.reachable.all()
    assert not result.lower.any() and not result.upper.any()
    angle, speed, command, crank, rod, offset, branch = (value.astype(np.longdouble) for value in args)
    length = _position(angle, crank, rod, offset, branch)
    horizontal = length - crank * np.cos(angle)
    vertical = offset - crank * np.sin(angle)
    _check(np.hypot(result.actuator_length - crank * np.cos(angle), vertical).astype(dtype), rod)
    moment = (vertical * crank * np.cos(angle) - horizontal * crank * np.sin(angle)) / horizontal
    force = np.clip(command, -2, 3)
    torque = moment * force
    expected = (length, moment, speed * moment, force, torque, torque * speed, torque * speed / 8)
    for value, reference in zip(result[:7], expected, strict=True):
        _check(value, reference)
    np.testing.assert_array_equal(result.actuator_force, force)
    _check(result.work, result.qfrc_actuator * speed / 8)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('branch', [-1, 1])
@pytest.mark.parametrize('offset', [-0.5, 0.375])
def test_independent_difference(dtype, branch, offset):
    angle = np.linspace(-3, 3, 129, dtype=dtype)[:, None]
    ones = np.ones_like(angle)
    result = drive_slider_crank.run(angle, ones, ones, 1, 2, offset, branch, [-4, 4], [-2, 2], 1)
    step = np.longdouble(1) / 512

    def sample(index):
        return _position(angle.astype(np.longdouble) + step * index, 1, 2, offset, branch)

    derivative = sum(weight * (sample(index) - sample(-index))
                     for index, weight in enumerate((45, -9, 1), 1)) / (60 * step)
    _check(result.actuator_moment, derivative)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('branch', [-1, 1])
def test_reference_dead_center(dtype, branch):
    angle = np.array([[-1e-4, 0, 1e-4]], dtype)
    result = drive_slider_crank.run(angle, np.full_like(angle, -2), np.full_like(angle, 4),
                                    1, 2, 0, branch, [-4, 4], [-3, 3], 0)
    assert result.valid.all()
    np.testing.assert_array_equal(result.actuator_force, 3)
    np.testing.assert_array_equal(np.sign(result.actuator_moment), [[1, 0, -1]])
    np.testing.assert_array_equal(result.work, 0)
    assert result.actuator_length[0, 1] == 1 + 2 * branch
    assert result.power[0, 1] == result.qfrc_actuator[0, 1] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_reachability(dtype):
    angle = np.zeros((129, 2), dtype)
    offset = np.full_like(angle, 3)
    offset[0] = [-5, 5]
    offset[5] = [6, -7]
    offset[-1, 1] = 8
    ones = np.ones_like(angle)
    with np.errstate(all='raise'):
        result = drive_slider_crank.run(angle, ones, ones, 1, 5, offset, [-1, 1], [-4, 6], [-2, 2], 1)
    reachable = np.abs(offset) <= 5
    valid = np.abs(offset) < 5
    np.testing.assert_array_equal(result.reachable, reachable)
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_array_equal(result.actuator_length[0], [1, 1])
    np.testing.assert_array_equal(result.actuator_length[~reachable], 0)
    np.testing.assert_array_equal(result.actuator_length[valid], np.broadcast_to([-3, 5], angle.shape)[valid])
    for value in result[1:7]:
        np.testing.assert_array_equal(value[~valid], 0)
    assert not result.lower.any() and not result.upper.any()
    assert result.work[-1, 0] == -0.75
    _thresholds(abs(offset), 5)


def _thresholds(values, limit):
    count = np.count_nonzero(abs(values - limit) <= 16 * np.finfo(values.dtype).eps * (abs(limit) + 1))
    assert count * 100 <= values.size


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stroke_switch(dtype):
    angle = np.zeros((129, 2), dtype)
    low = np.full_like(angle, -4)
    high = np.full_like(angle, 6)
    low[0, 0], high[0, 1] = -3, 5
    low[1:4, 0], high[1:4, 1] = -2, 4
    command = np.tile(np.array([-9, 9], dtype), (129, 1))
    command[2:4] *= -1
    command[3] = 0
    result = drive_slider_crank.run(angle, np.ones_like(angle), command, 1, 5, 3, [-1, 1],
                                    np.stack((low, high), axis=-1), [-2, 3], 0.5)
    expected = np.tile([-2, 3], (129, 1))
    expected[:4] = [[0, 0], [0, 0], [3, -2], [0, 0]]
    np.testing.assert_array_equal(result.lower, low >= [-3, 5])
    np.testing.assert_array_equal(result.upper, high <= [-3, 5])
    np.testing.assert_array_equal(result.actuator_force, expected)
    np.testing.assert_array_equal(result.qfrc_actuator, expected * [-0.75, 0.75])
    np.testing.assert_array_equal(result.work, expected * [-0.375, 0.375])
    _thresholds(low[:, 0], -3)
    _thresholds(high[:, 1], 5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_full_turn(dtype):
    angle = np.linspace(0, 2 * np.pi, 129, dtype=dtype)[:, None]
    speed = np.ones_like(angle)
    length = _position(angle.astype(np.longdouble), 1, 2, 0.25, 1)
    lower, upper = length <= 1.25, length >= 2.75
    for stop in (lower, upper):
        assert np.count_nonzero(np.diff(stop[:, 0])) == 2
    for sign, blocked in ((-1, lower), (1, upper)):
        result = drive_slider_crank.run(angle, speed, sign * speed, 1, 2, 0.25, 1, [1.25, 2.75], [-2, 2], 1)
        np.testing.assert_array_equal(result.lower, lower)
        np.testing.assert_array_equal(result.upper, upper)
        np.testing.assert_array_equal(result.actuator_force, np.where(blocked, 0, sign))
        _check(result.actuator_length, length)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,bad', [('crank', 0), ('rod', -1), ('offset', np.nan), ('branch', 0),
                                       ('stroke', [2, 1]), ('forcerange', [1, 3]), ('dt', -1)])
def test_bad_configuration(dtype, field, bad):
    values = np.ones((1, 1), dtype)
    config = dict(crank=1, rod=2, offset=0, branch=1, stroke=[-4, 4], forcerange=[-2, 2], dt=1)
    config[field] = bad
    with pytest.raises(ValueError):
        drive_slider_crank.run(values, values, values, **config)
