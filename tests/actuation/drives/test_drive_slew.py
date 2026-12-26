"""Compare independent control trajectories to the reference on both simulator levels.

Independent scalar recurrence and exact control trajectories.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_slew import reference as numpy_ref
from neuron_sim.actuation.drives.drive_slew import reference as drive_slew
from tests.support.chip_probe import resources

EPS = 16 * np.finfo(np.float32).eps


def compiled(kernel, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    compiler = compiled.namespace()
    inputs = tuple(np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, _ = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*args):
        for name, value in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def step(request, tmp_path_factory):
    from neuron_sim.actuation.drives.drive_slew import kernel as drive_slew

    kernel = drive_slew.build(4)
    launch = kernel.simulate_batch if request.param == 'nki' else compiled(kernel, tmp_path_factory.mktemp('slew'))

    def checked(previous, reference, target, dt, rise, fall, lower=-5, upper=5, **masks):
        expected = numpy_ref.run(reference, target, dt, rise, fall, lower, upper, **masks)
        actual = drive_slew.run(previous, target, dt, rise, fall, lower, upper, kernel=kernel, launch=launch, **masks)
        assert not np.shares_memory(actual.ctrl, actual.history)
        active = (np.broadcast_to(masks.get('selected', True), (len(previous),))[:, None]
                  & np.broadcast_to(masks.get('enabled', True), previous.shape))
        advance = active & ~np.broadcast_to(masks.get('reset', False), (len(previous),))[:, None]
        low = np.maximum(reference - np.float32(fall) * np.float32(dt), np.float32(lower))
        high = np.minimum(reference + np.float32(rise) * np.float32(dt), np.float32(upper))
        near = advance & ((abs(target - low) <= EPS * (abs(low) + 1)) | (abs(target - high) <= EPS * (abs(high) + 1)))
        assert near.sum() <= .01 * advance.sum()
        np.testing.assert_array_equal(actual.direction, expected.direction, strict=True)
        for name in ('ctrl', 'history'):
            got, want = getattr(actual, name), getattr(expected, name)
            assert got.shape == want.shape and got.dtype == want.dtype == np.float32
            exact = ~advance | (want == lower) | (want == upper)
            np.testing.assert_array_equal(got[exact].view('u4'), want[exact].view('u4'))
            error = abs(got.astype(float) - want) / (EPS * (abs(want.astype(float)) + 1))
            error[~advance] = 0
            assert error.max() <= 1
        return actual.history, expected.history

    return checked


@pytest.mark.simulator
def test_reversal(step):
    previous = reference = np.zeros((1, 4), np.float32)
    for goal, applied in [(4, 1), (4, 2), (-4, 1.5), (-4, 1), (.75, .75)]:
        previous, reference = step(previous, reference, np.full_like(previous, goal), .25, 4, 2)
        np.testing.assert_array_equal(previous, applied)


@pytest.mark.simulator
@pytest.mark.parametrize('dt,rise,fall', [(0, 3, 2), (1, 0, 2), (1, 3, 0), (1, 0, 0)])
def test_zero_step_or_rate(step, dt, rise, fall):
    previous = np.zeros((7, 4), np.float32)
    step(previous, previous, np.tile(np.array([5, -5, -4, 4], np.float32), (7, 1)), dt, rise, fall)


@pytest.mark.simulator
def test_saturate_and_release(step):
    previous = reference = np.array([[1.75, -1.75, 1, -1]], np.float32)
    for goal in ([8, -8, 6, -6], [9, -9, 7, -7], [-1, 1, -2, 2]):
        previous, reference = step(previous, reference, np.array([goal], np.float32), .5, 2, 1, -2, 2)


@pytest.mark.simulator
def test_rebind(step):
    previous = np.zeros((1, 4), np.float32)
    target = np.array([[8, -8, 8, -8]], np.float32)
    baseline = dict(dt=.25, rise=2, fall=1, lower=-3, upper=3)
    for change, expected in [({}, [.5, -.25, .5, -.25]), ({'dt': .5}, [1, -.5, 1, -.5]),
                             ({'rise': 4}, [1, -.25, 1, -.25]), ({'fall': 3}, [.5, -.75, .5, -.75]),
                             ({'lower': -.125, 'upper': .25}, [.25, -.125, .25, -.125]),
                             ({'reset': True}, [0, 0, 0, 0])]:
        actual, _ = step(previous, previous, target, **(baseline | change))
        np.testing.assert_array_equal(actual, [expected])


@pytest.mark.simulator
def test_reset_hold_resume(step):
    previous = np.tile(np.array([.5, 3, -2, -0.], np.float32), (129, 1))
    previous[-1, 0] = np.nan
    target = np.full_like(previous, np.nan)
    selected = np.arange(129) % 3 != 0
    enabled = np.ones_like(previous, bool)
    enabled[::2, -1] = False
    previous, reference = step(previous, previous, target, 1, 1, 2, [-3, 1, -5, -1], [4, 6, -1, 1],
                               selected=selected, reset=True, enabled=enabled)
    np.testing.assert_array_equal(previous[-1], [0, 1, -1, 0])
    step(previous, reference, np.full_like(previous, 8), .5, 1, 2, -8, 8)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_trajectory(step, nenv):
    rng = np.random.default_rng(133)
    shape = (nenv, 4)
    previous = reference = rng.uniform(-.8, .8, shape).astype(np.float32)
    for index in range(5):
        target = rng.uniform(-4, 4, shape).astype(np.float32)
        rise, fall = rng.uniform(.1, 3, (2, *shape)).astype(np.float32)
        selected = rng.random(nenv) > .15
        reset = rng.random(nenv) < .2
        enabled = rng.random(shape) > .2
        selected[-1], reset[-1], enabled[-1, 0] = True, index == 2, True
        target[-1, 0] = (-1) ** index * 6
        previous, reference = step(previous, reference, target, .13 + index * .07, rise, fall,
                                   -1 - index * .1, 1 + index * .2, selected=selected, enabled=enabled, reset=reset)


@pytest.mark.simulator
def test_exact_endpoints(step):
    previous = np.zeros((129, 4), np.float32)
    target = np.full_like(previous, .125)
    target[-1, :2] = [.5, -.25]
    step(previous, previous, target, .25, 2, 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_actual_history_after_reversal(dtype):
    previous = np.array([[0]], dtype)
    for goal, expected, direction in [(4, 1, 1), (4, 2, 1), (-4, 1.5, -1), (-4, 1, -1), (0.75, 0.75, 0)]:
        result = drive_slew.run(previous, np.array([[goal]], dtype), 0.25, 4, 2, -5, 5)
        assert result.ctrl.item() == expected
        assert result.direction.item() == direction
        assert not np.shares_memory(result.ctrl, result.history)
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_saturation_release(dtype):
    previous = np.array([[1.75, -1.75]], dtype)
    for goal, expected, direction in [([8, -8], [2, -2], [1, -1]),
                                      ([9, -9], [2, -2], [1, -1]),
                                      ([-1, 1], [1.5, -1], [-1, 1])]:
        result = drive_slew.run(previous, np.array([goal], dtype), 0.5, 2, 1, -2, 2)
        np.testing.assert_array_equal(result.ctrl, [expected])
        np.testing.assert_array_equal(result.direction, [direction])
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dt,rise,fall,expected', [
    (0, 3, 2, [0, 0]), (1, 0, 2, [0, -2]), (1, 3, 0, [3, 0]), (1, 0, 0, [0, 0]),
])
def test_reference_zero_step_or_rate(dtype, dt, rise, fall, expected):
    target = np.array([[5, -5]], dtype)
    result = drive_slew.run(np.zeros_like(target), target, dt, rise, fall, -6, 6)
    np.testing.assert_array_equal(result.ctrl, [expected])
    np.testing.assert_array_equal(result.direction, [[1, -1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_selective_reset_and_resume(dtype):
    previous = np.array([[np.nan, 3, -2], [-0., 5, -3], [2, 4, -2]], dtype)
    target = np.full_like(previous, np.nan)
    target[2] = [5, 1, -6]
    result = drive_slew.run(previous, target, 1, 1, 2, [-3, 1, -5], [4, 6, -1],
                            selected=[True, False, True], reset=[True, True, False],
                            enabled=[[True, True, True], [True, True, True], [True, False, True]])
    expected = np.array([[0, 1, -1], [-0., 5, -3], [3, 4, -4]], dtype)
    assert result.ctrl.tobytes() == result.history.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(result.direction, [[0, 0, 0], [0, 0, 0], [1, 0, -1]])
    resumed = drive_slew.run(result.history, np.full_like(previous, 8), 0.5, 1, 2, -8, 8)
    np.testing.assert_array_equal(resumed.ctrl, expected + 0.5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_recurrence(dtype, nenv):
    rng = np.random.default_rng(330)
    shape = (nenv, 4)
    previous = rng.uniform(-0.8, 0.8, shape).astype(dtype)
    reference = previous.astype(float)
    rise = rng.uniform(0.2, 3, shape).astype(dtype)
    fall = np.array([0.7, 1.9, 0, 2.4], dtype)
    lower = np.array([-1, -2, -1.25, -0.875], dtype)
    upper = np.array([1.5, 1, 2, 0.875], dtype)
    tolerance = 16 * np.finfo(dtype).eps
    worst = 0
    for step in range(5):
        dt = dtype(0.13 + step * 0.07)
        target = rng.uniform(-4, 4, shape).astype(dtype)
        selected = (np.arange(nenv) + step) % 5 != 4
        reset = (np.arange(nenv) + step) % 13 == 6
        enabled = rng.random(shape) > 0.15
        if nenv == 129 and step == 0:
            previous[-1, :2] = reference[-1, :2] = 0
            rise[-1, 0] = 1
            target[-1, :2] = [dt, -dt]
            enabled[-1, :2] = True
            fall[1] = 1
        inputs = previous, target, rise, fall, lower, upper, selected, reset, enabled
        before = [value.copy() for value in inputs]
        result = drive_slew.run(previous, target, dt, rise, fall, lower, upper,
                                selected=selected, enabled=enabled, reset=reset)
        for value, saved in zip(inputs, before, strict=True):
            np.testing.assert_array_equal(value, saved)
        direction = np.zeros(shape, np.int8)
        near = count = 0
        for env, motor in np.ndindex(shape):
            if not selected[env] or not enabled[env, motor]:
                continue
            if reset[env]:
                reference[env, motor] = 0
                continue
            count += 1
            start = reference[env, motor]
            goal = float(target[env, motor])
            sign = 1 if goal > start else -1
            rate = float(rise[env, motor] if sign > 0 else fall[motor])
            bound = float(upper[motor] if sign > 0 else lower[motor])
            distance = min(abs(bound - start), rate * float(dt))
            limit = start + sign * distance
            near += int(abs(goal - limit) < tolerance * (abs(limit) + 1))
            if abs(goal - start) > distance:
                direction[env, motor] = sign
                reference[env, motor] = limit
            else:
                reference[env, motor] = goal
        assert near <= 0.01 * count
        np.testing.assert_array_equal(result.direction, direction, strict=True)
        assert result.ctrl.shape == shape and result.ctrl.dtype == dtype
        np.testing.assert_array_equal(result.history, result.ctrl, strict=True)
        held = ~selected[:, None] | ~enabled
        assert result.ctrl[held].tobytes() == previous[held].tobytes()
        fixed = (reference == lower) | (reference == upper) | (reset[:, None] & ~held)
        np.testing.assert_array_equal(result.ctrl[fixed], reference[fixed])
        ratio = abs(result.ctrl.astype(float) - reference) / (tolerance * (abs(reference) + 1))
        assert np.all(ratio <= 1)
        worst = max(worst, ratio.max())
        previous = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [
    ('dt', -1), ('dt', np.inf), ('dt', [1]), ('rise', -1), ('fall', -1),
    ('rise', np.nan), ('fall', np.inf), ('lower', np.nan), ('upper', np.inf),
    ('lower', 2), ('previous', [[-2]]), ('previous', [[np.nan]]), ('target', [[np.inf]]),
    ('target', [0]), ('enabled', 1), ('reset', [0]), ('selected', [True, False]), ('rise', [1, 2]),
])
def test_invalid(dtype, field, value):
    args = dict(previous=np.zeros((1, 1), dtype), target=np.ones((1, 1), dtype),
                dt=1, rise=1, fall=1, lower=-1, upper=1)
    args[field] = np.array(value, dtype) if field in ('previous', 'target') else value
    with pytest.raises(ValueError):
        drive_slew.run(**args)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_precision_and_overflow(dtype):
    previous = np.zeros((1, 1), dtype)
    with pytest.raises(ValueError):
        drive_slew.run(previous, previous.astype(int), 1, 1, 1, -1, 1)
    with pytest.raises(ValueError):
        drive_slew.run(previous, previous, 2, np.finfo(dtype).max, 1, -1, 1)
    with pytest.raises(ValueError):
        drive_slew.run(previous, previous, 1, 1, -1, -1, 1, enabled=False)
