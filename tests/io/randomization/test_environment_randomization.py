"""Independent scalar replay and public state exchange for batched resets."""

import numpy as np
import pytest

from neuron_sim.io.randomization.environment_randomization import randomize_initial_state
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body><freejoint/><geom size=".1"/></body>
    <body><joint type="ball"/><geom size=".1"/></body>
    <body><joint type="hinge" ref=".25" range="-.5 .75"/><geom size=".1"/></body>
    <body><joint type="slide" ref="-.125"/><geom size=".1"/></body>
    <body><joint type="hinge"/><geom size=".1"/></body>
  </worldbody>
</mujoco>
"""
RANGES = {('qpos', 2): (-1., 1.), ('qvel', 2): (-2., .5),
          ('qpos', 3): (-.2, .4), ('qvel', 3): (-2., .5)}
SEED = 0xf1234567


@pytest.fixture(scope='module')
def model():
    return loader.put_model(loader.compile_source(XML))


def inputs(size, dtype):
    sim = Sim(XML, nenv=size, dtype=dtype)
    rows = np.arange(size)
    state = sim.read('qpos', 'qvel')
    state['qvel'][:] = (rows[:, None] - 3) / 16
    state['qpos'][:, 11] += (rows % 3) / 16
    return dict(**state, seed=SEED, env_ids=0xffffffff - rows * 103,
                reset_counts=rows**2 + 7, ranges=RANGES)


def scalar_unit(seed, identity, count, stream):
    value = 2654435769
    for word in (seed, identity, count, stream):
        value ^= int(word)
        for shift, multiplier in ((16, 2246822507), (13, 3266489909)):
            value = ((value ^ (value >> shift)) * multiplier) % (1 << 32)
        value ^= value >> 16
    return (value // 256) / 16777216


def reference(qpos, qvel, seed, env_ids, reset_counts, ranges, selected=None):
    result = {'qpos': qpos.copy(), 'qvel': qvel.copy()}
    cast = qpos.dtype.type
    for row, (identity, count) in enumerate(zip(env_ids, reset_counts, strict=True)):
        if selected is not None and not selected[row]:
            continue
        for field, joint, column, stream in (('qpos', 2, 11, 4), ('qvel', 2, 9, 5),
                                             ('qpos', 3, 12, 6), ('qvel', 3, 10, 7)):
            base = result[field][row, column]
            low, high = map(cast, ranges[field, joint])
            if stream == 4:
                low, high = max(low, cast(-.5) - base), min(high, cast(.75) - base)
            unit = cast(scalar_unit(seed, identity, count, stream))
            result[field][row, column] = base + (low + (high - low) * unit)
    return result


def check(actual, expected):
    assert actual.keys() == expected.keys()
    for field, values in expected.items():
        np.testing.assert_array_equal(actual[field], values, strict=True)


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_scalar_replay(model, size, dtype):
    args = inputs(size, dtype)
    expected = reference(**args)
    check(randomize_initial_state(model, **args), expected)
    changed = dict(args, seed=0)
    check(randomize_initial_state(model, **changed), reference(**changed))
    check(randomize_initial_state(model, **args), expected)
    reordered = dict(args, ranges=dict(reversed(RANGES.items())))
    check(randomize_initial_state(model, **reordered), expected)
    single = dict(args, ranges={('qvel', 3): RANGES['qvel', 3]})
    partial = randomize_initial_state(model, **single)
    np.testing.assert_array_equal(partial['qvel'][:, 10], expected['qvel'][:, 10])
    np.testing.assert_array_equal(partial['qpos'], args['qpos'])


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('width', [3, 128, 129])
def test_reverse_split(model, size, width):
    args = inputs(size, np.float32)
    expected = reference(**args)
    for start in range(0, size, width):
        rows = np.arange(size)[::-1][start:start + width]
        batch = {key: value[rows] if isinstance(value, np.ndarray) else value for key, value in args.items()}
        check(randomize_initial_state(model, **batch), {key: value[rows] for key, value in expected.items()})


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_last_reset(model, size, dtype):
    args = inputs(size, dtype)
    before = reference(**args)
    args['reset_counts'][-1] += 1
    after = reference(**args)
    actual = randomize_initial_state(model, **args)
    check(actual, after)
    for field in before:
        np.testing.assert_array_equal(actual[field][:-1], before[field][:-1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('selected', [np.zeros(7, dtype=bool), np.arange(7) % 3 == 0])
def test_selected_public_exchange(model, dtype, selected):
    sim = Sim(XML, nenv=7, dtype=dtype)
    args = inputs(7, dtype)
    sim.write(qpos=args['qpos'], qvel=args['qvel'], time=np.arange(7, dtype=dtype))
    baseline = sim.read('qpos', 'qvel', 'time')
    args.update(sim.read('qpos', 'qvel'), selected=selected)
    expected = reference(**args)
    sim.write(**randomize_initial_state(model, **args))
    check(sim.read('qpos', 'qvel', 'time'), dict(expected, time=baseline['time']))
    for field in expected:
        np.testing.assert_array_equal(args[field], baseline[field])


@pytest.mark.parametrize('bounds, target', [((0., 0.), .25), ((-.75, -.75), -.5), ((.5, .5), .75)])
def test_fixed_offsets(model, bounds, target):
    args = inputs(1, np.float32)
    args['ranges'] = {('qpos', 2): bounds}
    assert randomize_initial_state(model, **args)['qpos'][0, 11] == target


@pytest.mark.parametrize('change', [
    dict(seed=-1), dict(seed=2**32), dict(env_ids=[1.5]), dict(reset_counts=[-1]),
    dict(reset_counts=[1, 2]), dict(selected=[1]), dict(ranges={('qpos', 0): (0, 1)}),
    dict(ranges={('qvel', 1): (0, 1)}), dict(ranges={('qpos', -1): (0, 1)}),
    dict(ranges={('ctrl', 2): (0, 1)}), dict(ranges={('qpos', 2): (1, 2)}),
    dict(ranges={('qvel', 2): (1, -1)}), dict(ranges={('qvel', 2): (0, np.inf)}),
])
def test_invalid_inputs(model, change):
    with pytest.raises(ValueError):
        randomize_initial_state(model, **(inputs(1, np.float64) | change))
