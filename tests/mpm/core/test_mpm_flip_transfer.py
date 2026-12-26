"""Scalar and analytic checks for the two-snapshot PIC/FLIP transfer.

The kernel cases exercise the same runtime ports and exact float32 cases at both NKI levels.
The compiled cases compile the runtime transfer for trn2 and inspect its compiler-simulated outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_flip_transfer.reference import Transfer, mpm_flip_transfer
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    offset = np.arange(count, dtype=dtype)[:, None, None]
    return dict(
        position=batch([[1, 3, 5], [-4, 0, 2], [6, -7, 8]]) + offset,
        velocity=batch([[3, 0, -2], [2, 4, 6], [-1, -3, 5]]) - offset,
        node_index=batch([[0, 1, 2], [2, 1, 1], [1, 0, 2]], np.int32),
        weight=batch([[.25, .5, .25], [.5, .125, .375], [.125, .75, .125]]),
        particle_valid=batch([True, True, True], bool),
        neighbor_valid=np.ones((count, 3, 3), bool),
        fixed=np.zeros((count, 3), bool),
        grid_mass=batch([1, 4, 2]),
        grid_velocity_before=batch([[1, 2, 3], [4, -2, 5], [-3, -4, 8]]) + offset,
        grid_velocity_after=batch([[-2, 2, 0], [1, 4, 7], [3, -1, 1]]) - offset,
        flip_ratio=batch([.25, .5, .875]),
        dt=(np.arange(count, dtype=dtype) % 4 + 1) / 16,
    )


def _scalar(position, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
            grid_mass, grid_velocity_before, grid_velocity_after, flip_ratio, dt):
    delta = np.zeros_like(grid_velocity_before)
    pic = np.zeros_like(velocity)
    change = np.zeros_like(velocity)
    speed, point = velocity.copy(), position.copy()
    updated = np.zeros_like(particle_valid)
    for env, node in np.ndindex(grid_mass.shape):
        if grid_mass[env, node] > 0:
            for axis in range(3):
                key = env, node, axis
                delta[key] = float(grid_velocity_after[key]) - float(grid_velocity_before[key])
    for env, particle in np.ndindex(particle_valid.shape):
        pair = env, particle
        if not particle_valid[pair] or fixed[pair]:
            continue
        for axis in range(3):
            total = increment = 0.0
            for slot in range(weight.shape[-1]):
                key = env, particle, slot
                if not neighbor_valid[key] or weight[key] == 0:
                    continue
                node = node_index[key]
                if grid_mass[env, node] <= 0:
                    continue
                updated[pair] = True
                final = float(grid_velocity_after[env, node, axis])
                initial = float(grid_velocity_before[env, node, axis])
                total += float(weight[key]) * final
                increment += float(weight[key]) * (final - initial)
            if updated[pair]:
                component = env, particle, axis
                pic[component], change[component] = total, increment
                fraction = float(flip_ratio[pair])
                mixed = total + fraction * (float(velocity[component]) + increment - total)
                speed[component] = mixed
                point[component] = float(position[component]) + float(dt[env]) * mixed
    return delta, pic, change, speed, point, updated


def _check(case):
    expected = _scalar(**case)
    for field in case.values():
        field.flags.writeable = False
    with np.errstate(all='raise'):
        result = mpm_flip_transfer(**case)
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('ratio', [0, 1, None])
def test_shared_and_repeated_nodes(dtype, count, ratio):
    case = _case(dtype, count)
    if ratio is not None:
        case['flip_ratio'].fill(ratio)
    result = _check(case)
    if ratio == 0:
        np.testing.assert_array_equal(result.velocity, result.pic_velocity)
    elif ratio == 1:
        np.testing.assert_array_equal(result.velocity, case['velocity'] + result.flip_delta)


@pytest.mark.parametrize('shift', [[0, 0, 0], [1, -3, 2]])
def test_constant_field(dtype, shift):
    case = _case(dtype)
    case['grid_velocity_before'][:] = [4, -1, 2]
    case['grid_velocity_after'][:] = np.array([4, -1, 2]) + shift
    result = _check(case)
    np.testing.assert_array_equal(result.pic_velocity, case['grid_velocity_after'])
    np.testing.assert_array_equal(result.flip_delta, np.broadcast_to(shift, result.velocity.shape))


def test_massless_and_missing_support(dtype):
    case = _case(dtype)
    case['grid_mass'][0, 1] = 0
    case['grid_velocity_before'][0, 1] = [np.inf, np.nan, -1000]
    case['grid_velocity_after'][0, 1] = [np.inf, 500, np.nan]
    case['node_index'][0, 1] = 1
    case['neighbor_valid'][0, 2] = False
    case['node_index'][0, 2] = -99
    result = _check(case)
    np.testing.assert_array_equal(result.updated, [[True, False, False]])
    np.testing.assert_array_equal(result.pic_velocity[0, 0], [.25, .25, .25])


def test_protected_particles_and_slots(dtype):
    case = _case(dtype, 129)
    case['fixed'][::2, 0] = True
    case['particle_valid'][1::2, 1] = False
    inactive = case['fixed'] | ~case['particle_valid']
    case['node_index'][inactive] = 999
    case['flip_ratio'][inactive] = np.nan
    case['velocity'][inactive] = [-0., -5., 6.]
    case['weight'][:, 2, 0] = 0
    case['neighbor_valid'][:, 2, 1] = False
    case['node_index'][:, 2, :2] = [-1, 99]
    case['dt'][0] = 0
    result = _check(case)
    for name in ('position', 'velocity'):
        assert getattr(result, name)[inactive].tobytes() == case[name][inactive].tobytes()


def test_empty_grid(dtype):
    case = _case(dtype)
    for name in ('grid_mass', 'grid_velocity_before', 'grid_velocity_after'):
        case[name] = case[name][:, :0]
    case['weight'].fill(0)
    assert not _check(case).updated.any()


def test_moving_wall(dtype):
    case = _case(dtype)
    initial = case['grid_velocity_before']
    mass = case['grid_mass']
    nodes = np.array([[[0, 1, 0], [0, 0, 0], [0, 2, 0]]], dtype=dtype)
    wall = np.array([[0, 1, 0]], dtype=dtype)
    zero = np.zeros(1, dtype=dtype)
    _, final, _, _ = mpm_grid_boundary(nodes, mass, mass[..., None] * initial, np.zeros_like(wall),
                                       wall, wall, zero, zero, np.array([True]))
    case['grid_velocity_after'] = final
    result = _check(case)
    np.testing.assert_array_equal(result.flip_delta, [[[0, 1.5, 0], [0, 1.5, 0], [0, .375, 0]]])


def test_reference_two_frames(dtype):
    first = _case(dtype, 7)
    state = _check(first)
    second = _case(dtype, 7)
    second['position'], second['velocity'] = state.position, state.velocity
    second['grid_velocity_before'] += dtype(3)
    second['grid_velocity_after'] *= dtype(-2)
    second['node_index'] = second['node_index'][..., ::-1]
    second['flip_ratio'][:] = [1, .25, 0]
    second['dt'] *= dtype(2)
    _check(second)


@pytest.mark.parametrize('index', [-1, 3])
def test_active_index_out_of_range(dtype, index):
    case = _case(dtype)
    case['node_index'][0, 0, 1] = index
    with pytest.raises(IndexError, match='active node'):
        mpm_flip_transfer(**case)


@pytest.mark.parametrize('fraction', [-.25, 1.25, np.nan])
def test_invalid_fraction(dtype, fraction):
    case = _case(dtype)
    case['flip_ratio'][0, 2] = fraction
    with pytest.raises(ValueError, match='FLIP fraction'):
        mpm_flip_transfer(**case)


def case(nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype=dtype), nenv, axis=0)

    env = np.arange(nenv, dtype=np.int32)
    offset = (env % 17).astype(np.float32)[:, None, None]
    nodes = batch([[0, 1, 1], [1, 2, 3], [3, 0, 2], [1, 0, 3], [2, 2, 2]], np.int32)
    nodes[:, 2, 1] = env % 4
    return dict(
        position=batch([[.75, 0, 0], [1, 4, -1], [3, 0, 1], [-0., 1, 5], [0, -2, 1]]),
        velocity=batch([[2, 1, -4], [3, -1, 7], [0, 2, 8], [-0., -5, 6], [3, 1, 4]]),
        node_index=nodes,
        weight=batch([[.5, .25, .25], [.25, .5, .25], [.75, -.25, .125], [1, 2, 3], [.5, .25, .25]]),
        particle_valid=batch([True, True, True, True, False], bool),
        neighbor_valid=np.ones_like(nodes, bool),
        fixed=batch([False, False, False, True, False], bool),
        grid_mass=batch([1, 2, 4, 8]),
        grid_velocity_before=batch([[1, 4, 3], [3, 0, 1], [6, 2, 4], [0, -1, 8]]) - offset,
        grid_velocity_after=batch([[2, 1, 3], [4, 3, -1], [2, -1, 5], [-3, 4, 2]]) + offset,
        flip_ratio=batch([0, 1, .375, .5, .75]),
        dt=((env % 4 + 1).astype(np.float32) / 8),
    )


def make_kernel(group=1):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.core.mpm_flip_transfer.kernel import build

    kernel = build(G=group, nnode=4, nparticle=5, nneighbor=3)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions["DMA"] == 18
    assert kernel.instructions["GpSimd"] == 7 * group
    assert kernel.writes == Transfer._fields
    return kernel


def check(kernel, launch, inputs):
    nenv = len(inputs["dt"])
    expected = mpm_flip_transfer(**inputs)
    data = SimpleNamespace(nenv=nenv, **inputs)
    size = 128 * kernel.G
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        rows = np.arange(batch * size, (batch + 1) * size)
        rows[rows >= nenv] = 0
        actual = launch(kernel, args)
        parts = []
        for name, result, reference in zip(kernel.writes, actual, expected, strict=True):
            target = reference[rows]
            if name == "updated":
                target = target[..., None].astype(np.int32)
            assert result.shape == (128, kernel.G, *target.shape[1:])
            flat = result.reshape(target.shape)
            np.testing.assert_array_equal(flat, target, strict=True, err_msg=name)
            if name in ("velocity", "position"):
                protected = ~expected.updated[rows]
                assert flat[protected].tobytes() == inputs[name][rows][protected].tobytes()
            parts.append(flat[:, 0].astype(bool) if name == "updated" else flat)
        batches.append(parts)
    assert len(batches) == (nenv + size - 1) // size
    return Transfer(*(np.concatenate(parts)[:nenv] for parts in zip(*batches, strict=True)))


def simulate(kernel, args):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only(), np.errstate(all="raise"):
        return kernel.simulate_batch(*args)


@pytest.fixture(scope="module")
def kernel():
    return make_kernel()


SCENARIOS = ("pic", "flip", "mixed", "unchanged", "massless", "inactive", "unsupported", "zero_dt",
             "cancellation", "zero_weight", "negative_mass", "constant")


def scenario(kernel, launch, mode):
    inputs = case(1 if mode in ("pic", "flip") else 7)
    if mode in ("pic", "flip"):
        inputs["flip_ratio"].fill(float(mode == "flip"))
    elif mode == "unchanged":
        inputs["grid_velocity_after"][:] = inputs["grid_velocity_before"]
    elif mode == "massless":
        inputs["grid_mass"][:, 1] = 0
        inputs["grid_velocity_before"][:, 1] = [np.inf, np.nan, 4]
        inputs["grid_velocity_after"][:, 1] = [np.inf, -5, np.nan]
    elif mode == "inactive":
        inputs["node_index"][:, 3:] = [-1, 999, -10]
        inputs["weight"][:, 3:] = np.nan
        inputs["flip_ratio"][:, 3:] = np.nan
        inputs["neighbor_valid"][:, 1, 2] = False
        inputs["node_index"][:, 1, 2] = 500
        inputs["weight"][:, 1, 2] = np.nan
    elif mode == "unsupported":
        inputs["grid_mass"][::2] = 0
        inputs["neighbor_valid"][1::2] = False
        inputs["flip_ratio"].fill(np.nan)
    elif mode == "zero_dt":
        inputs["dt"].fill(0)
    elif mode == "cancellation":
        inputs["weight"][:, 0] = [0, 1, -1]
    elif mode == "zero_weight":
        inputs["weight"][:, 1] = [-0., 0., -0.]
        inputs["node_index"][:, 1] = [-1, 99, 4]
    elif mode == "negative_mass":
        inputs["grid_mass"][::2, 2] = -2
    elif mode == "constant":
        inputs["grid_velocity_before"][:] = [2, 4, -3]
        inputs["grid_velocity_after"][:] = [1, 5, 0]
    result = check(kernel, launch, inputs)
    if mode in ("pic", "flip", "mixed"):
        np.testing.assert_array_equal(result.pic_velocity[0, 0], [3, 2, 1])
        np.testing.assert_array_equal(result.flip_delta[0, 0], [1, 0, -1])
        np.testing.assert_array_equal(result.velocity[0, 0], [3, 1, -5] if mode == "flip" else [3, 2, 1])
    if mode == "cancellation":
        assert result.updated[:, 0].all()
        assert not result.pic_velocity[:, 0].any()


SWITCHES = ("weight", "flip_ratio", "neighbor_valid", "grid_mass", "node_index", "fixed", "particle_valid")


def switch(kernel, launch, field):
    inputs = case(129 if field == "node_index" else 7)
    first = check(kernel, launch, inputs)
    target = inputs[field][-1]
    if field == "weight":
        target[0, 0] = .125
    elif field == "flip_ratio":
        target[0] = .75
    elif field == "neighbor_valid":
        target[0, 1] = False
    elif field == "grid_mass":
        target[1] = 0
    elif field == "node_index":
        target[0, 1] = 3
    elif field == "fixed":
        target[3] = False
    elif field == "particle_valid":
        target[4] = True
    second = check(kernel, launch, inputs)
    changed = np.any(first.velocity != second.velocity, axis=(1, 2))
    np.testing.assert_array_equal(np.flatnonzero(changed), [len(first.velocity) - 1])


def two_frames(kernel, launch):
    inputs = case(129)
    first = check(kernel, launch, inputs)
    assert inputs["position"][0, 0, 0] < 1 < first.position[0, 0, 0] < 2
    inputs.update(position=first.position, velocity=first.velocity)
    inputs["node_index"][:, 0] = [1, 2, 2]
    inputs["weight"][:, 0] = [.875, .0625, .0625]
    inputs["grid_velocity_before"] += 3
    inputs["grid_velocity_after"] *= -2
    inputs["flip_ratio"][:, :3] = [1, .25, 0]
    inputs["dt"] *= 2
    second = check(kernel, launch, inputs)
    np.testing.assert_array_equal(second.velocity[:, 0], first.velocity[:, 0] + second.flip_delta[:, 0])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("mode", SCENARIOS)
def test_transfer(kernel, mode):
    scenario(kernel, simulate, mode)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("field", SWITCHES)
def test_runtime_switch(kernel, field):
    switch(kernel, simulate, field)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_two_frames(kernel):
    two_frames(kernel, simulate)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_group_isolation():
    check(make_kernel(2), simulate, case(257))


@pytest.fixture
def compiled(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support.compiled import compile_trn2, instruction_counts

    def launch(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert instruction_counts(folder)["GATHER"] == 7 * kernel.G
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("mode", SCENARIOS)
def test_compiled_transfer(kernel, compiled, mode):
    scenario(kernel, compiled, mode)


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("field", SWITCHES)
def test_compiled_runtime_switch(kernel, compiled, field):
    switch(kernel, compiled, field)


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_compiled_two_frames(kernel, compiled):
    two_frames(kernel, compiled)
