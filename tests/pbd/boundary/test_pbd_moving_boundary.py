"""Closed-form moving-plane solutions and hand-computed shared-node sweeps, and physical batches of the
moving-plane kernel, before and after trn2 lowering.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_moving_boundary.reference import pbd_moving_boundary
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1, nodes=(0,), iterations=1):
    particles = (nenv, 2)
    slots = (nenv, len(nodes))
    normal = np.zeros((*slots, 3), dtype)
    normal[..., 2] = 1
    return dict(timestep=dtype(0.5), position=np.zeros((*particles, 3), dtype),
                velocity=np.zeros((*particles, 3), dtype), acceleration=np.zeros((*particles, 3), dtype),
                inv_mass=np.ones(particles, dtype), valid=np.ones(particles, bool), nodes=np.array(nodes, np.int32),
                plane_point=np.zeros_like(normal), normal=normal, plane_velocity=np.zeros_like(normal),
                compliance=np.zeros(slots, dtype), friction=np.zeros(slots, dtype),
                constraint_valid=np.ones(slots, bool), iterations=iterations)


def _run(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_moving_boundary(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    particle = data['position']
    scalar = data['compliance']
    vector = data['normal']
    for field, template in zip(result, (particle, particle, particle, scalar, scalar, vector, vector), strict=True):
        assert field.dtype == particle.dtype and field.shape == template.shape
        assert np.isfinite(field).all()
    return result


def _reference_compare(result, expected):
    dtype = result.position.dtype
    ratios = []
    for field, reference in zip(result, expected, strict=True):
        limit = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratios.append(np.max(np.abs(field - reference) / limit))
    assert max(ratios) <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 5])
def test_translating_planes(dtype, nenv, iterations):
    data = _reference_case(dtype, nenv, (1, 0), iterations)
    rng = np.random.default_rng(1701)
    for key in ('position', 'velocity', 'acceleration', 'plane_velocity'):
        data[key][:] = rng.uniform(-0.25, 0.25, data[key].shape)
    data['plane_point'][..., 2] = [0.875, 1]
    data['inv_mass'][:] = [2, 0.75]
    data['compliance'][:] = [0.125, 0]
    data['friction'][:] = [0.0625, 2]
    result = _run(data)

    start = data['position'].astype(float)
    speed = data['velocity'].astype(float) + 0.5 * data['acceleration'].astype(float)
    forecast = start + 0.5 * speed
    surface = data['plane_velocity'].astype(float)
    depth = [0.875, 1] + 0.5 * surface[..., 2] - forecast[:, ::-1, 2]
    load = depth / [1.25, 2]
    shift = 0.5 * (surface[..., :2] - speed[:, ::-1, :2])
    radius = load * [0.75 * 0.0625, 4]
    shift *= np.minimum(1, radius / np.linalg.norm(shift, axis=-1))[..., None]
    delta = np.empty_like(start)
    delta[..., :2] = shift
    delta[..., 2] = load * [0.75, 2]
    force = -4 * delta / np.array([0.75, 2])[:, None]
    tangent = -force / 4
    tangent[..., 2] = 0
    _reference_compare(result, (forecast, forecast + delta[:, ::-1], speed + 2 * delta[:, ::-1],
                                -load * [0.5, 0], load, tangent, force))


@pytest.mark.parametrize('mu,drag', [(0, 0), (0.5, 0.5), (1, 1), (2, 1)])
def test_inclined_conveyor(dtype, mu, drag):
    data = _reference_case(dtype, iterations=3)
    data['normal'][:] = data['plane_point'][:] = [3, 0, 4]
    data['plane_velocity'][:] = [8, 0, -6]
    data['friction'][:] = mu
    tangent = drag * np.array([4., 0., -3.])
    final = np.zeros((1, 2, 3))
    final[0, 0] = [3, 0, 4] + tangent
    _reference_compare(_run(data), (np.zeros_like(final), final, 2 * final, np.zeros((1, 1)), np.full((1, 1), 5.),
                                    tangent[None, None], -4 * final[:, :1]))


@pytest.mark.parametrize('iterations,loads,shift', [(1, [1, 2], 1), (2, [0, 3], 2), (5, [0, 3], 2)])
def test_shared_release(dtype, iterations, loads, shift):
    data = _reference_case(dtype, nodes=(0, 0), iterations=iterations)
    data['velocity'][0, 0] = [4, 0, 0]
    data['plane_point'][0, :, 2] = [1, 3]
    data['friction'][0] = [1, 0]
    result = _run(data)
    np.testing.assert_array_equal(result.position[0, 0], [shift, 0, 3])
    np.testing.assert_array_equal(result.velocity[0, 0], [2 * shift, 0, 6])
    np.testing.assert_array_equal(result.gap, [[2, 0]])
    np.testing.assert_array_equal(result.multiplier, [loads])
    np.testing.assert_array_equal(result.tangent_multiplier[0], [[shift - 2, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.boundary_reaction[0], [[4 * (2 - shift), 0, -4 * loads[0]],
                                                              [0, 0, -4 * loads[1]]])


def test_partial_unloading(dtype):
    data = _reference_case(dtype, nodes=(0, 0), iterations=2)
    data['velocity'][0, 0] = [4, 0, 0]
    data['plane_point'][0, :, 2] = [2, 3]
    data['compliance'][:] = 0.25
    data['friction'][0] = [1, 0]
    result = _run(data)
    np.testing.assert_array_equal(result.position[0, 0], [1.5, 0, 1.75])
    np.testing.assert_array_equal(result.gap, [[-0.25, -1.25]])
    np.testing.assert_array_equal(result.multiplier, [[0.5, 1.25]])
    np.testing.assert_array_equal(result.tangent_multiplier[0], [[-0.5, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.boundary_reaction[0], [[2, 0, -2], [0, 0, -5]])


def test_approach_and_separate(dtype):
    data = _reference_case(dtype, 3, iterations=4)
    small = np.finfo(dtype).eps
    data['position'][:, 0, 2] = 1
    data['plane_velocity'][:, 0, 2] = [2 - 2 * small, 2, 2 + 2 * small]
    result = _run(data)
    np.testing.assert_array_equal(result.gap[:, 0], [small, 0, 0])
    np.testing.assert_array_equal(result.multiplier[:, 0], [0, 0, small])
    np.testing.assert_array_equal(result.velocity[:, 0, 2], [0, 0, 2 * small])
    data.update(position=result.position, velocity=result.velocity, plane_point=data['plane_velocity'] * dtype(0.5))
    data['plane_velocity'][:] = [1, 0, -1]
    released = _run(data)
    assert np.all(released.gap > 0)
    assert released.position.tobytes() == released.predicted_position.tobytes()
    for field in released[4:]:
        assert field.tobytes() == np.zeros_like(field).tobytes()


@pytest.mark.parametrize('mode', ['fixed', 'invalid', 'disabled', 'empty', 'zero_rounds', 'separated'])
def test_no_response(dtype, mode):
    data = _reference_case(dtype, nodes=() if mode == 'empty' else (0,), iterations=0 if mode == 'zero_rounds' else 3)
    data['position'][0, 0] = [1, 2, -1]
    data['velocity'][0, 0] = [2, 0, 0]
    data['friction'][:] = 2
    if mode == 'fixed':
        data['inv_mass'][0, 0] = 0
    elif mode in ('invalid', 'disabled'):
        data['valid' if mode == 'invalid' else 'constraint_valid'][0, 0] = False
        data['normal'][:] = np.nan
    elif mode == 'separated':
        data['plane_velocity'][:] = [0, 0, -4]
    result = _run(data)
    expected = data['position'].copy()
    speed = data['velocity'].copy()
    if mode in ('fixed', 'invalid'):
        speed.fill(0)
    if mode == 'invalid':
        expected.fill(0)
    expected += dtype(0.5) * speed
    assert result.position.tobytes() == result.predicted_position.tobytes() == expected.tobytes()
    assert result.velocity.tobytes() == speed.tobytes()
    if mode != 'empty':
        assert result.gap.item() == {'invalid': 0, 'disabled': 0, 'separated': 1}.get(mode, -1)
    for field in result[4:]:
        assert field.tobytes() == np.zeros_like(field).tobytes()


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                       ('timestep', np.inf), ('normal', 0), ('friction', -1),
                                       ('nodes', 2), ('compliance', -1), ('plane_velocity', np.nan)])
def test_invalid_input(dtype, key, value):
    data = _reference_case(dtype)
    if isinstance(data[key], np.ndarray):
        data[key].fill(value)
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_moving_boundary(**data)


def _kernel_case(nenv, nodes, iterations):
    particles = (nenv, 2)
    slots = (nenv, len(nodes))
    normal = np.zeros((*slots, 3), np.float32)
    normal[..., 2] = 1
    return dict(timestep=np.float32(0.5), nodes=np.array(nodes, np.int32), iterations=iterations,
                position=np.zeros((*particles, 3), np.float32), velocity=np.zeros((*particles, 3), np.float32),
                acceleration=np.zeros((*particles, 3), np.float32), inv_mass=np.ones(particles, np.float32),
                valid=np.ones(particles, bool), normal=normal, plane_velocity=np.zeros_like(normal),
                plane_point=np.zeros_like(normal), constraint_valid=np.ones(slots, bool),
                compliance=np.zeros(slots, np.float32), friction=np.zeros(slots, np.float32))


def _check_float(actual, reference):
    reference = np.asarray(reference, float)
    ratio = np.abs(actual - reference) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference)))
    index = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (index, actual[index], reference[index], ratio.max())
    return ratio.max(), index[0]


def _check_gap(data, position, gap):
    active = data['constraint_valid'] & data['valid'][:, data['nodes']]
    reference = np.zeros(gap.shape, float)
    for env, slot in zip(*np.nonzero(active), strict=True):
        index = env, slot
        direction = data['normal'][index].astype(float)
        mujoco.mju_normalize3(direction)
        end = np.empty(3)
        mujoco.mju_addScl3(end, data['plane_point'][index].astype(float),
                          data['plane_velocity'][index].astype(float), float(data['timestep']))
        offset = np.empty(3)
        mujoco.mju_sub3(offset, position[env, data['nodes'][slot]].astype(float), end)
        reference[index] = mujoco.mju_dot3(offset, direction)
    _check_float(gap, reference)


def _kernel_compare(data, outputs):
    expected = pbd_moving_boundary(**data)
    active = data['constraint_valid'] & data['valid'][:, data['nodes']]
    dynamic = active & (data['inv_mass'][:, data['nodes']] > 0)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, mask in [('active', active), ('dynamic', dynamic)]:
        if mask.size:
            np.testing.assert_array_equal(outputs[name][..., 0], mask.astype(np.int32), strict=True)
    for name, target in zip(('predicted_position', 'projected_position', 'recovered_velocity', 'gap',
                             'multiplier', 'tangent_multiplier', 'boundary_reaction'), expected, strict=True):
        if not target.size:
            assert name not in outputs
            continue
        actual = outputs[name]
        if target.ndim == 2:
            actual = actual[..., 0]
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        assert np.isfinite(actual).all()
        if name in ('predicted_position', 'projected_position', 'recovered_velocity'):
            unchanged = fixed
        elif name == 'gap':
            unchanged = ~active
        else:
            unchanged = ~dynamic | (expected.multiplier == 0)
        assert actual[unchanged].tobytes() == target[unchanged].tobytes(), name
        _check_float(actual, target)
    if active.size:
        _check_gap(data, outputs['projected_position'], outputs['gap'][..., 0])
        double = {key: value.astype(float) if getattr(value, 'dtype', None) == np.float32 else value
                  for key, value in data.items()}
        precise = pbd_moving_boundary(**double)
        _check_gap(double, precise.position, precise.gap)


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()

    def execute(kernel, data, frame=0):
        nenv = len(data['position'])
        state = SimpleNamespace(nenv=nenv, **data)
        state.timestep = np.broadcast_to(data['timestep'], (nenv, 3))
        batches = []
        for batch, args in enumerate(kernel.batches(state)):
            if request.param == 'level1':
                result = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, result = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
                count = sum(int(cells[2]) for line in stats.splitlines()
                            if len(cells := line.split('│')) >= 3 and cells[2].strip().isdigit())
                assert count > 0
            assert len(result) == len(kernel.output_names)
            assert all(tile.shape[:2] == (128, kernel.G) for tile in result)
            batches.append(result)
        assert len(batches) == (nenv + 127) // 128
        outputs = {name: np.concatenate(parts)[:nenv, 0] for name, parts in
                   zip(kernel.output_names, zip(*batches, strict=True), strict=True)}
        _kernel_compare(data, outputs)
        return outputs

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('compliant', [False, True])
def test_shared_unload(run, compliant):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(1, (0, 0), 2)
    data['velocity'][0, 0, 0] = 4
    data['plane_point'][0, :, 2] = [2 if compliant else 1, 3]
    data['compliance'][:] = 0.25 if compliant else 0
    data['friction'][0, 0] = 1
    result = run(build(data['nodes'], 2, 2), data)
    _check_float(result['multiplier'][0, :, 0], [0.5, 1.25] if compliant else [0, 3])


@pytest.mark.simulator
def test_conveyor(run):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(7, (0,), 3)
    data['normal'][:] = data['plane_point'][:] = [3, 0, 4]
    data['plane_velocity'][:] = [8, 0, -6]
    data['friction'][:, 0] = [0, 0.125, 0.5, 0.75, 1, 1.5, 2]
    run(build(data['nodes'], 2, 3), data)


@pytest.mark.simulator
def test_oblique_shared_node(run):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(7, (1, 1), 3)
    data['timestep'] = np.float32(0.3)
    data['normal'][:] = [[1, 2, 3], [-2, 1, 1]]
    data['plane_point'][:] = [[0.1, 0.25, 0.3], [-0.4, 0.2, 0.1]]
    data['plane_velocity'][:] = [[0.2, 0, 0.4], [-0.25, 0.3, 0]]
    data['inv_mass'][:, 1] = np.linspace(0.5, 2, 7)
    data['velocity'][:, 1] = [0.3, -0.1, 0.2]
    data['compliance'][:] = [0.03, 0.07]
    data['friction'][:] = [0.1, 0.2]
    result = run(build(data['nodes'], 2, 3), data)
    assert np.all(result['multiplier'] > 0)


@pytest.mark.simulator
def test_tail_masks(run):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(129, (1, 0), 3)
    rng = np.random.default_rng(117)
    for name in ('position', 'velocity', 'acceleration', 'plane_velocity'):
        data[name][:] = rng.uniform(-0.25, 0.25, data[name].shape)
    data['plane_point'][..., 2] = [0.875, 1]
    data['inv_mass'][:] = [2, 0.75]
    data['compliance'][:] = [0.125, 0]
    data['friction'][:] = [0.0625, 2]
    data['inv_mass'][::5, 0] = 0
    data['valid'][1::7, 1] = False
    data['constraint_valid'][2::9, 1] = False
    data['normal'][~data['constraint_valid']] = np.nan
    data['position'][~data['valid']] = np.nan
    data['plane_point'][-1, 0, 2] = -1
    result = run(build(data['nodes'], 2, 3), data)
    assert result['gap'][-1, 0, 0] > 0 and result['active'][-1, 1, 0] == 0


@pytest.mark.simulator
def test_change_frame(run):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(7, (0,), 2)
    data['position'][:, 0, 2] = 1
    data['plane_velocity'][:, 0, 2] = [1, 2, 3, 4, 5, 6, 7]
    kernel = build(data['nodes'], 2, 2)
    first = run(kernel, data)
    _check_float(first['multiplier'][:, 0, 0], [0, 0, 0.5, 1, 1.5, 2, 2.5])
    data.update(position=first['projected_position'], velocity=first['recovered_velocity'],
                plane_point=data['plane_velocity'] * data['timestep'])
    data['plane_velocity'][:] = [0, 0, -1]
    second = run(kernel, data, 1)
    assert np.all(second['gap'] > 0)
    assert second['projected_position'].tobytes() == second['predicted_position'].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('nodes,iterations', [((0,), 0), ((), 3)])
def test_free_prediction(run, nodes, iterations):
    from neuron_sim.pbd.boundary.pbd_moving_boundary.kernel import build

    data = _kernel_case(7, nodes, iterations)
    data['acceleration'][:] = [1, 2, -3]
    data['inv_mass'][:, 1] = 0
    data['velocity'][:] = [1, 0, -2]
    result = run(build(nodes, 2, iterations), data)
    np.testing.assert_array_equal(result['projected_position'], result['predicted_position'])
