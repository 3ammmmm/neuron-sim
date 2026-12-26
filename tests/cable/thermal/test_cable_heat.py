"""Closed-form exchange and an independent dense thermal network.

Compare both physical execution paths with independent float32 heat trajectories.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_heat.reference import run
from neuron_sim.cable.thermal.cable_heat.reference import run as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

PAIR = np.array([[0, 1]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, reference, scale=None):
    expected = np.asarray(reference, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def pair(dtype):
    return np.array([[[0, 0, 0], [0, 2, 0]]], dtype)


@pytest.mark.parametrize('steps', [1, 2, 8])
def test_exchange(dtype, steps):
    result = run(pair(dtype), PAIR, [[12, 4]], 2, 2, 2, 0.5, steps)
    factor = 1 - 0.5 / steps
    offset = 4 * factor**steps
    flow = 16 * factor**(steps - 1)
    np.testing.assert_array_equal(result.node_capacity, [[4, 4]])
    reference_check(result.temperature, [[8 + offset, 8 - offset]])
    reference_check(result.conduction, [[[-flow, flow]]])
    reference_check(result.edge_temperature, [[8]])
    reference_check(result.net_heat, [0], 4 * (12 + 4 + 8 + offset + 8 - offset))
    reference_check(result.edge_heat, [[0]], 4 * (12 + 4 + 8 + offset + 8 - offset))
    for value in (result.fixed_flux, result.surface_loss):
        np.testing.assert_array_equal(value, 0)


def test_thermostat(dtype):
    result = run(pair(dtype), PAIR, [8, 0], 1, 4, 1, 0.5, 2, fixed=[True, False])
    np.testing.assert_array_equal(result.temperature, [[8, 6]])
    np.testing.assert_array_equal(result.fixed_flux, [[8, 0]])
    np.testing.assert_array_equal(result.fixed_heat, [[6, 0]])
    np.testing.assert_array_equal(result.net_heat, [6])


@pytest.mark.parametrize('ambient', [2, 10])
def test_circular_surface(dtype, ambient):
    result = run(pair(dtype), PAIR, [6, 6], np.pi, 0, 2, 0.25, transfer=2, ambient=ambient)
    reference_check(result.surface_loss, [[8 * np.pi * (6 - ambient)]])
    reference_check(result.temperature, [[(6 + ambient) / 2] * 2])
    reference_check(result.net_heat, [2 * np.pi * (ambient - 6)])


def test_local_sources(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 2]]], dtype)
    result = run(position, np.array([[1, 2], [0, 1]]), 0, [2, 1], 0, [1, 4], 2,
                 edge_source=[3, 0], node_source=[0, -2, 0])
    np.testing.assert_array_equal(result.node_capacity, [[2, 4, 2]])
    np.testing.assert_array_equal(result.node_source, [[0, 4, 6]])
    np.testing.assert_array_equal(result.temperature, [[0, 2, 6]])
    np.testing.assert_array_equal(result.edge_heat, [[16, 4]])
    np.testing.assert_array_equal(result.net_heat, [20])


@pytest.mark.parametrize('zero', ['length', 'capacity', 'area', 'dt'])
def test_no_response(dtype, zero):
    position = pair(dtype)
    if zero == 'length':
        position.fill(0)
    with np.errstate(all='raise'):
        result = run(position, PAIR, [2, 4], int(zero != 'area'), 4, int(zero != 'capacity'),
                     int(zero != 'dt'), node_source=[1, 3], edge_source=2, transfer=1)
    np.testing.assert_array_equal(result.temperature, [[2, 4]])
    np.testing.assert_array_equal(result.net_heat, 0)
    if zero in ('length', 'area'):
        np.testing.assert_array_equal(result.node_source, [[1, 3]])
        np.testing.assert_array_equal(result.conduction, 0)
        np.testing.assert_array_equal(result.surface_loss, 0)
    if zero == 'capacity':
        np.testing.assert_array_equal(result.node_capacity, 0)
        np.testing.assert_array_equal(result.conduction, [[[4, -4]]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('closed', [True, False])
def test_dense_network(dtype, nenv, closed):
    rng = np.random.default_rng(2409)
    edges = np.array([[3, 1], [2, 0], [1, 2], [4, 2]])
    position = rng.uniform(-0.25, 0.25, (nenv, 6, 3)).astype(dtype)
    position[:, :, 0] += np.array([0, 2, 1, 3, 2, 0], dtype)
    initial = rng.uniform(-1, 1, (nenv, 6)).astype(dtype)
    area, conductivity, capacity, perimeter = rng.uniform(0.5, 1.5, (4, nenv, 4)).astype(dtype)
    transfer, ambient, source = rng.uniform(0, 1, (3, nenv, 4)).astype(dtype) * (not closed)
    local = rng.uniform(-1, 1, initial.shape).astype(dtype) * (not closed)
    local[:, 5] = 0
    fixed = (rng.random(initial.shape) < 0.3) & (not closed)
    fixed[:, 5] = True
    result = run(position, edges, initial.copy(), area, conductivity, capacity, 0.125, 4, transfer,
                 ambient, source, local, fixed, perimeter)
    assert all(value.dtype == dtype for value in result)
    np.testing.assert_array_equal(result.temperature[fixed], initial[fixed])
    np.testing.assert_array_equal(result.fixed_flux[~fixed], 0)
    np.testing.assert_array_equal(result.fixed_heat[~fixed], 0)
    incidence = np.eye(6)[edges[:, 0]] - np.eye(6)[edges[:, 1]]
    average = abs(incidence) / 2
    for env in range(nenv):
        length = np.linalg.norm(incidence @ position[env], axis=1)
        volume = length * area[env]
        mass = average.T @ (volume * capacity[env])
        heating = average.T @ (source[env] * volume) + local[env]
        axial = np.diag(conductivity[env] * volume / length**2)
        surface = length * perimeter[env] * transfer[env]
        matrix = incidence.T @ axial @ incidence + np.diag(average.T @ surface)
        rhs = heating + average.T @ (surface * ambient[env])
        state = initial[env].astype(float)
        thermostat = np.zeros(6)
        free = ~fixed[env]
        external = 0.0
        for _ in range(4):
            rate = rhs - matrix @ state
            reaction = np.where(fixed[env], -rate, 0)
            thermostat += reaction / 32
            loss = surface * (average @ state - ambient[env])
            flux = axial @ incidence @ state
            external += (heating.sum() - loss.sum() + reaction.sum()) / 32
            state[free] += rate[free] / (32 * mass[free])
        reference_check(result.node_capacity[env], mass)
        reference_check(result.node_source[env], heating)
        reference_check(result.temperature[env], state)
        reference_check(result.edge_temperature[env], average @ state)
        reference_check(result.conduction[env], np.column_stack((-flux, flux)))
        reference_check(result.surface_loss[env], loss)
        reference_check(result.fixed_flux[env], reaction)
        reference_check(result.fixed_heat[env], thermostat)
        reference_check(result.edge_heat[env], volume * capacity[env] * (average @ (state - initial[env])))
        stored = mass @ (result.temperature[env].astype(float) - initial[env])
        scale = mass @ (abs(state) + abs(initial[env]))
        reference_check(result.net_heat[env], external, scale)
        reference_check(np.asarray(stored, dtype), external, scale)


@pytest.fixture(params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    if request.param == 'nki':
        return lambda kernel, args, tag: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    compiler._compile_bir_to_neff = observe

    def compiled(kernel, args, tag):
        folder = tmp_path / tag
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        return outputs

    return compiled


def execute(kernel, data, launch, frame):
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        outputs = launch(kernel, args, f'{frame}-{index}')
        rows = []
        for name, array in zip(kernel.output_names, outputs, strict=True):
            shape = getattr(data, name).shape[1:]
            assert array.dtype == (np.int32 if name in ('active', 'edge_valid') else np.float32)
            assert array.shape == (128, kernel.G, *shape, *(1,) * (2 - len(shape)))
            rows.append(array.reshape(128 * kernel.G, *shape))
        batches.append(rows)
    return {name: np.concatenate(parts)[:data.nenv]
            for name, parts in zip(kernel.output_names, zip(*batches, strict=True), strict=True)}


def kernel_check(actual, expected, data, edges):
    valid = (data.position[:, edges[:, 0]] != data.position[:, edges[:, 1]]).any(axis=-1)
    active = ~data.fixed & (expected.node_capacity > 0)
    np.testing.assert_array_equal(actual['edge_valid'], valid.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual['active'], active.astype(np.int32), strict=True)
    held = ~active | (data.dt == 0)
    np.testing.assert_array_equal(actual['temperature'][held].view(np.uint32), data.temperature[held].view(np.uint32))
    for name in ('fixed_flux', 'fixed_heat'):
        np.testing.assert_array_equal(actual[name][~data.fixed], 0)
    for name in ('conduction', 'surface_loss', 'edge_heat'):
        np.testing.assert_array_equal(actual[name][~valid], 0)
    for name, target in expected._asdict().items():
        value = actual[name]
        assert target.shape == value.shape and target.dtype == value.dtype == np.float32
        target = target.astype(np.float64)
        ratio = abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], target[worst], ratio[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7])
@pytest.mark.parametrize('case', ['exchange', 'cooling', 'junction', 'degenerate', 'zero_capacity', 'zero_dt',
                                  'moving_source', 'switch'])
def test_thermal_frames(launch, case, nenv):
    thermal_frames(launch, case, nenv)


@pytest.mark.simulator
def test_tail_129(launch):
    thermal_frames(launch, 'junction', 129)


def thermal_frames(launch, case, nenv):
    from neuron_sim.cable.thermal.cable_heat import kernel as cable_heat

    edges = np.array([[0, 1], [1, 2], [2, 3]])
    if case == 'junction':
        edges = np.array([[2, 1], [1, 0], [1, 3], [0, 1]])
    position = np.broadcast_to(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [2, 1, 1], [3, 0, 0]], np.float32),
                               (nenv, 5, 3)).copy()
    if case == 'degenerate':
        position[::2, 2] = position[::2, 1]
    rng = np.random.default_rng(124)
    temperature = rng.uniform(-2, 3, (nenv, 5)).astype(np.float32)
    temperature[-1, :4] = [4, -1, 2, 0]
    area = rng.uniform(.5, 1.5, (nenv, len(edges))).astype(np.float32)
    if case == 'cooling':
        area[::2, 0] = 0
    fixed = np.zeros_like(temperature, bool)
    fixed[::2, 4] = True
    source = np.zeros_like(temperature)
    source[:, 4] = 2
    edge_source = np.zeros_like(area)
    options = dict(position=position, edges=edges, area=area, conductivity=.75, heat_capacity=1.5,
                   dt=0 if case == 'zero_dt' else .125, substeps=1 if case == 'cooling' else 4,
                   transfer=0 if case == 'exchange' else .125, ambient=.5, node_source=source,
                   edge_source=edge_source, fixed=fixed, perimeter=None if case == 'cooling' else 2.)
    if case == 'zero_capacity':
        options['heat_capacity'] = [0, 0, 1]
        source[:, 1] = -3
    if case == 'junction':
        fixed[::2, 1] = True
        edge_source[-1, 2] = 4
    kernel = cable_heat.build(5, edges, options['substeps'])
    state = temperature
    for frame in range(3 if case in ('moving_source', 'switch') else 1):
        if case == 'moving_source':
            edge_source.fill(0)
            source.fill(0)
            edge_source[:, frame] = 2
            source[-1, 3 - frame] = -1
        if case == 'switch':
            fixed.fill(False)
            fixed[:, 3 if frame == 1 else 0] = True
        data = cable_heat.pack(temperature=state, **options)
        expected = reference(temperature=temperature, **options)
        actual = execute(kernel, data, launch, frame)
        kernel_check(actual, expected, data, edges)
        state, temperature = actual['temperature'], expected.temperature


@pytest.mark.simulator
def test_isolated(launch):
    from neuron_sim.cable.thermal.cable_heat import kernel as cable_heat

    edges = np.empty((0, 2), np.int32)
    options = dict(position=np.zeros((7, 2, 3), np.float32), edges=edges, temperature=[1, 2], area=1,
                   conductivity=1, heat_capacity=1, dt=.25, substeps=3, node_source=[1, -2], fixed=[True, False])
    data = cable_heat.pack(**options)
    kernel = cable_heat.build(2, edges, 3)
    actual = execute(kernel, data, launch, 0)
    expected = reference(**options)
    for name, target in expected._asdict().items():
        if target.size:
            np.testing.assert_array_equal(actual[name], target, strict=True)
        else:
            assert name not in actual
    np.testing.assert_array_equal(actual['active'], 0)


@pytest.mark.simulator
def test_nki_public_exchange():
    from neuron_sim.cable.thermal.cable_heat import kernel as cable_heat

    position = np.array([[[0, 0, 0], [0, 2, 0]]], np.float32)
    result = cable_heat.run(position, np.array([[0, 1]]), [12, 4], 2, 2, 2, .5, 2)
    np.testing.assert_array_equal(result.temperature, [[10.25, 5.75]])
    np.testing.assert_array_equal(result.conduction, [[[-12, 12]]])
    np.testing.assert_array_equal(result.net_heat, [0])
