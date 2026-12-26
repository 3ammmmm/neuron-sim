"""SPH pressure step against an independent directed all-pairs Poly6 reference, then the kernel.

The kernel cases exercise the complete device path against the float32 reference; the compiled cases add
trn2 compilation and compiler-side simulation of every physical batch.
"""

import math
import re
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_pressure_step.reference import sph_pressure_step


def _reference_scene(dtype, nenv=1, size=4):
    rng = np.random.default_rng(801)
    shape = (nenv, size)
    return dict(pos=rng.uniform(-0.3, 0.3, (*shape, 3)).astype(dtype),
                vel=rng.normal(size=(*shape, 3)).astype(dtype),
                mass=rng.uniform(0.5, 3, shape).astype(dtype),
                neighbor_valid=np.ones((*shape, size), bool), smoothing_length=dtype(1),
                reference_density=rng.uniform(1, 9, shape).astype(dtype),
                pressure_coefficient=rng.uniform(0.5, 4, shape).astype(dtype),
                external_force=rng.normal(size=(*shape, 3)).astype(dtype),
                dt=np.linspace(0.01, 0.05, nenv, dtype=dtype), valid=np.ones(shape, bool), eos='linear')


def _reference(pos, vel, mass, neighbor_valid, smoothing_length, reference_density,
               pressure_coefficient, external_force, dt, valid, eos):
    """Compute each endpoint independently, rounding scalar operations to state precision."""
    dtype = pos.dtype.type
    nenv, size = mass.shape
    radius = dtype(smoothing_length)
    norm = dtype(315 / (64 * math.pi)) / (radius * radius * radius)
    rest = np.broadcast_to(dtype(reference_density), mass.shape)
    stiffness = np.broadcast_to(dtype(pressure_coefficient), mass.shape)
    applied = np.broadcast_to(external_force, pos.shape)
    steps = np.broadcast_to(dtype(dt), (nenv,))
    bad = valid & (~np.isfinite(mass) | (mass <= 0))
    edges = list(combinations(range(size), 2))
    pair = np.tile(np.array(edges, np.int32).reshape(-1, 2), (nenv, 1, 1))
    enabled = np.zeros(pair.shape[:2], bool)
    gradients = np.zeros((*enabled.shape, 3), dtype)
    forces = np.zeros((*pair.shape, 3), dtype)
    neighbors = np.zeros_like(neighbor_valid)
    density = np.zeros_like(mass)
    pressure = np.zeros_like(mass)
    count = np.zeros(mass.shape, np.int32)
    net = np.zeros_like(pos)
    total = np.zeros_like(pos)
    result_pos, result_vel = pos.copy(), vel.copy()
    for env in range(nenv):
        particles = [idx for idx in range(size) if valid[env, idx] and not bad[env, idx]]
        derivative = {}
        for src in particles:
            contributions = []
            for dst in particles:
                if src != dst and not (neighbor_valid[env, src, dst] or neighbor_valid[env, dst, src]):
                    continue
                offset = pos[env, src] - pos[env, dst]
                dist2 = sum(value * value for value in offset)
                if dist2 >= radius * radius:
                    continue
                neighbors[env, src, dst] = True
                base = 1 - dist2 / (radius * radius)
                contributions.append(norm * (base * base * base) * mass[env, dst])
                derivative[src, dst] = (-6 * norm / (radius * radius)) * (base * base) * offset
            key = env, src
            density[key] = sum(sorted(contributions))
            pressure[key] = stiffness[key] * (density[key] - rest[key])

        for src in particles:
            key = env, src
            for dst in particles:
                if src == dst or not neighbors[env, src, dst]:
                    continue
                edge = tuple(sorted((src, dst)))
                slot = edges.index(edge)
                enabled[env, slot] = True
                if src < dst:
                    gradients[env, slot] = derivative[src, dst]
                coeff = sum(pressure[env, idx] / (density[env, idx] * density[env, idx]) for idx in edge)
                endpoint = -mass[key] * mass[env, dst] * coeff * derivative[src, dst]
                forces[env, slot, edge.index(src)] = endpoint
                net[key] += endpoint
                count[key] += 1
            total[key] = net[key] + applied[key]
            result_vel[key] += steps[env] * (total[key] / mass[key])
            result_pos[key] += steps[env] * result_vel[key]
    return dict(neighbor_valid=neighbors, density=density, pressure=pressure, pair=pair,
                pair_valid=enabled, grad_i=gradients, pair_force=forces, force=net, count=count,
                total_force=total, pos=result_pos, vel=result_vel, bad_mass=bad)


def _reference_check(data):
    expected = _reference(**data)
    with np.errstate(all='raise'):
        result = sph_pressure_step(**data)
    for field, values in expected.items():
        assert_array_equal(result[field], values, strict=True, err_msg=field)
    assert_array_equal(result['pair_force'][:, :, 0], -result['pair_force'][:, :, 1])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,size', [(1, 0), (1, 1), (1, 2), (7, 5), (129, 3)])
def test_full_cloud(dtype, nenv, size):
    data = _reference_scene(dtype, nenv, size)
    data['smoothing_length'] = dtype(1.375)
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = _reference_check(data)
    assert_array_equal(result['count'], size - 1)
    for name, value in before.items():
        assert_array_equal(data[name], value)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', ['upper', 'lower', 'both', 'none'])
def test_shared_neighbor(dtype, direction):
    data = _reference_scene(dtype)
    mask = data['neighbor_valid'][0]
    mask.fill(False)
    if direction in ('upper', 'both'):
        mask[0, 1:3] = True
    if direction in ('lower', 'both'):
        mask[1:3, 0] = True
    result = _reference_check(data)
    assert_array_equal(result['count'][0], [0] * 4 if direction == 'none' else [2, 1, 1, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_support(dtype):
    data = _reference_scene(dtype, size=5)
    data['pos'].fill(0)
    data['pos'][0, 2:, 0] = [np.nextafter(dtype(1), dtype(0)), 1, np.nextafter(dtype(1), dtype(2))]
    result = _reference_check(data)
    assert_array_equal(result['pair_valid'][0, :4], [True, True, False, False])
    assert_array_equal(result['pair_force'][0, 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rest', [0, 100])
def test_signed_pressure(dtype, rest):
    data = _reference_scene(dtype, size=2)
    data.update(reference_density=rest, pressure_coefficient=2, external_force=0, dt=0.125)
    data['pos'][0] = [[0, 0, 0], [0.5, 0, 0]]
    data['mass'][0] = [1, 3]
    data['vel'].fill(0)
    result = _reference_check(data)
    assert np.sign(result['force'][0, 0, 0]) == (-1 if rest == 0 else 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_bad_mass(dtype):
    data = _reference_scene(dtype, 7, 6)
    data['valid'][:, 0] = False
    data['valid'][1] = False
    data['mass'][:, :4] = [np.nan, np.inf, -1, 0]
    for field in ('pos', 'external_force', 'vel'):
        data[field][:, :4] = np.nan
    data['dt'][2] = 0
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_steps(dtype):
    data = _reference_scene(dtype, size=3)
    data.update(dt=0.25, external_force=0, reference_density=0, pressure_coefficient=0.125)
    data['pos'][0] = [[0, 0, 0], [0.75, 0, 0], [-1.25, 0, 0]]
    data['vel'][0] = [[0, 0, 0], [2, 0, 0], [2, 0, 0]]
    first = _reference_check(data)
    data.update(pos=first['pos'], vel=first['vel'])
    second = _reference_check(data)
    assert_array_equal(first['pair_valid'], [[True, False, False]])
    assert_array_equal(second['pair_valid'], [[False, True, False]])
    assert np.all(first['density'] != second['density'])


CASES = ('upper', 'lower', 'both', 'isolated', 'cutoff', 'coincident', 'disabled', 'bad_mass',
         'zero_dt', 'zero_pressure', 'tension', 'external', 'single', 'mixed', 'tail', 'two_frames', 'nonfinite')


def _kernel_scene(case):
    nenv = 129 if case == 'tail' else 1 if case in ('single', 'upper', 'two_frames') else 7
    size = 1 if case == 'single' else 4 if case in ('mixed', 'tail') else 3
    shape = nenv, size
    rng = np.random.default_rng(108)
    pos = rng.uniform(-.3, .3, (*shape, 3)).astype(np.float32)
    vel = rng.normal(size=pos.shape).astype(np.float32)
    mass = rng.uniform(.5, 2., shape).astype(np.float32)
    mask = np.ones((*shape, size), bool)
    valid = np.ones(shape, bool)
    rest = rng.uniform(1., 5., shape).astype(np.float32)
    stiffness = rng.uniform(.2, 1.5, shape).astype(np.float32)
    applied = rng.normal(size=pos.shape).astype(np.float32)
    dt = np.linspace(.01, .05, nenv, dtype=np.float32)
    radius = np.float32(1.)
    if case in ('upper', 'lower', 'both', 'isolated'):
        mask.fill(False)
        if case in ('upper', 'both'):
            mask[:, 0, 1:] = True
        if case in ('lower', 'both'):
            mask[:, 1:, 0] = True
    elif case == 'cutoff':
        pos.fill(0)
        pos[:, 1, 0] = np.nextafter(radius, np.float32(0))
        pos[:, 2, 0] = radius
    elif case == 'coincident':
        pos[:, 1] = pos[:, 0]
        stiffness[:, 0] = np.inf
        mask[:, 0, 2] = mask[:, 2, 0] = False
    elif case == 'disabled':
        valid[:, 1] = False
        valid[2] = False
        mass[:, 1] = np.nan
        pos[:, 1] = np.nan
        vel[:, 1] = np.inf
        rest[:, 1] = applied[:, 1, 0] = np.nan
    elif case == 'bad_mass':
        mass[:, 0] = [0, -1, np.inf, -np.inf, np.nan, 0, 2]
        pos[2, 0] = np.inf
        vel[4, 0] = np.nan
        valid[5, 0] = False
    elif case == 'zero_dt':
        dt[::2] = 0
        applied[0, 1] = [np.nan, np.inf, -np.inf]
    elif case == 'nonfinite':
        pos[1, 0, 0] = np.nan
        applied[3, 1] = [np.nan, np.inf, -np.inf]
        stiffness[5, 2] = np.nan
    elif case == 'zero_pressure':
        stiffness.fill(0)
        applied.fill(0)
    elif case == 'tension':
        rest.fill(8)
        radius = np.float32(1.375)
    elif case == 'external':
        mask.fill(False)
        vel.fill(0)
        applied[:] = [1, -2, 3]
    elif case in ('mixed', 'tail'):
        mask[:] = rng.integers(0, 2, mask.shape)
        valid[:] = rng.integers(0, 2, shape)
        valid[-1] = True
        mask[-1] = True
        mass[-2, 0] = np.inf
        valid[-2, 0] = True
        pos[-2, 0] = np.nan
        dt[::5] = 0
    elif case == 'two_frames':
        pos[0] = [[0, 0, 0], [.75, 0, 0], [-1.25, 0, 0]]
        vel[0] = [[0, 0, 0], [2, 0, 0], [2, 0, 0]]
        applied.fill(0)
        dt.fill(.25)
        rest.fill(0)
        stiffness.fill(.125)
    return dict(pos=pos, vel=vel, mass=mass, neighbor_valid=mask, smoothing_length=radius,
                reference_density=rest, pressure_coefficient=stiffness, external_force=applied,
                dt=dt, valid=valid, eos='linear')


def _kernel_check(actual, expected, data, label):
    active = data['valid'] & ~expected['bad_mass']
    stationary = ~active | (data['dt'][:, None] == 0)
    no_pair = ~expected['pair_valid']
    idle = (expected['count'] == 0) | (expected['pair_force'] == 0).all(axis=(1, 2, 3))[:, None]
    unforced = (expected['total_force'] == 0).all(axis=-1)
    exact = dict(density=~active, pressure=~active | (data['pressure_coefficient'] == 0),
                 force=idle, total_force=idle, pos=stationary, vel=stationary | unforced, grad_i=no_pair,
                 pair_force=no_pair | (expected['pair_force'] == 0).all(axis=(2, 3)))
    worst = (0., 'density', 0)
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        values = actual[name]
        if target.dtype.kind in 'bi':
            assert_array_equal(values, target.astype(np.int32), strict=True, err_msg=name)
            continue
        assert values.dtype == target.dtype == np.float32
        assert_array_equal(values[exact[name]], target[exact[name]], strict=True, err_msg=name)
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(values), finite, err_msg=name)
        assert_array_equal(values[~finite], target[~finite], strict=True, err_msg=name)
        if not target.size:
            continue
        reference = target[finite].astype(np.float64)
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = np.abs(values[finite] - reference) / (1 + np.abs(reference))
        env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        if ratio.max() > worst[0]:
            worst = ratio.max(), name, env
    summary = f'{label} ratio={worst[0]:.12g} field={worst[1]} env={worst[2]}'
    assert worst[0] <= 16 * np.finfo(np.float32).eps, summary
    assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])


def exercise(case, launch, group=1):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_pressure_step.kernel import build

    state = _kernel_scene(case)
    reference = state.copy()
    nenv, size = state['mass'].shape
    leaf = build(size, G=group)
    assert 0 < leaf.sbuf_peak <= CAPACITY
    assert leaf.instructions['DMA'] == len(leaf.reads) + len(leaf.output_names)
    assert set(leaf.reads) == state.keys() - {'eos'}
    for frame in range(2 if case == 'two_frames' else 1):
        with np.errstate(invalid='ignore'):
            expected = sph_pressure_step(**reference)
        data = SimpleNamespace(nenv=nenv, **state)
        data.smoothing_length = np.broadcast_to(state['smoothing_length'], (nenv,))
        batches = [launch(leaf, args, frame, index) for index, args in enumerate(leaf.batches(data))]
        width = 128 * group
        assert len(batches) == (nenv + width - 1) // width
        actual = {}
        for name, parts in zip(leaf.output_names, zip(*batches, strict=True), strict=True):
            target = expected[name]
            for tile in parts:
                assert tile.shape[:2] == (128, group)
                assert tile.dtype == (np.int32 if target.dtype.kind in 'bi' else np.float32)
            actual[name] = np.concatenate(parts).reshape(len(parts) * width, *target.shape[1:])[:nenv]
        for name in expected.keys() - actual.keys():
            assert not expected[name].size
            actual[name] = np.empty(expected[name].shape, np.int32 if name in ('pair', 'pair_valid') else np.float32)
        _kernel_check(actual, expected, state, f'{case} frame={frame} G={group}')
        if case in ('upper', 'lower', 'both'):
            assert_array_equal(actual['count'][0], [2, 1, 1])
        if case == 'cutoff':
            assert_array_equal(actual['pair_valid'][0], [1, 0, 1])
        if case == 'tail':
            assert actual['bad_mass'][127, 0] and np.all(actual['count'][128] == 3)
        if case == 'two_frames':
            assert_array_equal(actual['pair_valid'][0], [1 - frame, frame, 0])
            for inputs, result in ((state, actual), (reference, expected)):
                inputs.update(pos=result['pos'], vel=result['vel'], mass=inputs['mass'] * np.float32(1.25),
                              pressure_coefficient=inputs['pressure_coefficient'] * 2,
                              reference_density=inputs['reference_density'] + 1)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    exercise(case, lambda leaf, args, frame, index: leaf.simulate_batch(*args))


@pytest.mark.simulator
def test_partition_groups():
    exercise('tail', lambda leaf, args, frame, index: leaf.simulate_batch(*args), group=2)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,size', [(0, 3), (1, 0), (7, 1), (129, 2)])
def test_array_interface(nenv, size):
    from neuron_sim.sph.core.sph_pressure_step.kernel import run

    shape = nenv, size
    state = dict(pos=np.zeros((*shape, 3), np.float32), vel=np.ones((*shape, 3), np.float32),
                 mass=np.ones(shape, np.float32), neighbor_valid=np.ones((*shape, size), bool),
                 smoothing_length=1, reference_density=2, pressure_coefficient=np.ones(size, np.float32),
                 external_force=[0, 1, -2], dt=.125, valid=np.ones(shape, bool), eos='linear')
    actual = run(**state)
    expected = sph_pressure_step(**state)
    assert actual.keys() == expected.keys()
    for name in expected:
        assert_array_equal(actual[name], expected[name], strict=True, err_msg=name)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, tmp_path, monkeypatch):
    from neuronxcc.proto import ir_debug_info_pb2

    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(leaf, args, frame, index):
        folder = tmp_path / f'{frame}-{index}'
        folder.mkdir()
        neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert outputs is not None and len(outputs) == len(leaf.output_names)
        queues = {}
        for path in (folder / 'sg00').glob('debug_info_asm_*.dbg'):
            info = ir_debug_info_pb2.ir_debug_info.FromString(path.read_bytes())
            queues[path.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
        assert sum(queues.values()) > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert re.search(r'(\d+) DGE instructions were scanned', log) is not None
        assert re.search(r'DMA Ring Spill\s*│\s*(\S+)', log) is not None
        return outputs

    exercise(case, launch)
