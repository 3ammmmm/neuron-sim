"""Independent slot expansion and grid angular impulse checks.

The kernel cases exercise both physical execution paths against all fields of the reference ledger.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_domain_transfer import reference as mpm_domain_transfer
from neuron_sim.mpm.core.mpm_angular_ledger.reference import mpm_angular_ledger


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, dtype=kind)[None], nenv, axis=0)

    position = batch([[0, 0, 0], [0.5, -0.25, 0], [0, 0.5, 0.25]])
    nodes = batch([[-1, 0, 0], [1, 0, 0], [0, -2, 0], [0, 2, 0], [0.5, 1, -1]])
    shift = (np.arange(nenv, dtype=dtype) % 11) / 8
    nodes[:, :, 2] += shift[:, None]
    position[:, :, 2] += shift[:, None]
    velocity = batch([[1, 2, -1], [0, -1, 0.5], [-1, 0, 2]])
    velocity[:, 0, 0] += np.arange(nenv, dtype=dtype) / 64
    material = batch([0, 1, 0], np.int32)
    material[1::2] = 1 - material[1::2]
    grid = np.zeros((nenv, 5, 3, 3), dtype=dtype)
    return dict(position=position, mass=batch([2, 1, 0.5]), velocity=velocity,
                affine=batch([[[1, 0, -1], [2, 0, 0.5], [0, -1, 1]]] * 3),
                valid=batch([True] * 3, bool), material=material,
                node_index=batch([[0, 1, 2, 3], [4, 0, 1, 4], [2, 4, 3, 1]], np.int32),
                weight=batch([[0.25] * 4, [0.125, 0.5, 0.25, 0.125], [0.25, 0.125, 0.25, 0.125]]),
                neighbor_valid=batch([[True] * 4] * 3, bool), node_position=nodes,
                grid_before=grid, grid_after=grid.copy(), reference=batch([0.25, -1, 0.5]),
                external_impulse=batch([[0, 0, 0], [1, -1, 0.25], [0, 0, 0]]))


def _expand(data):
    """Use the rounded inputs in double precision, never a fitted moment."""
    mass = data['mass'].astype(float)
    nodes = data['node_position'].astype(float)
    grid = np.zeros_like(data['grid_before'], dtype=float)
    names = ('first_moment', 'momentum', 'orbital', 'spin', 'offset', 'angular')
    terms = {name: np.zeros((*mass.shape, 3)) for name in names}
    terms['affine_moment'] = np.zeros((*mass.shape, 3, 3))
    for env, particle in np.ndindex(mass.shape):
        src = env, particle
        if not data['valid'][src] or mass[src] <= 0:
            continue
        phase = data['material'][src]
        center = data['position'][src].astype(float)
        speed = data['velocity'][src].astype(float)
        origin = data['reference'][env].astype(float)
        for slot, weight in enumerate(data['weight'][src]):
            if not data['neighbor_valid'][src][slot] or not weight > 0:
                continue
            node = data['node_index'][src][slot]
            point = nodes[env, node]
            displacement = point - center
            slope = data['affine'][src].astype(float) @ displacement
            amount = mass[src] * float(weight)
            local = amount * (speed + slope)
            grid[env, node, phase] += local
            terms['first_moment'][src] += amount * displacement
            terms['affine_moment'][src] += amount * np.outer(slope, displacement)
            terms['momentum'][src] += local
            terms['angular'][src] += np.cross(point - origin, local)
            terms['orbital'][src] += amount * np.cross(center - origin, speed)
            terms['spin'][src] += amount * np.cross(displacement, slope)
    terms['offset'] = terms['angular'] - terms['orbital'] - terms['spin']
    return terms, grid


def _balances(data, terms):
    before = data['grid_before'].astype(float)
    after = data['grid_after'].astype(float)
    start = data['reference'].astype(float)
    end = data.get('reference_after', start).astype(float)
    grouped = {}
    for name in ('momentum', 'orbital', 'spin', 'offset', 'angular'):
        grouped[name] = np.zeros_like(data['external_impulse'], dtype=float)
        for env, particle in np.ndindex(data['mass'].shape):
            if data['valid'][env, particle] and data['mass'][env, particle] > 0:
                grouped[name][env, data['material'][env, particle]] += terms[name][env, particle]
    grouped['momentum_before'] = before.sum(axis=1)
    grouped['momentum_after'] = after.sum(axis=1)
    for name in ('grid_before', 'grid_after', 'exchange'):
        grouped[name] = np.zeros_like(grouped['angular'])
    for env, node in np.ndindex(before.shape[:2]):
        point = data['node_position'][env, node].astype(float)
        incoming = before[env, node]
        outgoing = after[env, node]
        grouped['grid_before'][env] += np.cross(point - start[env], incoming)
        grouped['grid_after'][env] += np.cross(point - end[env], outgoing)
        grouped['exchange'][env] += np.cross(point - end[env], outgoing - incoming)
    grouped['transfer_error'] = grouped['grid_before'] - grouped['angular']
    grouped['residual'] = grouped['exchange'] - data['external_impulse']
    return grouped


def _check(data):
    terms, _ = _expand(data)
    grouped = _balances(data, terms)
    total = {name: array.sum(axis=1) for name, array in grouped.items()}
    result = mpm_angular_ledger(**data)
    maximum = 0.0
    for view, expected in zip(result, (terms, grouped, total), strict=True):
        assert set(view._fields) == set(expected)
        for name, target in expected.items():
            actual = getattr(view, name)
            assert actual.shape == target.shape and actual.dtype == data['mass'].dtype
            if actual.dtype == np.float64:
                np.testing.assert_array_equal(actual, target, err_msg=name)
            else:
                ratio = np.abs(actual - target) / ((1 + np.abs(target)) * 16 * np.finfo(np.float32).eps)
                assert np.all(ratio <= 1), (name, ratio.max())
                maximum = max(maximum, ratio.max())
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('flow', ['translation', 'rotation', 'shear', 'general'])
def test_slot_expansion(dtype, nenv, flow):
    data = _case(dtype, nenv)
    if flow == 'translation':
        data['affine'].fill(0)
        data['velocity'][:] = [1, 2, -1]
    elif flow == 'rotation':
        data['affine'][:] = [[0, -3, 2], [3, 0, -1], [-2, 1, 0]]
        data['velocity'][:] = np.cross(np.array([1, 2, 3], dtype=dtype), data['position'])
    elif flow == 'shear':
        data['affine'][:] = [[0, 2, 0], [0, 0, 0], [0, 0, 0]]
        data['velocity'].fill(0)
        data['velocity'][..., 0] = 2 * data['position'][..., 1]
    _, grid = _expand(data)
    data['grid_before'][:] = grid
    data['grid_after'][:] = grid
    result = _check(data)
    np.testing.assert_array_equal(result.by_material.transfer_error, 0)
    np.testing.assert_array_equal(result.particle.offset[:, 0], 0)
    if flow == 'shear':
        np.testing.assert_array_equal(result.particle.spin[:, 0, 2], -8)


def test_moving_reference_and_exchange(dtype):
    data = _case(dtype, 129)
    _, grid = _expand(data)
    data['grid_before'][:] = grid
    data['grid_before'][-1, 3, 2] = [1, 2, 3]
    data['grid_after'][:] = data['grid_before']
    data['grid_after'][:, 4, 0] += [2, 0, -1]
    data['grid_after'][:, 4, 1] -= [2, 0, -1]
    data['grid_after'][:, 2, 1] += [0, 1, 2]
    shift = np.arange(129, dtype=dtype)[:, None] / 128 * np.array([[1, -2, 3]], dtype=dtype)
    data['reference_after'] = data['reference'] + shift
    data['external_impulse'][:, 1] = np.cross(data['node_position'][:, 2] - data['reference_after'], [0, 1, 2])
    moving = _check(data)
    np.testing.assert_array_equal(moving.total.residual, 0)
    assert np.any(moving.by_material.residual[:, 0])
    assert np.any(moving.total.transfer_error[-1])
    data['reference'] = data.pop('reference_after')
    fixed = _check(data)
    for old, new, distance in ((moving.particle, fixed.particle, shift[:, None]),
                               (moving.by_material, fixed.by_material, shift[:, None]),
                               (moving.total, fixed.total, shift)):
        np.testing.assert_array_equal(new.angular, old.angular - np.cross(distance, old.momentum))
        np.testing.assert_array_equal(new.spin, old.spin)
    np.testing.assert_array_equal(moving.by_material.exchange, fixed.by_material.exchange)


def test_truncated_domain(dtype):
    position = np.array([[[-0.5, 0.5, 0.5]]], dtype=dtype)
    mass = np.array([[2]], dtype=dtype)
    velocity = np.array([[[0, 2, 1]]], dtype=dtype)
    valid = np.ones_like(mass, dtype=bool)
    shape = (3, 3, 3)
    transfer = mpm_domain_transfer.run(position, mass, velocity, valid, (0, 0, 0), 1, shape, 0)
    assert transfer.status.item() == mpm_domain_transfer.TRUNCATED
    nodes = np.indices(shape, dtype=dtype).reshape(3, -1).T
    result = mpm_angular_ledger(position, mass, velocity, np.zeros((1, 1, 3, 3), dtype=dtype), valid,
                                np.zeros((1, 1), dtype=int), transfer.node_index, transfer.weight,
                                transfer.neighbor_valid, nodes, transfer.grid_momentum, transfer.grid_momentum,
                                [0, 0, 0], np.zeros((1, 3), dtype=dtype))
    np.testing.assert_array_equal(result.total.offset, [[0, -1, 2]])
    np.testing.assert_array_equal(result.total.grid_before, [[-1, 0, 0]])
    np.testing.assert_array_equal(result.total.transfer_error, 0)
    np.testing.assert_array_equal(result.total.residual, 0)


def test_disabled_and_empty_support(dtype):
    data = _case(dtype, 7)
    data['valid'][0] = False
    data['mass'][1] = [0, -1, 0]
    data['weight'][2] = 0
    data['neighbor_valid'][3] = False
    data['node_index'][:4] = -1
    data['material'][:2] = -1
    data['affine'][:4] = np.nan
    data['velocity'][:4] = np.nan
    data['neighbor_valid'][4:, 0, 1] = False
    data['node_index'][4:, 0, 1] = 999
    data['weight'][4:, 0, 1] = np.nan
    data['grid_after'][0, 2, 1] = [2, -1, 1]
    for field in data.values():
        field.flags.writeable = False
    result = _check(data)
    for field in result.particle:
        np.testing.assert_array_equal(field[:4], 0)


def test_irregular_float32():
    data = _case(np.float32, 129)
    rng = np.random.default_rng(65)
    for field in ('affine', 'velocity', 'position', 'node_position', 'reference', 'grid_before', 'grid_after'):
        data[field][:] = rng.uniform(-0.5, 0.5, data[field].shape)
    data['weight'][:] = rng.uniform(0, 0.5, data['weight'].shape)
    _check(data)


def test_stationary_grid_moving_reference(dtype):
    data = _case(dtype, 7)
    data['grid_before'][:, 1, 0] = [1.1, -0.3, 2.7]
    data['grid_after'][:] = data['grid_before']
    data['reference_after'] = [-0.2, 0.7, 1.3]
    data['external_impulse'].fill(0)
    result = mpm_angular_ledger(**data)
    assert np.any(result.total.grid_after != result.total.grid_before)
    np.testing.assert_array_equal(result.by_material.exchange, 0)
    np.testing.assert_array_equal(result.total.residual, 0)


@pytest.mark.parametrize(('field', 'value'), [('node_index', -1), ('node_index', 5), ('material', -1), ('material', 3)])
def test_bad_active_index(dtype, field, value):
    data = _case(dtype)
    data[field].flat[0] = value
    with pytest.raises(IndexError):
        mpm_angular_ledger(**data)


def _inputs(case, nenv, seed):
    rng = np.random.default_rng(seed)
    phases = 1 if case == 'single' else 3

    def real(*tail):
        return rng.uniform(-.5, .5, (nenv, *tail)).astype(np.float32)

    before = real(5, phases, 3)
    data = dict(position=real(4, 3), mass=real(4) + .75, velocity=real(4, 3), affine=real(4, 3, 3),
                valid=np.ones((nenv, 4), bool), material=rng.integers(phases, size=(nenv, 4), dtype=np.int32),
                node_index=rng.integers(5, size=(nenv, 4, 4), dtype=np.int32), weight=real(4, 4) + .375,
                neighbor_valid=np.ones((nenv, 4, 4), bool), node_position=real(5, 3), grid_before=before,
                grid_after=before + real(5, phases, 3), reference=real(3), external_impulse=real(phases, 3))
    data['reference_after'] = data['reference'].copy()
    if case == 'rotation':
        data['node_position'][:, :4] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        data['position'].fill(0)
        data['velocity'].fill(0)
        data['mass'].fill(2)
        data['affine'][:] = [[0, -2, 0], [2, 0, 0], [0, 0, 0]]
        data['weight'].fill(.25)
        data['node_index'][:] = np.arange(4)
    elif case == 'shear':
        data['affine'][:] = [[0, 1.5, 0], [0, 0, 0], [0, 0, 0]]
        data['weight'].fill(.25)
    elif case == 'truncated':
        data['neighbor_valid'][:, :, 2:] = False
        data['weight'][:, 0, :2] = [.125, .25]
        data['node_index'][:, :, 2:] = -999
        data['weight'][:, 1, :2] = [-1, 0]
        data['node_index'][:, 1] = 999
        data['mass'][:, 2:] = [0, -1]
        data['material'][:, 1:] = -1
    elif case == 'moving':
        data['reference_after'] = real(3)
        data['grid_after'] = before.copy()
    elif case == 'reorder':
        data['material'][:] = [2, 0, 2, 1]
        data['material'][::2] = [1, 2, 1, 0]
    elif case == 'tail':
        data['reference_after'] = real(3)
        data['neighbor_valid'] = real(4, 4) > -.25
        data['valid'] = real(4) > -.25
        data['node_index'][~data['neighbor_valid']] = -1
    elif case == 'single':
        data['grid_before'] = before[:, :, 0]
        data['grid_after'] = data['grid_after'][:, :, 0]
        data['external_impulse'] = data['external_impulse'][:, 0]
    return data


def _compare(outputs, ledger, nenv):
    worst = 0.
    for section, actual, record in zip(ledger._fields, outputs, ledger, strict=True):
        assert actual.dtype == np.float32
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[nenv:], np.broadcast_to(actual[0], actual[nenv:].shape))
        start = 0
        for name, expected in zip(record._fields, record, strict=True):
            width = 9 if name == 'affine_moment' else 3
            value = actual[:nenv, :, start:start + width].reshape(expected.shape)
            start += width
            error = np.abs(value.astype(float) - expected)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(expected.astype(float)) + 1))
            assert ratio.max() <= 1, (section, name, ratio.max())
            worst = max(worst, ratio.max())
        assert start == actual.shape[-1]


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [('rotation', 1), ('shear', 7), ('truncated', 7), ('moving', 7),
                                            ('reorder', 7), ('tail', 129), ('single', 1), ('reuse', 7)])
def test_ledger(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.core.mpm_angular_ledger.kernel import build

    kernel = build(nparticle=4, nneighbor=4, nnode=5, nmaterial=1 if case == 'single' else 3)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 18
    if level == 'trn2':
        from tests.support.compiled import compile_trn2, instruction_counts

    for frame in range(2 if case in ('reuse', 'reorder') else 1):
        data = _inputs(case, nenv, 165)
        if frame and case == 'reuse':
            data['valid'].fill(False)
            data['node_index'].fill(-1)
            data['material'].fill(-1)
            for name in ('grid_before', 'grid_after', 'external_impulse'):
                data[name].fill(0)
        if frame and case == 'reorder':
            data['material'] = (data['material'] + 1) % 3
            for name in ('grid_before', 'grid_after', 'external_impulse'):
                data[name] = np.roll(data[name], 1, axis=-2)
        ledger = mpm_angular_ledger(**data)
        batches = []
        for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **data))):
            original = [arg.copy() for arg in args]
            if level == 'nki':
                with simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert instruction_counts(folder)['GATHER'] == 3
            for arg, saved in zip(args, original, strict=True):
                np.testing.assert_array_equal(arg, saved, strict=True)
            batches.append(outputs)
        actual = tuple(np.concatenate(parts)[:, 0] for parts in zip(*batches, strict=True))
        _compare(actual, ledger, nenv)
        inactive = ~data['valid'] | (data['mass'] <= 0) | ~(data['neighbor_valid'] & (data['weight'] > 0)).any(-1)
        assert not actual[0][:nenv][inactive].any()
        if case == 'rotation':
            np.testing.assert_array_equal(actual[0][0, :, 18:21], np.tile([0, 0, 4], (4, 1)))
        if case == 'moving':
            assert not actual[1][:, :, 30:33].any()
        if case == 'truncated':
            assert not actual[0][:, 1:].any()
        if case == 'reuse' and frame:
            assert all(not array.any() for array in actual)
