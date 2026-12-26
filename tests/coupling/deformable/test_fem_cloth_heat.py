"""Paired-surface reference-area law on both NKI execution paths.

Full output checks in both NKI execution modes.
Explicit material quadrature, independent nodal and thermostat balances.
Closed-form surface integrals and dense thermal transfer checks.
"""

from dataclasses import replace
from inspect import signature
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.deformable.fem_cloth_heat import reference as reference_module
from neuron_sim.coupling.deformable.fem_cloth_heat import static as ports
from neuron_sim.coupling.deformable.fem_cloth_heat.reference import fem_cloth_heat
from neuron_sim.coupling.deformable.fem_cloth_heat.reference import fem_cloth_heat as numpy_ref
from neuron_sim.coupling.deformable.fem_cloth_heat.static import BINDING
from tests.support import compiled as compile_support
from tests.support.chip_probe import resources


def _case(case, count):
    rng = np.random.default_rng(162 + count)
    shape = count, 3
    data = dict(dt=rng.uniform(.1, .6, count).astype(np.float32), active=np.ones(shape, bool),
                reference_area=rng.uniform(.1, .5, shape).astype(np.float32),
                resistance=rng.uniform(.3, 2, shape).astype(np.float32))
    for side, nodes, offset in (('fem', [[0, 1, 2], [2, 1, 3], [0, 1, 2]], -1),
                                ('cloth', [[3, 2, 0], [1, 4, 3], [1, 3, 0]], 1)):
        size = np.max(nodes) + 1
        base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .2], [2, 1, -.4]])[:size]
        rotation = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
        position = (base * rng.uniform(.8, 1.4, (count, 1, 3))) @ rotation
        fields = dict(position=position, temperature=rng.uniform(-1, 1, (count, size)) + offset,
                      capacity=rng.uniform(.5, 3, (count, size)), weights=rng.dirichlet([1, 2, 3], shape),
                      reference_area=rng.uniform(.5, 1, shape))
        data.update({side + '_' + key: value.astype(np.float32) for key, value in fields.items()})
        data[side + '_nodes'] = np.array(nodes, np.int32)
        data[side + '_fixed'] = rng.random((count, size)) < .25
    if case in ('fem_limit', 'cloth_limit'):
        data[case.split('_')[0] + '_reference_area'] = 10
    elif case == 'reverse':
        data['cloth_temperature'] -= 5
    elif case == 'fixed':
        data.update(fem_fixed=True, fem_capacity=0, cloth_fixed=[True, False, True, False, True])
    elif case == 'blocked':
        data.update(fem_capacity=[0, 1, 2, 3], fem_fixed=False)
    elif case == 'unused':
        data.update(fem_capacity=[0, 1, 2, 3], fem_fixed=False, fem_weights=[0, .25, .75])
    elif case == 'degenerate':
        data['fem_position'][::2, 1] = data['fem_position'][::2, 0]
        data['cloth_position'][1::2, 4] = data['cloth_position'][1::2, 3]
    elif case == 'unbound':
        data['fem_nodes'][0, 2] = -1
        data['cloth_nodes'][1, 0] = 5
    elif case == 'bad_weights':
        data['fem_weights'][:, 1] = [-.25, .5, .75]
        data['cloth_weights'][:, 2] = [0, 0, .5]
    elif case == 'bad_parameters':
        data['resistance'][::2] = [0, np.inf, .5]
        data['reference_area'][::2, 2] = np.nan
        data['cloth_reference_area'][1::2, 1] = -1
        data['fem_reference_area'][1::2, 2] = 0
    elif case == 'bad_state':
        data['fem_position'][0, 0, 1] = np.nan
        data['cloth_temperature'][1, 4] = np.nan
    elif case == 'equilibrium':
        for side in ('fem', 'cloth'):
            data[side + '_temperature'].fill(7)
    elif case == 'zero_step':
        data.update(dt=0)
    elif case == 'split':
        for side in ('fem', 'cloth'):
            data[side + '_nodes'][:] = [0, 1, 2]
        data.update(dt=8, resistance=.125)
    elif case == 'embedded':
        data.update(fem_nodes=np.tile(np.arange(4), (3, 1)), fem_embedding=np.eye(3, 4, dtype=np.float32))
    elif case == 'tail':
        data['active'][:] = rng.random(shape) > .3
        data['active'][-1] = True
    return data


def _compiled(program, args, folder):
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == 'trn2'
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        compiler = compile_support.namespace()
    folder.mkdir()
    neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    return outputs


def _flat(result):
    return *result.fem, *result.cloth, *result[2:]


def _check(values, expected, data):
    worst = (0., '', 0)
    for name, got, ref in zip(BINDING.writes, values, _flat(expected), strict=True):
        assert got.shape == ref.shape
        if name == 'valid':
            np.testing.assert_array_equal(got, ref)
            continue
        assert got.dtype == ref.dtype == np.float32
        unchanged = ref == 0
        if name in ('fem_temperature', 'cloth_temperature'):
            side = name.split('_')[0]
            unchanged = (getattr(expected, side).node_heat == 0) | data[side + '_fixed']
        np.testing.assert_array_equal(got[unchanged].view(np.uint32), ref[unchanged].view(np.uint32))
        np.testing.assert_array_equal(got[~np.isfinite(ref)], ref[~np.isfinite(ref)])
        assert np.isfinite(got[np.isfinite(ref)]).all()
        target = ref.astype(np.float64)
        ratio = abs(got - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        env, row = np.unravel_index(np.nanargmax(ratio), ratio.shape)
        assert ratio[env, row] <= 1, (name, env, row, got[env, row], ref[env, row], ratio[env, row])
        worst = max(worst, (float(ratio[env, row]), name, int(env)))


@pytest.mark.parametrize('case,count', [
    ('shared', 1), ('fem_limit', 7), ('cloth_limit', 7), ('reverse', 7), ('fixed', 7), ('blocked', 7),
    ('unused', 7), ('degenerate', 7), ('unbound', 7), ('bad_weights', 7), ('bad_parameters', 7), ('bad_state', 7),
    ('equilibrium', 1), ('zero_step', 7), ('split', 7), ('embedded', 7), ('deform', 7), ('release', 7),
    ('tail', 129), ('heterogeneous', 33),
])
@pytest.mark.parametrize('mode', [pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)])
def test_exchange(case, count, mode, tmp_path):
    from neuron_sim.coupling.deformable.fem_cloth_heat import kernel

    data = _case(case, count)
    program, state = kernel.prepare(**data)
    assert kernel.BINDING is BINDING
    assert (program.reads, program.writes) == (BINDING.reads, BINDING.writes)
    for step in range(2 if case in ('release', 'deform') else 1):
        expected = numpy_ref(**data)
        if mode == 'nki':
            with patch.object(kernel.nki, 'simulate', wraps=kernel.nki.simulate) as simulate:
                values = _flat(kernel.fem_cloth_heat(**data))
            assert simulate.call_count == (count + 127) // 128
        else:
            batches = [_compiled(program, args, tmp_path / f'{step}-{index}')
                       for index, args in enumerate(program.batches(state))]
            values = [np.concatenate(parts).reshape(-1, parts[0].shape[2])[:count]
                      for parts in zip(*batches, strict=True)]
        _check(values, expected, data)
        if not step and case in ('release', 'deform'):
            data['fem_temperature'][:] = values[4]
            data['cloth_temperature'][:] = values[10]
            if case == 'release':
                data['active'][:] = False
            else:
                data['fem_position'] *= .6
                data['cloth_position'] *= 1.4
                data['resistance'] *= 1.25
                data['cloth_fixed'] ^= True


def _conductance_case(case, count):
    rng = np.random.default_rng(130 + count)
    data = dict(conductance=rng.uniform(.3, 2, (count, 3)).astype(np.float32),
                joined=rng.uniform(.25, 1, (count, 3)).astype(np.float32),
                dt=rng.uniform(.1, 1, (count, 1)).astype(np.float32),
                fem_fraction=[.25, .75, 1], cloth_fraction=[.5, 1, .5])
    for side, size, nodes in (
        ('fem', 6, [[0, 1, 2], [0, 1, 2], [2, 1, 3]]),
        ('cloth', 4, [[2, 3, 0], [1, 0, 3], [2, 3, 0]]),
    ):
        data[side + '_nodes'] = nodes
        data[side + '_position'] = rng.uniform(-1, 1, (count, size, 3)).astype(np.float32)
        data[side + '_temperature'] = rng.uniform(-1, 1, (count, size)).astype(np.float32)
        data[side + '_weights'] = rng.dirichlet([1, 3, 2], (count, 3)).astype(np.float32)
        data[side + '_capacity'] = rng.uniform(.25, 2, (count, size)).astype(np.float32)
    if case == 'deform':
        data['fem_position'][:] = data['fem_position'][0]
        data['fem_position'][:, 1, 0] += np.linspace(0, 3, count)
        data['cloth_position'][:] = data['cloth_position'][0]
        data['joined'] = 1
    elif case == 'shared':
        data['conductance'] *= 80
        data['dt'] += 1
    elif case == 'masked':
        data['active'] = rng.random((count, 3)) > .3
        data['active'][-1] = [True, False, True]
        data['cloth_position'][::3, 2] = data['cloth_position'][::3, 3]
        data['fem_weights'][1::3, 1] = [-.5, .5, 1]
        data['cloth_weights'][2::3, 0] = [.5, .5, .5]
        data['cloth_weights'][~data['active']] = np.nan
    elif case == 'blocked':
        data['fem_capacity'][:, 0] = 0
        data['fem_weights'][:, 1] = [0, .5, .5]
        data['cloth_capacity'][::2, 1] = 0
        data['joined'][1::2, 2] = 0
    elif case == 'embedded':
        data['fem_nodes'] = [[0, 1, 2, 4], [0, 1, 2, 4], [1, 3, 4, 5]]
        data['fem_embedding'] = np.array([[[.5, 0, .5, 0], [0, .75, 0, .25], [0, 0, .5, .5]]] * 3, np.float32)
        data['fem_embedding'][1, 0, 0] = -.5
    elif case == 'unbound':
        data['fem_nodes'][0][0] = -1
        data['cloth_nodes'][2][1] = 4
        data['conductance'][:, 0] = np.nan
    elif case == 'equilibrium':
        data['fem_temperature'].fill(317.13)
        data['cloth_temperature'].fill(317.13)
    elif case == 'zero_step':
        data['dt'] = 0
    elif case == 'single':
        for side in ('fem', 'cloth'):
            for field in ('nodes', 'fraction'):
                data[side + '_' + field] = data[side + '_' + field][:1]
            data[side + '_weights'] = data[side + '_weights'][:, :1]
        data.update(joined=.5, conductance=2.)
    elif case == 'split':
        data.update(fem_weights=[1, 0, 0], cloth_weights=[0, 0, 1], conductance=1024, joined=1,
                    fem_fraction=1 / 3, cloth_fraction=1 / 3, fem_nodes=[[0, 1, 2]] * 3, cloth_nodes=[[2, 3, 0]] * 3)
    elif case == 'disabled':
        data.update(active=False, conductance=np.nan, fem_fraction=np.nan)
    return data


def _conductance_flat(result):
    return (*result.fem, *result.cloth, *result[2:])


def _conductance_check(values, expected):
    from neuron_sim.coupling.deformable.fem_cloth_heat import kernel

    worst = (0., '', 0)
    for field, got, ref in zip(kernel.LEGACY_BINDING.writes, values, _conductance_flat(expected), strict=True):
        assert got.shape == ref.shape
        if field == 'valid':
            np.testing.assert_array_equal(got, ref)
            continue
        assert got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all()
        fixed = ref == 0
        if field in ('fem_temperature', 'cloth_temperature'):
            fixed = getattr(expected, field.split('_')[0]).node_heat == 0
        np.testing.assert_array_equal(got[fixed], ref[fixed])
        target = ref.astype(np.float64)
        ratio = abs(got - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        env, row = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[env, row] <= 1, (field, env, row, got[env, row], ref[env, row], ratio.max())
        worst = max(worst, (float(ratio.max()), field, int(env)))


@pytest.mark.parametrize('case,count', [
    ('distinct', 1), ('deform', 7), ('shared', 129), ('masked', 129), ('blocked', 7), ('embedded', 7),
    ('unbound', 7), ('equilibrium', 1), ('zero_step', 7), ('single', 1), ('split', 7), ('disabled', 1),
])
@pytest.mark.parametrize('mode', [pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)])
def test_heat(mode, case, count, tmp_path):
    from nki.compiler import driver

    from neuron_sim.coupling.deformable.fem_cloth_heat import kernel

    data = _conductance_case(case, count)
    expected = numpy_ref(**data)
    if case == 'deform':
        assert np.ptp(expected.area[:, 0]) > 0
    if mode == 'nki':
        with patch.object(kernel.nki, 'simulate', wraps=kernel.nki.simulate) as simulate:
            values = _conductance_flat(kernel.fem_cloth_heat(**data))
        assert simulate.call_count == (count + 127) // 128
    else:
        compile_neff = driver._compile_bir_to_neff

        def observe(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        with patch.object(driver, '_compile_bir_to_neff', observe):
            compiler = compile_support.namespace()
        program, state = kernel.prepare(**data, G=(count + 127) // 128)
        args, = program.batches(state)
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(tmp_path),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(tmp_path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
        assert stats['instructions']['DMA'] == program.instructions['DMA']
        values = [output.reshape(-1, output.shape[2])[:count] for output in outputs]
    _conductance_check(values, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['fem', 'pairs', 'batch'])
def test_nki_empty(empty):
    from neuron_sim.coupling.deformable.fem_cloth_heat import kernel

    data = _conductance_case('distinct', 0 if empty == 'batch' else 1)
    if empty == 'fem':
        for field in ('fem_position', 'fem_temperature', 'fem_capacity'):
            data[field] = data[field][:, :0]
    if empty == 'pairs':
        for side in ('fem', 'cloth'):
            data[side + '_nodes'] = np.empty((0, 3), np.int32)
            data[side + '_weights'] = [1, 0, 0]
            data[side + '_fraction'] = 1
        data.update(joined=1, conductance=1)
    result = kernel.fem_cloth_heat(**data)
    for got, ref in zip(_conductance_flat(result), _conductance_flat(numpy_ref(**data)), strict=True):
        np.testing.assert_array_equal(got, ref, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def pair(dtype):
    return dict(
        fem_position=np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0]]], dtype),
        cloth_position=np.array([[[1, 0, 0], [1, 4, 0], [1, 0, 2]]], dtype),
        fem_nodes=[[0, 1, 2]], cloth_nodes=[[0, 1, 2]],
        fem_temperature=np.array([[2, 6, 10]], dtype), cloth_temperature=np.array([[8, 12, 16]], dtype),
        fem_weights=[.5, .25, .25], cloth_weights=[.25, .25, .5],
        fem_capacity=2, cloth_capacity=4, dt=.5, active=True, reference_area=.5,
        fem_reference_area=2, cloth_reference_area=4, resistance=.25, fem_fixed=False, cloth_fixed=False,
    )


def test_ports():
    data = pair(np.float32)
    result = reference_module.fem_cloth_heat(**data)
    assert reference_module.BINDING is ports.BINDING
    assert ports.STAGES == () and ports.BINDING.segment == 'fem_cloth_heat'
    dynamic = data.keys() - {'fem_nodes', 'cloth_nodes'}
    assert ports.BINDING.reads == tuple(key for key in signature(reference_module.fem_cloth_heat).parameters
                                        if key in dynamic)
    assert ports.BINDING.writes == tuple(
        f'{name}_{key}' for name in ('fem', 'cloth') for key in getattr(result, name)._fields
    ) + ('valid', 'area', 'power')


@pytest.mark.parametrize('reverse', [False, True])
def test_exact_pair(dtype, reverse):
    data = pair(dtype)
    sign = -1 if reverse else 1
    for name in ('fem', 'cloth'):
        data[name + '_temperature'] *= sign
    result = reference_module.fem_cloth_heat(**data)
    assert_array_equal(result.valid, [[True]])
    assert_array_equal(result.area, [[.5]])
    assert_array_equal(result.power, [[16 * sign]])
    for side, point, heat, nodes, updated in (
        (result.fem, 5, 8, [4, 2, 2], [4, 7, 11]),
        (result.cloth, 13, -8, [-2, -2, -4], [7.5, 11.5, 15]),
    ):
        assert_array_equal(side.point_temperature, [[sign * point]])
        assert_array_equal(side.point_heat, [[sign * heat]])
        assert_array_equal(side.node_heat, sign * np.array([nodes]))
        assert_array_equal(side.temperature, sign * np.array([updated]))
        assert_array_equal(side.fixed_heat, 0)


@pytest.mark.parametrize('width,height,area', [(1, 2, .375), (2, -1, .25), (4, 4, 1)])
def test_limiting_face(dtype, width, height, area):
    data = pair(dtype)
    data['fem_position'][0, 1, 0] = width
    data['cloth_position'][0, 2, 2] = height
    result = reference_module.fem_cloth_heat(**data)
    assert_array_equal(result.area, [[area]])
    assert_array_equal(result.fem.point_heat, [[16 * area]])


def test_fixed_then_release(dtype):
    data = pair(dtype)
    data.update(fem_fixed=[True, False, False], cloth_fixed=[False, True, True], fem_capacity=[0, 2, 2])
    result = reference_module.fem_cloth_heat(**data)
    assert_array_equal(result.fem.fixed_heat, [[-4, 0, 0]])
    assert_array_equal(result.cloth.fixed_heat, [[0, 2, 4]])
    assert_array_equal(result.fem.temperature, [[2, 7, 11]])
    assert_array_equal(result.cloth.temperature, [[7.5, 12, 16]])
    data.update(active=False, fem_temperature=result.fem.temperature, cloth_temperature=result.cloth.temperature)
    released = reference_module.fem_cloth_heat(**data)
    for old, new in ((result.fem, released.fem), (result.cloth, released.cloth)):
        assert_array_equal(new.temperature, old.temperature)
        assert_array_equal(new.node_heat, 0)
        assert_array_equal(new.fixed_heat, 0)


@pytest.mark.parametrize('change', [
    dict(fem_nodes=[[-1, 0, 1]]), dict(cloth_nodes=[[0, 3, 2]]), dict(fem_nodes=[[1, 1, 2]]),
    dict(cloth_position=[[[0, 0, 0], [1, 2, 3], [2, 4, 6]]]), dict(fem_weights=[-.5, .5, 1]),
    dict(cloth_weights=[0, .25, .5]), dict(fem_reference_area=0), dict(cloth_reference_area=np.nan),
    dict(reference_area=-1), dict(resistance=0), dict(resistance=np.inf), dict(fem_capacity=[1, 0, 1]),
    dict(active=False, fem_weights=[np.nan] * 3, resistance=np.nan),
])
def test_invalid_pair(dtype, change):
    data = pair(dtype) | change
    data['cloth_position'] = np.asarray(data['cloth_position'], dtype)
    with np.errstate(all='raise'):
        result = reference_module.fem_cloth_heat(**data)
    assert_array_equal(result.valid, False)
    assert_array_equal(result.area, 0)
    assert_array_equal(result.power, 0)
    for name in ('fem', 'cloth'):
        side = getattr(result, name)
        assert_array_equal(side.temperature, data[name + '_temperature'])
        for value in (side.area, side.point_temperature, side.point_heat, side.node_heat, side.fixed_heat):
            assert_array_equal(value, 0)


def test_split_and_padding(dtype):
    data = pair(dtype)
    data.update(fem_nodes=[[0, 1, 2]] * 3, cloth_nodes=[[0, 1, 2]] * 2 + [[2, 2, 1]],
                reference_area=[.125, .375, 1], resistance=[.25, .25, np.nan], dt=8)
    result = reference_module.fem_cloth_heat(**data)
    assert_array_equal(result.valid, [[True, True, False]])
    assert_array_equal(result.fem.point_heat, [[32, 96, 0]])
    assert_array_equal(result.fem.node_heat, [[64, 32, 32]])
    assert_array_equal(result.cloth.node_heat, [[-32, -32, -64]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_scan(dtype, count):
    rng = np.random.default_rng(62042)
    shape = (count, 4)
    data = dict(dt=rng.uniform(.1, .8, count).astype(dtype), active=rng.random(shape) > .15,
                reference_area=rng.uniform(.04, .2, shape).astype(dtype),
                resistance=rng.uniform(.25, 1, shape).astype(dtype))
    data['active'][0] = True
    references = []
    for name, nodes in (('fem', [[0, 1, 2], [0, 1, 2], [2, 1, 3], [3, 1, 4]]),
                        ('cloth', [[3, 2, 0], [2, 1, 0], [3, 2, 0], [2, 1, 0]])):
        size = np.max(nodes) + 1
        base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, .25]])[:size]
        rotation = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
        position = (base * rng.uniform(.5, 2, (count, 1, 3))) @ rotation + rng.normal(size=(count, 1, 3))
        fields = dict(position=position, temperature=rng.uniform(-2, 2, (count, size)),
                      weights=rng.dirichlet([1, 2, 3], shape), capacity=rng.uniform(.5, 3, (count, size)),
                      reference_area=rng.uniform(.4, 1, shape))
        fields = {key: value.astype(dtype) for key, value in fields.items()}
        fixed = rng.random((count, size)) < .35
        data.update({name + '_' + key: value for key, value in dict(fields, nodes=nodes, fixed=fixed).items()})
        triangles = fields['position'].astype(float)[:, nodes]
        edges = triangles[:, :, 1:] - triangles[:, :, :1]
        area = np.sqrt(np.linalg.det(edges @ edges.swapaxes(-1, -2))) / 2
        matrix = np.einsum('epv,pvn->epn', fields['weights'], np.eye(size)[nodes])
        temp = fields['temperature'].astype(float)
        point = (matrix @ temp[..., None])[..., 0]
        references.append((matrix, temp, fields['capacity'], fixed, area, area / fields['reference_area'], point))

    worst = 0.

    def check(actual, expected, scale=None):
        nonlocal worst
        if scale is None:
            scale = abs(expected)
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert ratio.max() <= 1, ratio.max()
        worst = max(worst, float(ratio.max()))

    result = reference_module.fem_cloth_heat(**data)
    active = data['active']
    assert_array_equal(result.valid, active, strict=True)
    assert result.power.dtype == result.area.dtype == dtype
    area = data['reference_area'] * active * np.minimum(references[0][-2], references[1][-2])
    power = area * (references[1][-1] - references[0][-1]) / data['resistance']
    check(result.area, area)
    check(result.power, power)
    heat = power * data['dt'][:, None]
    balance = np.zeros(count)
    scale = np.zeros(count)
    for side, ref, sign in zip((result.fem, result.cloth), references, (1, -1), strict=True):
        matrix, temp, capacity, fixed, face_area, _, point = ref
        assert all(value.dtype == dtype for value in side)
        check(side.area, face_area * active)
        check(side.point_temperature, point * active)
        check(side.point_heat, sign * heat)
        terms = matrix * (sign * heat[..., None])
        gain = terms.sum(axis=1)
        magnitude = abs(terms).sum(axis=1)
        supply = np.where(fixed, -gain, 0)
        check(side.node_heat, gain, magnitude)
        check(side.fixed_heat, supply, magnitude * fixed)
        updated = temp + (gain + supply) / capacity
        check(side.temperature, updated)
        held = fixed | (magnitude == 0)
        assert_array_equal(side.temperature[held], temp[held])
        assert_array_equal(side.fixed_heat[~fixed], 0)
        balance += ((side.temperature - temp) * capacity - side.fixed_heat).sum(1)
        scale += ((abs(updated) + abs(temp)) * capacity + abs(supply)).sum(1)
    check(balance, 0, scale)


def check(actual, expected, scale=None, dtype=None):
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(dtype or actual.dtype).eps * (scale + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def conductance_pair(dtype):
    return dict(
        fem_position=np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]]], dtype),
        fem_temperature=np.array([[2, 6, 10, 14]], dtype), fem_nodes=[[0, 1, 2]],
        fem_weights=[.5, .25, .25], fem_capacity=2,
        cloth_position=np.array([[[0, 0, 0], [0, 4, 0], [0, 0, 2]]], dtype),
        cloth_temperature=np.array([[8, 4, 16]], dtype), cloth_nodes=[[0, 1, 2]],
        cloth_weights=[.25, .25, .5], cloth_capacity=4, conductance=2, dt=.125,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_distinct_weights(dtype):
    result = fem_cloth_heat(**conductance_pair(dtype), joined=.5)
    assert_array_equal(result.area, [[1.5]])
    assert_array_equal(result.fem.point_temperature, [[5]])
    assert_array_equal(result.cloth.point_temperature, [[11]])
    assert_array_equal(result.power, [[18]])
    assert_array_equal(result.fem.node_heat, [[1.125, .5625, .5625, 0]])
    assert_array_equal(result.cloth.node_heat, [[-.5625, -.5625, -1.125]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_exact(dtype):
    data = conductance_pair(dtype)
    data.update(fem_weights=[.1, .2, .7], cloth_weights=[.3, .4, .3], conductance=1e6)
    for name in ('fem', 'cloth'):
        data[name + '_temperature'].fill(317.13)
    result = fem_cloth_heat(**data)
    assert_array_equal(result.power, 0)
    for name, side in zip(('fem', 'cloth'), (result.fem, result.cloth), strict=True):
        assert_array_equal(side.node_heat, 0)
        assert_array_equal(side.temperature, data[name + '_temperature'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_changing_limiting_surface(dtype):
    data = conductance_pair(dtype)
    for side in ('fem', 'cloth'):
        for field in ('position', 'temperature'):
            key = side + '_' + field
            data[key] = data[key].repeat(4, axis=0)
    data['fem_position'][:, 1, 0] = [2, 4, 4, 2]
    data['cloth_position'][:, 2, 2] = [2, 2, -1, 0]
    result = fem_cloth_heat(**data)
    assert_array_equal(result.valid[:, 0], [True, True, True, False])
    assert_array_equal(result.area[:, 0], [3, 4, 2, 0])
    assert_array_equal(result.power[:, 0], [36, 48, 24, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_triangle_integral(dtype):
    data = conductance_pair(dtype)
    midpoints = (1 - np.eye(3, dtype=dtype)) / 2
    data.update(fem_nodes=data['fem_nodes'] * 3, cloth_nodes=data['cloth_nodes'] * 3,
                fem_weights=midpoints, cloth_weights=midpoints[:, [2, 0, 1]],
                fem_fraction=1 / 3, cloth_fraction=1 / 3, joined=.5)
    result = fem_cloth_heat(**data)
    gap = np.array([4, 16, 8]) - [2, 6, 10]
    integral = 3 * (np.eye(3) + 1) @ gap / 12
    check(result.fem.node_heat, np.append(integral / 8, 0)[None])
    check(result.cloth.node_heat, -integral[None, [2, 0, 1]] / 8)
    check(result.area.sum(1), 1.5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_deformed_shared_surfaces(dtype, count):
    rng = np.random.default_rng(3001)
    data = dict(conductance=rng.uniform(.1, 2, (count, 4)).astype(dtype),
                dt=rng.uniform(.05, 3, (count, 1)).astype(dtype),
                joined=rng.uniform(.25, 1, (count, 4)).astype(dtype),
                active=rng.random((count, 4)) > .15)
    sides = []
    patches = []
    for name, nodes, size, fraction in (
        ('fem', [[0, 1, 2], [0, 1, 2], [1, 3, 2], [4, 3, 2]], 6, [.25, .75, 1, .5]),
        ('cloth', [[3, 2, 0], [2, 1, 0], [3, 2, 0], [2, 1, 0]], 4, [.5, .25, .5, .75]),
    ):
        nodes = np.asarray(nodes)
        position = rng.uniform(-1, 1, (count, size, 3)).astype(dtype)
        weights = rng.dirichlet([2, 3, 1], (count, 4)).astype(dtype)
        temperature = rng.uniform(-1, 1, (count, size)).astype(dtype)
        capacity = rng.uniform(.25, 2, (count, size)).astype(dtype)
        data.update({name + '_' + key: value for key, value in dict(
            position=position, nodes=nodes, weights=weights, temperature=temperature,
            capacity=capacity, fraction=fraction).items()})
        triangles = position.astype(float)[:, nodes]
        edges = triangles[:, :, 1:] - triangles[:, :, :1]
        area = np.sqrt(np.linalg.det(edges @ edges.swapaxes(-1, -2))) / 2
        patches.append(area * fraction)
        operator = np.einsum('esk,skn->esn', weights, np.eye(size)[nodes])
        point = (operator @ temperature[..., None])[..., 0]
        sides.append((operator, temperature.astype(float), capacity.astype(float), area, point))

    result = fem_cloth_heat(**data)
    assert_array_equal(result.valid, data['active'])
    area = np.minimum(*patches) * data['joined'] * data['active']
    check(result.area, area)
    rate = area * data['conductance']
    matrix = sum((operator / capacity[:, None]) @ operator.swapaxes(1, 2)
                 for operator, _, capacity, _, _ in sides)
    response = (matrix @ rate[..., None])[..., 0] * data['dt']
    power = rate * (sides[1][-1] - sides[0][-1]) / np.maximum(1, response)
    check(result.power, power)
    heat = power * data['dt']
    balance = np.zeros(count)
    energy = np.zeros(count)
    energy_scale = np.zeros(count)
    for side, reference, sign in zip((result.fem, result.cloth), sides, (1, -1), strict=True):
        operator, temperature, capacity, face_area, point = reference
        assert all(value.dtype == dtype for value in side)
        check(side.area, face_area * data['active'])
        check(side.point_temperature, point * data['active'])
        check(side.point_heat, sign * heat)
        terms = operator * (sign * heat[..., None])
        node = terms.sum(1)
        check(side.node_heat, node, abs(terms).sum(1))
        updated = temperature + node / capacity
        check(side.temperature, updated)
        energy += ((side.temperature - temperature) * capacity).sum(1)
        energy_scale += ((abs(updated) + abs(temperature)) * capacity).sum(1)
        balance += side.node_heat.astype(float).sum(1)
        check(side.node_heat.astype(float).sum(1), sign * heat.sum(1), abs(heat).sum(1), dtype)
    check(balance, 0, 2 * abs(heat).sum(1), dtype)
    check(energy, 0, energy_scale, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('samples', [1, 4])
def test_capacity_limit_shared(dtype, samples):
    data = conductance_pair(dtype)
    data.update(fem_nodes=data['fem_nodes'] * samples, cloth_nodes=data['cloth_nodes'] * samples,
                fem_fraction=1 / samples, cloth_fraction=1 / samples,
                fem_weights=[1, 0, 0], cloth_weights=[0, 0, 1], conductance=1024)
    result = fem_cloth_heat(**data)
    equilibrium = (2 * 2 + 4 * 16) / 6
    check(result.fem.temperature[:, 0], equilibrium)
    check(result.cloth.temperature[:, 2], equilibrium)
    check(result.fem.point_heat, (equilibrium - 2) * 2 / samples)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_embedded_triangle(dtype):
    data = conductance_pair(dtype)
    data.update(fem_nodes=[[0, 1, 2, 3]], fem_embedding=[[[.5, 0, 0, .5], [0, .5, 0, .5], [0, 0, .5, .5]]])
    result = fem_cloth_heat(**data)
    assert_array_equal(result.area, [[.75]])
    assert_array_equal(result.fem.point_temperature, [[9.5]])
    assert_array_equal(result.fem.node_heat, [[.0703125, .03515625, .03515625, .140625]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_lost_bindings_and_collapse(dtype):
    data = conductance_pair(dtype)
    data.update(fem_nodes=[[0, 1, 2], [-1, 1, 2], [0, 1, 2], [1, 1, 3], [0, 1, 2], [0, 1, 3]],
                cloth_nodes=[[0, 1, 2]] * 4 + [[0, 1, 99], [2, 0, 1]],
                cloth_weights=[[.25, .25, .5]] * 2 + [[0, 0, 0]] + [[.25, .25, .5]] * 2 + [[np.nan] * 3],
                active=[True] * 5 + [False])
    result = fem_cloth_heat(**data)
    assert_array_equal(result.valid, [[True, False, False, False, False, False]])
    assert_array_equal(result.area, [[3, 0, 0, 0, 0, 0]])
    assert_array_equal(result.fem.node_heat, [[2.25, 1.125, 1.125, 0]])
    for side in (result.fem, result.cloth):
        assert_array_equal(side.point_temperature[:, 1:], 0)
        assert_array_equal(side.point_heat[:, 1:], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_mesh_with_padding(dtype):
    data = conductance_pair(dtype)
    data.update(fem_position=np.empty((1, 0, 3), dtype), fem_temperature=np.empty((1, 0), dtype))
    result = fem_cloth_heat(**data)
    assert_array_equal(result.valid, False)
    assert result.fem.node_heat.shape == (1, 0)
    assert_array_equal(result.cloth.node_heat, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(joined=0), dict(dt=0), dict(cloth_capacity=[4, 0, 4]),
                                    dict(conductance=0), dict(cloth_nodes=[[0, 2, 2]]),
                                    dict(fem_nodes=np.empty((0, 3), int), cloth_nodes=np.empty((0, 3), int))])
def test_no_exchange(dtype, change):
    data = conductance_pair(dtype) | change
    result = fem_cloth_heat(**data)
    for name, side in zip(('fem', 'cloth'), (result.fem, result.cloth), strict=True):
        assert_array_equal(side.node_heat, 0)
        assert_array_equal(side.temperature, data[name + '_temperature'])
