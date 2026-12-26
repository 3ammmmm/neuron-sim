"""Independent two-sheet balances, membrane solutions and network reductions, then the kernel against the reference.

The kernel cases replay live stitch identities, inventory limits and wet loads on two levels.
"""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam_water import static as ports
from neuron_sim.cloth.seams.cloth_seam_water import reference as model
from neuron_sim.cloth.seams.cloth_seam_water.static import BINDING
from neuron_sim.cloth.seams.cloth_seam_water.reference import cloth_seam_water as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def sheets(dtype, count=1):
    reference = np.array([[0, 0], [2, 0], [0, 1], [0, 0], [2, 0], [0, 2]], dtype)
    position = np.pad(reference, ((0, 0), (0, 1)))
    return dict(reference=reference, position=np.repeat(position[None], count, axis=0),
                faces=np.arange(6).reshape(2, 3), pairs=np.array([[0, 3]]),
                density=np.array([3, 3], dtype), capacity=4,
                water=np.tile(np.array([1, 1, 1, 0, 0, 0], dtype), (count, 1)),
                conductance=1, dt=.25, alpha_warp=[.5, .25], alpha_weft=[-.25, .5],
                warp=[4, 2], weft=[2, 4], shear=[1, 3], fixed=[True, False, False]*2)


def check(actual, expected):
    reference = np.asarray(expected, np.float64)
    error = abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    assert np.all(error <= bound), (error / bound).max()


def test_ports(dtype):
    result = model.cloth_seam_water(**sheets(dtype))
    assert model.BINDING is ports.BINDING and ports.STAGES == ()
    assert ports.BINDING.segment == 'cloth_seam_water'
    assert ports.BINDING.reads == tuple(inspect.signature(model.cloth_seam_water).parameters)
    assert ports.BINDING.writes == result._fields
    for name, value in result._asdict().items():
        assert value.dtype == (np.bool_ if name in ('failed', 'connected', 'valid') else dtype)
        assert value.shape[0] == 1


@pytest.mark.parametrize('reverse', [False, True])
def test_two_sheet_solution(dtype, reverse):
    data = sheets(dtype)
    if reverse:
        data['water'][:] = [0, 0, 0, 2, 2, 2]
    result = model.cloth_seam_water(**data)
    sign = -1 if reverse else 1
    np.testing.assert_array_equal(result.flux, [[sign]])
    np.testing.assert_array_equal(result.transfer, [[sign/4]])
    delta = np.array([[-sign/4, 0, 0, sign/4, 0, 0]])
    np.testing.assert_array_equal(result.exchange, delta)
    np.testing.assert_array_equal(result.water, data['water'] + delta)
    assert result.water.sum() == (6 if reverse else 3)
    ratios = np.array([1/12, 23/24] if reverse else [11/12, 1/24])
    check(result.moisture, ratios[None])
    assert result.valid.all()
    for side, height in enumerate((1, 2)):
        along = 1 + ratios[side] * (.5, .25)[side]
        across = 1 + ratios[side] * (-.25, .5)[side]
        axial, transverse = (1 - along**2)/2, (1 - across**2)/2
        horizontal, vertical = (4, 2)[side]*axial, (2, 4)[side]*transverse
        check(result.stretch[0, side], [along, across])
        check(result.reference_metric[0, side], np.diag([(2*along)**2, (height*across)**2]))
        check(result.strain[0, side], np.diag([axial, transverse]))
        check(result.stress[0, side], np.diag([horizontal, vertical]))
        check(result.energy[0, side], height*(horizontal*axial + vertical*transverse)/2)
        force = np.array([[height*horizontal/2, vertical, 0],
                          [-height*horizontal/2, 0, 0], [0, -vertical, 0]])
        nodes = slice(3*side, 3*side+3)
        check(result.face_force[0, side], force)
        check(result.node_force[0, nodes], force)
        check(result.reaction[0, nodes], -force * np.array([[1], [0], [0]]))


def test_coincident_unpaired(dtype):
    data = sheets(dtype)
    data['position'][:, 3:] = data['position'][:, :3]
    data['pairs'] = np.array([[2, 4]])
    result = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(result.water, [[1, 1, .75, 0, .25, 0]])


def test_break_and_resume(dtype):
    data = sheets(dtype)
    data.update(pairs=np.array([[0, 3], [1, 4], [2, 5]]), damage=[.25, .5, .25],
                damage_rate=[1, 1, 8], active=[True, True, False])
    first = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(first.damage, [[.5, .75, .25]])
    np.testing.assert_array_equal(first.transfer, [[.125, .0625, 0]])
    data.update(water=first.water, damage=first.damage, damage_rate=[3, 2, 0])
    broken = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(broken.failed, [[True, True, False]])
    np.testing.assert_array_equal(broken.connected, False)
    data.update(water=broken.water, damage=broken.damage, damage_rate=0, conductance=100)
    later = model.cloth_seam_water(**data)
    for frame in (broken, later):
        np.testing.assert_array_equal(frame.damage, [[1, 1, .25]])
        for field in (frame.flux, frame.transfer, frame.exchange):
            np.testing.assert_array_equal(field, 0)
        for name in first._fields[6:]:
            np.testing.assert_array_equal(getattr(frame, name), getattr(first, name))
    data['active'] = True
    resumed = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(resumed.connected, [[False, False, True]])
    np.testing.assert_array_equal(resumed.transfer, [[0, 0, 1]])


def test_shared_limits(dtype):
    data = sheets(dtype)
    data.update(pairs=np.array([[0, 3], [4, 0], [1, 3], [2, 5]]), dt=1,
                conductance=[1, 3, 1, 8], capacity=[1, 1, 1, .25, 3, 0])
    result = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(result.transfer, [[.125, -.75, .125, 0]])
    np.testing.assert_array_equal(result.water, [[.125, .875, 1, .25, .75, 0]])


def test_no_reexport(dtype):
    data = sheets(dtype)
    data.update(pairs=np.array([[0, 3], [0, 4]]), dt=8)
    data['water'][:] = [.25, 0, 0, 2, 0, 0]
    result = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(result.transfer, [[-2, .25]])
    np.testing.assert_array_equal(result.water, [[2, 0, 0, 0, .25, 0]])


def test_wet_dry_reversal(dtype):
    data = sheets(dtype)
    data.update(pairs=np.array([[0, 3], [1, 4], [2, 5]]), dt=1)
    first = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(first.water, [[0, 0, 0, 1, 1, 1]])
    np.testing.assert_array_equal(first.moisture, [[0, .5]])
    np.testing.assert_array_equal(first.node_force[:, :3], 0)
    data.update(water=first.water, damage=first.damage, dt=2)
    second = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(second.transfer, [[-1, -1, -1]])
    np.testing.assert_array_equal(second.water, [[1, 1, 1, 0, 0, 0]])
    np.testing.assert_array_equal(second.moisture, [[1, 0]])
    np.testing.assert_array_equal(second.reference_metric, [[np.diag([9, .5625]), np.diag([4, 4])]])
    np.testing.assert_array_equal(second.node_force[:, 3:], 0)


def test_shared_face_mass(dtype):
    data = sheets(dtype)
    reference = np.array([[0, 0], [2, 0], [0, 1], [2, 1], [0, 0], [2, 0], [0, 2]], dtype)
    data.update(reference=reference, position=np.pad(reference, ((0, 0), (0, 1)))[None],
                faces=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]]), pairs=np.array([[1, 4]]),
                density=[3, 6, 3], water=np.array([[0, 3, 0, 0, 0, 0, 0]], dtype),
                alpha_warp=.5, alpha_weft=0, warp=2, weft=2, shear=1, fixed=False)
    result = model.cloth_seam_water(**data)
    np.testing.assert_array_equal(result.transfer, [[.25]])
    check(result.moisture, [[11/36, 11/36, 1/24]])
    check(result.node_force[0, 1], [((1 + 11/72)**2 - 1)/2, 0, 0])


@pytest.mark.parametrize('case', ['empty', 'inactive', 'failed', 'zero_dt', 'equal_ratio'])
def test_stationary(dtype, case):
    data = sheets(dtype)
    if case == 'empty':
        data['pairs'] = np.empty((0, 2), int)
    elif case == 'inactive':
        data['active'] = False
    elif case == 'failed':
        data['damage'] = 1
    elif case == 'zero_dt':
        data.update(dt=0, damage_rate=10)
    else:
        data['water'][0, 3] = 2
    result = model.cloth_seam_water(**data)
    assert result.transfer.shape == (1, len(data['pairs']))
    np.testing.assert_array_equal(result.transfer, 0)
    np.testing.assert_array_equal(result.water, data['water'])
    np.testing.assert_array_equal(result.damage, int(case == 'failed'))
    assert result.valid.all()


def test_network_batch(dtype):
    rng = np.random.default_rng(5403)
    data = sheets(dtype, 129)
    pairs = np.array([[0, 3], [4, 0], [1, 3], [5, 2], [1, 5], [3, 2], [0, 3]])
    shape = (129, len(pairs))
    data.update(pairs=pairs, conductance=rng.uniform(.1, 3, shape).astype(dtype),
                damage=rng.integers(0, 5, shape).astype(dtype)/4,
                damage_rate=rng.integers(0, 4, shape).astype(dtype)/2,
                active=rng.random(shape) > .2, dt=rng.choice([.125, .5, 1], 129).astype(dtype),
                water=rng.uniform(0, 1, (129, 6)).astype(dtype), capacity=1)
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = model.cloth_seam_water(**data)
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)
    incidence = np.eye(6)[pairs[:, 1]] - np.eye(6)[pairs[:, 0]]
    for env, initial in enumerate(data['water'].astype(np.float64)):
        step = float(data['dt'][env])
        active = data['active'][env]
        damage = np.minimum(1., data['damage'][env] + active*step*data['damage_rate'][env])
        np.testing.assert_array_equal(result.damage[env], damage)
        np.testing.assert_array_equal(result.failed[env], damage == 1)
        np.testing.assert_array_equal(result.connected[env], active & (damage < 1))
        gradient = -incidence @ (initial / [1, 1, 1, 2, 2, 2])
        flux = gradient * active * (1 - damage) * data['conductance'][env]
        requests = step * flux[:, None] * incidence
        incoming = requests.clip(min=0).sum(axis=0)
        outgoing = (-requests).clip(min=0).sum(axis=0)
        actual = []
        for row, rate in zip(requests, flux, strict=True):
            limits = [1.]
            for node, amount in enumerate(row):
                if amount > 0:
                    limits.append((1 - initial[node])/incoming[node])
                elif amount < 0:
                    limits.append(initial[node]/outgoing[node])
            actual.append(rate * step * min(limits))
        exchange = actual @ incidence
        final = initial + exchange
        check(result.flux[env], flux)
        check(result.transfer[env], actual)
        check(result.exchange[env], exchange)
        check(result.water[env], final)
        check(result.water[env].sum(), initial.sum())
        check(result.moisture[env], [final[:3].sum()/3, final[3:].sum()/6])
        check(result.stretch[env, :, 0], [1 + final[:3].sum()/6, 1 + final[3:].sum()/24])
    assert np.all((result.water >= 0) & (result.water <= 1))


def test_material_reindex(dtype):
    data = sheets(dtype)
    data.update(pairs=np.array([[0, 4], [2, 3]]), conductance=[1, 2], damage=[.5, .25], density=[3, 6])
    base = model.cloth_seam_water(**data)
    order = np.array([4, 0, 2, 5, 3, 1])
    inverse = np.argsort(order)
    data['reference'] = data['reference'][data['faces'][::-1]]
    data['faces'] = inverse[data['faces'][::-1]]
    data['pairs'] = inverse[data['pairs'][::-1]]
    for name in ('position', 'water'):
        data[name] = data[name][:, order]
    data['fixed'] = np.array(data['fixed'])[order]
    for name in ('conductance', 'damage', 'density', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear'):
        data[name] = data[name][::-1]
    changed = model.cloth_seam_water(**data)
    for name, value in base._asdict().items():
        expected = value[:, order] if value.shape[1] == 6 else value[:, ::-1]
        np.testing.assert_array_equal(getattr(changed, name), expected)


def _inputs(case, count):
    data = sheets(np.float32, count)
    data.update(pairs=np.array([[0, 3], [1, 4], [2, 5]]), damage=[.125, .5, .25],
                damage_rate=[.5, .25, .75], active=[True, True, True])
    if case == 'dynamic':
        data['position'][:, 3:] = data['position'][:, :3]
        pairs = np.broadcast_to(data['pairs'], (count, 3, 2)).copy()
        pairs[1::2] = [[2, 4], [3, 0], [1, 5]]
        data.update(pairs=pairs, water=np.tile(np.array([.75, .25, 1, 0, .5, .125], np.float32), (count, 1)))
    elif case == 'break':
        data.update(damage=[.875, .25, .625], damage_rate=[.75, 4., 2.], active=[True, False, True])
    elif case == 'reverse':
        data['water'][:] = [0, 0, 0, 2, 1, .5]
    elif case == 'shared':
        dry = np.array([[0, 0], [2, 0], [0, 1], [2, 1], [0, 0], [2, 0], [0, 2]], np.float32)
        data.update(reference=dry, faces=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]]),
                    position=np.tile(np.pad(dry, ((0, 0), (0, 1))), (count, 1, 1)),
                    pairs=np.array([[1, 4], [5, 1], [2, 4]]), density=[3, 6, 3],
                    water=np.tile(np.array([0, 3, 1, 0, 0, 0, 0], np.float32), (count, 1)),
                    alpha_warp=.25, alpha_weft=-.125, warp=2, weft=3, shear=1,
                    fixed=[False, True, True, False, False, False, False])
    elif case in ('supply', 'space', 'duplicate'):
        data.update(conductance=[8., 12., 6.], dt=1., damage_rate=0.)
        if case == 'space':
            data.update(pairs=np.array([[0, 3], [3, 1], [2, 3]]), capacity=1.)
            data['water'][:, 3] = .875
        else:
            data['pairs'] = np.array([[0, 3], [4, 0], [0, 3 if case == 'duplicate' else 5]])
    elif case == 'relay':
        data.update(pairs=np.array([[0, 3], [3, 1], [2, 4]]), dt=1., conductance=10., damage_rate=0.)
        data['water'][:] = [1., 0., 0., .125, 0., 0.]
    elif case == 'empty':
        data.update(pairs=np.empty((0, 2), int), damage=0., damage_rate=0., active=True)
    elif case == 'inactive':
        data.update(active=False, damage_rate=8.)
    elif case == 'failed':
        data.update(damage=1.)
    elif case == 'zero_dt':
        data.update(dt=0.)
    elif case == 'invalid_wet':
        data.update(alpha_warp=[-3., .25])
    elif case == 'corners':
        data['reference'] = data['reference'][data['faces']]
        data['reference'][1, 1] = [2., .5]
        data['position'][:, 4, 2] = .25
    elif case == 'tail':
        rng = np.random.default_rng(154)
        pairs = np.array([[0, 3], [4, 0], [1, 3], [5, 2], [1, 5], [3, 2], [0, 3]])
        shape = (count, len(pairs))
        active = rng.random(shape) > .25
        active[::4] = False
        data.update(pairs=pairs, conductance=rng.uniform(.1, 3., shape).astype(np.float32),
                    damage=rng.uniform(0., .95, shape).astype(np.float32), active=active,
                    damage_rate=rng.uniform(0., 1., shape).astype(np.float32),
                    dt=rng.choice([.125, .5, 1.], count).astype(np.float32),
                    water=rng.random((count, 6), dtype=np.float32), capacity=1., fixed=rng.random((count, 6)) < .3)
        data['position'] += rng.uniform(-.1, .1, data['position'].shape).astype(np.float32)
    return data


def _expected(data):
    if data['pairs'].ndim == 2:
        return numpy_ref(**data)
    rows = [numpy_ref(**dict(data, pairs=pair, position=data['position'][index:index + 1],
                             water=data['water'][index:index + 1])) for index, pair in enumerate(data['pairs'])]
    return type(rows[0])(*(np.concatenate(parts) for parts in zip(*rows, strict=True)))


def _check(actual, expected, data):
    assert actual._fields == expected._fields == BINDING.writes
    force = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(force, (slice(None), data['faces']), abs(expected.face_force.astype(np.float64)))
    amounts = np.zeros_like(expected.water, dtype=np.float64)
    for side in range(2):
        np.add.at(amounts, (np.arange(len(amounts))[:, None], data['pairs'][..., side]),
                  abs(expected.transfer.astype(np.float64)))
    scales = dict(exchange=amounts, node_force=force, reaction=force)
    ratios = {}
    for name, value, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert value.dtype == ref.dtype and value.shape == ref.shape
        if ref.dtype == np.bool_:
            np.testing.assert_array_equal(value, ref)
            continue
        scale = scales.get(name, abs(ref.astype(np.float64)))
        error = abs(value.astype(np.float64) - ref)
        ratios[name] = float(np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)), initial=0))
        assert ratios[name] <= 1, (name, ratios[name])
    off = ~expected.connected
    np.testing.assert_array_equal(actual.flux[off], 0.)
    np.testing.assert_array_equal(actual.transfer[off], 0.)
    isolated = ~expected.connected.any(axis=1)
    np.testing.assert_array_equal(actual.exchange[isolated], 0.)
    np.testing.assert_array_equal(actual.water[isolated], data['water'][isolated])
    np.testing.assert_array_equal(actual.damage[off], expected.damage[off])
    fixed = np.asarray(data['fixed'])[..., None]
    np.testing.assert_array_equal(actual.reaction, np.where(fixed, -actual.node_force, 0.))
    for field in actual[8:14]:
        np.testing.assert_array_equal(field[~expected.valid], 0.)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('basic', 1), ('dynamic', 7), ('break', 3), ('reverse', 5), ('shared', 4), ('supply', 1), ('space', 2),
    ('duplicate', 1), ('relay', 3), ('empty', 1), ('inactive', 2), ('failed', 1), ('zero_dt', 7),
    ('invalid_wet', 3), ('corners', 5), ('tail', 129),
])
def test_step(level, case, count, tmp_path):
    from neuron_sim.cloth.seams.cloth_seam_water import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(case, count)
    assert kernel.BINDING is BINDING
    program = kernel.build(faces=data['faces'], vertices=data['water'].shape[1], seams=data['pairs'].shape[-2])
    assert program.reads == BINDING.reads and program.writes == BINDING.writes
    assert 0 < program.sbuf_peak <= CAPACITY
    launches = 0

    def compiled(self, *args):
        nonlocal launches
        assert self is program
        folder = tmp_path / str(launches)
        folder.mkdir()
        launches += 1
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, outputs = compile_trn2(self.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for index in (1, 2, -1):
            assert np.isin(outputs[index], [0., 1.]).all()
        return outputs

    frames = 2 if case == 'break' else 1
    for _ in range(frames):
        original = {name: np.array(value, copy=True) for name, value in data.items()}
        expected = _expected(data)
        with patch.object(kernel, 'build', return_value=program):
            with simulator_only() if level == 'nki' else patch.object(Kernel, 'simulate_batch', compiled):
                actual = kernel.cloth_seam_water(**data)
        for name, value in original.items():
            np.testing.assert_array_equal(data[name], value)
        _check(actual, expected, data)
        if case == 'dynamic':
            assert not np.array_equal(actual.water[0], actual.water[1])
            for field in actual:
                np.testing.assert_array_equal(field[::2], np.broadcast_to(field[0], field[::2].shape))
        if case == 'break':
            assert actual.failed[:, [0, 2]].all() and not actual.connected.any()
            data.update(damage=actual.damage, water=actual.water, damage_rate=0.)
        if case == 'relay':
            np.testing.assert_allclose(actual.transfer[:, 1], .125, rtol=16 * np.finfo(np.float32).eps)
    if level == 'trn2':
        assert launches == frames * ((count + 127) // 128)
