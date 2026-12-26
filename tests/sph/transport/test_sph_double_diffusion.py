"""Closed two-particle recurrence and reservoir balances for double diffusion.

The kernel cases compare every exit after each independent float32 frame.
"""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.transport.sph_double_diffusion.reference import sph_double_diffusion
from tests.support import compiled as compiled_support

STATE = ('pos', 'vel', 'temperature', 'concentration', 'cumulative_heat', 'cumulative_exchange')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def particles(dtype, count=1):
    def rows(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    pos = rows([[0, 0, 0], [.375, 0, 0]])
    pos[:, 1, 0] += np.arange(count) / 512
    return dict(pos=pos, vel=rows([[.125, 0, 0], [0, -.125, 0]]), mass=rows([1, 3]),
                valid=np.ones((count, 2), bool), temperature=rows([1, -1]), concentration=rows([.25, .75]),
                heat_capacity=rows([2, 5]), conductivity=rows([.5, 1]), diffusivity=.125,
                reference_density=2, reference_temperature=0, reference_concentration=.5,
                thermal_expansion=1/16, solutal_contraction=.25, gravity=rows([1, -2, -8]),
                acceleration=rows([[.25, 0, .125], [0, .25, 0]]), smoothing_length=1, capacity=1,
                dt=np.linspace(.0625, .125, count, dtype=dtype))


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('mode', ['opposite', 'aligned', 'heat_only', 'solute_only', 'neither'])
def test_pair_history(dtype, mode):
    data = particles(dtype, 129)
    if mode == 'aligned':
        data['concentration'] = 1 - data['concentration']
    if mode in ('heat_only', 'neither'):
        data['diffusivity'] = 0
    if mode in ('solute_only', 'neither'):
        data['conductivity'].fill(0)
    pos, vel, temp, conc = (data[key].astype(float) for key in STATE[:4])
    step = data['dt'].astype(float)[:, None]
    mass = data['mass'].astype(float)
    capacity = data['heat_capacity'].astype(float)
    energy = (temp * capacity).sum(axis=1)
    solute = (conc * mass).sum(axis=1)
    momentum = (vel * mass[..., None]).sum(axis=1)
    heat_history = np.zeros_like(temp)
    solute_history = np.zeros_like(conc)
    for _ in range(3):
        distance = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
        assert np.all(distance < 1)
        laplacian = 45 * (1 - distance) / np.pi
        conductance = 0 if mode in ('solute_only', 'neither') else (2/3) * (3/4)
        power = conductance * laplacian * (temp[:, 1] - temp[:, 0])
        rate = data['diffusivity'] * 1.5 * laplacian * (conc[:, 1] - conc[:, 0])
        heat = step * np.column_stack((power, -power))
        transfer = step * np.column_stack((rate, -rate))
        heat_history += heat
        solute_history += transfer
        temp += heat / capacity
        conc += transfer / mass
        delta = (conc - .5) / 2 - temp / 8
        force = (mass * delta / 2)[..., None] * np.array([1, -2, -8])
        background = data['acceleration'].astype(float)
        total = background + force / mass[..., None]
        momentum += step * (force + background * mass[..., None]).sum(axis=1)
        vel += step[..., None] * total
        pos += step[..., None] * vel

        result = sph_double_diffusion(**data)
        expected = dict(temperature=temp, concentration=conc, heat_exchange=heat, exchange=transfer,
                        cumulative_heat=heat_history, cumulative_exchange=solute_history,
                        pair_heat_rate=(heat / step)[:, None], pair_exchange=transfer[:, None],
                        density_delta=delta, buoyancy_force=force, buoyancy_acc=force / mass[..., None],
                        acceleration=total, vel=vel, pos=pos)
        for name, reference in expected.items():
            check(result[name], reference, dtype)
        for field, amount in [('temperature', heat), ('concentration', transfer)]:
            if not amount.any():
                np.testing.assert_array_equal(result[field], data[field])
        check((result['temperature'] * data['heat_capacity']).sum(axis=1), energy, dtype)
        check((result['concentration'] * data['mass']).sum(axis=1), solute, dtype)
        check((result['vel'] * data['mass'][..., None]).sum(axis=1), momentum, dtype)
        data.update({name: result[name] for name in STATE})


@pytest.mark.parametrize('cancel', [True, False])
def test_single_buoyancy(dtype, cancel):
    data = particles(dtype)
    data.update(capacity=0, concentration=np.array([[.75, .25] if cancel else [.25, .75]], dtype))
    result = sph_double_diffusion(**data)
    np.testing.assert_array_equal(result['count'], [1])
    np.testing.assert_array_equal(result['overflow'], [True])
    delta = np.array([[0, 0] if cancel else [-.25, .25]])
    np.testing.assert_array_equal(result['density_delta'], delta)
    vel = data['vel'] + (data['acceleration'] + delta[..., None] * data['gravity'] / 2) / 16
    np.testing.assert_array_equal(result['vel'], vel)
    np.testing.assert_array_equal(result['pos'], data['pos'] + vel / 16)


def test_fixed_reservoir(dtype):
    data = particles(dtype, 2)
    data.update(fixed=[[True, False], [True, True]], diffusivity=100)
    result = sph_double_diffusion(**data)
    for name in STATE[:4]:
        np.testing.assert_array_equal(result[name][data['fixed']], data[name][data['fixed']])
    np.testing.assert_array_equal(result['buoyancy_force'][data['fixed']], 0)
    np.testing.assert_array_equal(result['exchange'], [[2.25, -2.25], [0, 0]])
    np.testing.assert_array_equal(result['concentration'][0], [.25, 0])
    received = 45 * .625 / np.pi / 16
    check(result['heat_exchange'], [[-received, received], [0, 0]], dtype)
    check(result['temperature'][0], [1, -1 + received / 5], dtype)


@pytest.mark.parametrize('reason', ['invalid', 'mass', 'capacity', 'nonfinite'])
def test_inactive(dtype, reason):
    data = particles(dtype)
    field, value = {'invalid': ('valid', False), 'mass': ('mass', 0), 'capacity': ('heat_capacity', 0),
                    'nonfinite': ('temperature', np.nan)}[reason]
    data[field][0, 0] = value
    data.update(cumulative_heat=7, cumulative_exchange=-2)
    result = sph_double_diffusion(**data)
    np.testing.assert_array_equal(result['active'], [[False, True]])
    np.testing.assert_array_equal(result['count'], [0])
    for name in STATE[:4]:
        np.testing.assert_array_equal(result[name][0, 0], data[name][0, 0])
    for name in ('density_delta', 'buoyancy_force', 'acceleration', 'heat_exchange', 'exchange'):
        np.testing.assert_array_equal(result[name][0, 0], 0)
    np.testing.assert_array_equal(result['cumulative_heat'], 7)
    np.testing.assert_array_equal(result['cumulative_exchange'], -2)


def test_shared_center(dtype):
    pos = np.zeros((1, 3, 3), dtype)
    pos[0, :, 0] = [0, -.625, .625]
    result = sph_double_diffusion(
        pos, np.zeros_like(pos), [[1, 1, 1]], [[True, True, True]], [[0, 1, 3]], [[1, 0, 0]],
        heat_capacity=2, conductivity=1, diffusivity=10, reference_density=1, reference_temperature=1,
        reference_concentration=.25, thermal_expansion=.125, solutal_contraction=.25,
        gravity=[0, 0, -4], acceleration=np.zeros_like(pos), smoothing_length=1, capacity=2, dt=.125)
    np.testing.assert_array_equal(result['pair'], [[[0, 1], [0, 2]]])
    np.testing.assert_array_equal(result['overflow'], False)
    kernel = 45 * .375 / np.pi
    temp = [[kernel / 4, 1 - kernel / 16, 3 - 3 * kernel / 16]]
    conc = np.array([[0, .5, .5]])
    check(result['temperature'], temp, dtype)
    check(result['concentration'], conc, dtype)
    check(result['pair_exchange'], [[[-.5, .5], [-.5, .5]]], dtype)
    check(result['density_delta'], (conc - .25) / 4 - (np.array(temp) - 1) / 8, dtype)


def test_local_reset_and_crossing(dtype):
    data = particles(dtype, 7)
    data['vel'][3, 1, 0] = 16
    data['dt'][0] = 0
    first = sph_double_diffusion(**data)
    for name in STATE[:4]:
        np.testing.assert_array_equal(first[name][0], data[name][0])
        first[name][2] = data[name][2]
    data.update({name: first[name] for name in STATE}, reset=np.arange(7) == 2)
    result = sph_double_diffusion(**data)
    np.testing.assert_array_equal(result['count'], [1, 1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(result['pair'][3], [[-1, -1]])
    for amount, history in [('heat_exchange', 'cumulative_heat'), ('exchange', 'cumulative_exchange')]:
        np.testing.assert_array_equal(result[amount][3], 0)
        assert first[history][2].any()
        expected = first[history].copy()
        expected[2] = 0
        np.testing.assert_array_equal(result[history], expected + result[amount])
    kernel = 45 * (1 - .375 - 2/512) / np.pi
    received = float(data['dt'][2]) * kernel
    check(result['cumulative_heat'][2], [-received, received], dtype)
    check(result['cumulative_exchange'][2], np.array([1, -1]) * received * 3/32, dtype)
    for name in ('temperature', 'concentration'):
        np.testing.assert_array_equal(result[name][3], first[name][3])


KERNEL_STATE = ('temperature', 'concentration', 'pos', 'vel', 'cumulative_heat', 'cumulative_exchange')


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    if request.param == 'nki':
        return None
    compiler = compiled_support.fresh()

    def compiled(kernel, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _case(mode, nenv):
    def rows(values):
        return np.repeat(np.array([values], np.float32), nenv, axis=0)

    pos = rows([[.125, .0625, .125], [-.25, .0625, .125], [.375, -.125, .25]])
    pos[:, 1, 0] += np.arange(nenv) / 2048
    data = dict(pos=pos, vel=rows([[.125, -.25, 0], [-.25, 0, .125], [0, .25, -.125]]),
                mass=rows([1, 2, 1.5]), valid=np.ones((nenv, 3), bool), temperature=rows([1, -1, .5]),
                concentration=rows([.25, .75, .625]), heat_capacity=[2, 5, 3], conductivity=[.5, 1, .75],
                diffusivity=.125, reference_density=[2, 2.5, 3], reference_temperature=0,
                reference_concentration=.5, thermal_expansion=.0625, solutal_contraction=.25,
                gravity=rows([1, -2, -8]), acceleration=rows([[.25, 0, .125], [0, .25, 0], [0, 0, .5]]),
                smoothing_length=1., capacity=3, dt=np.linspace(.03125, .0625, nenv, dtype=np.float32),
                cumulative_heat=rows([.5, -.25, .125]), cumulative_exchange=rows([-.5, .25, 0]))
    if mode == 'heat':
        data.update(diffusivity=0.)
    elif mode == 'solute':
        data.update(conductivity=0., diffusivity=.375)
    elif mode == 'cancel':
        data.update(mass=rows([1, 1, 1]), temperature=rows([1, 3, 2]), concentration=rows([.25, .75, .5]),
                    reference_concentration=0., reference_density=2., heat_capacity=1., conductivity=1.,
                    diffusivity=.5)
    elif mode == 'limited':
        data.update(diffusivity=100., concentration=rows([.9, .01, .05]))
    elif mode == 'reservoir':
        data.update(fixed=rows([1, 0, 1]).astype(bool), diffusivity=20.)
        data['fixed'][0] = True
    elif mode == 'overflow':
        data.update(capacity=1)
        data['valid'][1, 0] = False
        data['valid'][2] = False
        pos[3, 0, 1] = 2
    elif mode == 'inactive':
        data['mass'][0, 1] = 0
        pos[1, 0, 2] = np.nan
        data['gravity'][2, 1] = np.inf
        data['dt'][3] = 0
        data['heat_capacity'] = rows([2, 5, 3])
        data['heat_capacity'][4, 2] = -1
        data['temperature'][5, 1] = np.nan
    elif mode == 'empty':
        data.update(capacity=0)
    elif mode == 'coincident':
        pos[:, 1] = pos[:, 0]
        data.update(smoothing_length=.875, capacity=4)
    elif mode == 'cells':
        data.update(smoothing_length=.7)
        pos[:, :, 0] = [2.1, -2.1, .7]
    elif mode == 'grid':
        data.update(smoothing_length=.625)
        pos[:] = [[-.625, 0., .625], [-.5, .25, .75], [-.625, 0., -.625]]
        pos[1:, :, 1] += np.array([1, -1, 513, -513, 2**23, -(2**23)], np.float32)[:, None] * .625
    elif mode == 'history':
        pos[-1, 0, 0] = .86
        data['vel'][-1, 0, 0] = -2
        data['valid'][::5, 2] = False
    return data


def _compare(actual, expected, data):
    assert actual.keys() == expected.keys()
    frozen = ~expected['active'] | data.get('fixed', False)
    peak = 0.
    for name, reference in expected.items():
        result = actual[name]
        assert result.shape == reference.shape and result.dtype == reference.dtype, name
        if reference.dtype != np.float32:
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(reference), err_msg=name)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite], err_msg=name)
        if name in KERNEL_STATE[:4]:
            unchanged = frozen | (np.broadcast_to(data['dt'], (len(frozen),))[:, None] == 0)
            if name in ('temperature', 'concentration'):
                unchanged |= expected['heat_exchange' if name == 'temperature' else 'exchange'] == 0
            np.testing.assert_array_equal(result[unchanged].view('u4'), reference[unchanged].view('u4'), err_msg=name)
        target = reference[finite].astype(np.float64)
        ratio = np.abs(result[finite] - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
        peak = max(peak, ratio.max(initial=0.))
        assert peak <= 1, (name, peak)


@pytest.mark.parametrize(('mode', 'nenv'), [
    ('heat', 1), ('solute', 7), ('cancel', 1), ('limited', 7), ('reservoir', 7), ('overflow', 7),
    ('inactive', 7), ('empty', 1), ('coincident', 7), ('cells', 1), ('grid', 7), ('history', 129), ('coupled', 7),
])
@pytest.mark.simulator
@pytest.mark.compiled
def test_frame(launch, mode, nenv):
    from neuron_sim.sph.transport.sph_double_diffusion import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    reference = _case(mode, nenv)
    inputs = reference.copy()
    for step in range(3 if mode == 'history' else 1):
        if step:
            inputs['reset'] = reference['reset'] = np.arange(nenv) % 3 == step
        expected = sph_double_diffusion(**reference)
        with simulator_only() if launch is None else nullcontext():
            actual = device.run(**inputs, launch=launch)
        _compare(actual, expected, reference)
        if mode == 'cancel':
            assert actual['heat_exchange'].any() and actual['exchange'].any()
            np.testing.assert_array_equal(actual['density_delta'], 0.)
        if mode == 'history':
            if step == 0:
                initial = actual['count'][-1]
            else:
                assert actual['count'][-1] > initial
        for name in KERNEL_STATE:
            inputs[name], reference[name] = actual[name], expected[name]


@pytest.mark.simulator
@pytest.mark.compiled
def test_grid_range(launch):
    from neuron_sim.sph.transport.sph_double_diffusion import kernel as device

    data = _case('coupled', 1)
    data['pos'][0, 1, 2] = -(2**24)
    with pytest.raises(ValueError, match='cell widths'):
        device.run(**data, launch=launch)
