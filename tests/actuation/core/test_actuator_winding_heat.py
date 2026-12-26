"""Closed-form thermal cases and an independent augmented matrix exponential.

Exercise independent winding histories on NKI and scheduled physical-memory BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.core.actuator_winding_heat import reference as heat
from neuron_sim.actuation.core.actuator_winding_heat import reference as numpy_ref
from tests.support.chip_probe import resources

dtypes = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, (ratio, actual, expected)


def reference_case(dtype, width=2):
    shape = (1, 1, width)
    return dict(actuator_moment=np.ones((*shape, 1), dtype), qvel=np.zeros((1, 1), dtype),
                current=np.zeros(shape, dtype), temperature=np.full(shape, 20, dtype), voltage=0,
                resistance=2, inductance=np.eye(width), timestep=0.5, emf_constant=1, torque_constant=3,
                current_limit=4, reference_temperature=20, temperature_coeff=1/128, capacity=2, ambient=20,
                conductance=0, coupling=np.zeros((width, width)), onset=60, cutoff=100)


@dtypes
@pytest.mark.parametrize('cooling', [0, 1.5])
def test_single(dtype, cooling):
    data = reference_case(dtype, 1)
    data.update(voltage=-100, conductance=cooling, capacity=4)
    data['temperature'].fill(80)
    result = heat.run(**data)
    resistance = 2 * (1 + 60/128)
    power = resistance * 4
    expected = 80 + power / 8 if not cooling else 20 + power/cooling + (60 - power/cooling) * np.exp(-cooling/8)
    reference_check(result.temperature, expected, dtype)
    for field, value in [('resistance', resistance), ('current_limit', 2), ('current', -2), ('copper_loss', power),
                         ('actuator_force', -6), ('torque', -6), ('qfrc_actuator', -6)]:
        np.testing.assert_array_equal(getattr(result, field), value)


@dtypes
def test_cross_heating(dtype):
    data = reference_case(dtype)
    data.update(capacity=[2, 6], coupling=[[0, 3], [3, 0]], enabled=[True, False], voltage=[0, 100])
    data['temperature'][0, 0, 0] = 80
    data['current'][0, 0, 1] = 9
    result = heat.run(**data)
    difference = 60 * np.exp(-1)
    reference_check(result.temperature, [35 + 0.75*difference, 35 - 0.25*difference], dtype)
    reference_check(result.temperature @ np.array([2, 6], dtype), 280, dtype)
    np.testing.assert_array_equal(result.current_limit[0, 0], [2, 0])
    for field in (result.current, result.copper_loss, result.actuator_force, result.torque):
        np.testing.assert_array_equal(field, 0)


@dtypes
def test_open_winding_reconnect(dtype):
    data = reference_case(dtype)
    data.update(voltage=[100, -100], enabled=[True, False], coupling=[[0, 2], [2, 0]], inductance=[[2, 1], [1, 2]])
    first = heat.run(**data)
    rise = 4 * (1 - np.exp(-1))
    reference_check(first.temperature, [24 + rise, 24 - rise], dtype)
    np.testing.assert_array_equal(first.current[0, 0], [4, 0])
    data.update(current=first.current, temperature=first.temperature, enabled=True, voltage=0)
    second = heat.run(**data)
    resistance = 2 + np.array([4 + rise, 4 - rise]) / 64
    reference_check(second.resistance, resistance, dtype)
    reference_check(second.current, np.linalg.solve(data['inductance'] + np.diag(resistance/2), [8, 4]), dtype)


@dtypes
def test_derating_history(dtype):
    data = reference_case(dtype)
    data.update(voltage=[100, -100], onset=24, cutoff=56, capacity=[2, 16])
    start = np.array([20., 20.])
    for _ in range(12):
        result = heat.run(**data)
        limit = np.minimum(4, (56 - start)/8)
        power = (2 + (start - 20)/64) * limit**2
        start = start + power / [4, 32]
        reference_check(result.current_limit, limit, dtype)
        reference_check(result.current, limit * [1, -1], dtype)
        reference_check(result.copper_loss, power, dtype)
        reference_check(result.temperature, start, dtype)
        data.update(current=result.current, temperature=result.temperature)


@dtypes
def test_cutoff_then_cooling(dtype):
    data = reference_case(dtype)
    data.update(voltage=100, conductance=2)
    data['temperature'][0, 0] = [108, 28]
    first = heat.run(**data)
    np.testing.assert_array_equal(first.current[0, 0], [0, 4])
    assert first.copper_loss[0, 0, 0] == 0
    data.update(current=first.current, temperature=first.temperature)
    second = heat.run(**data)
    reference_check(second.current[0, 0, :1], (80 - 88 * np.exp(-0.5))/10, dtype)


@dtypes
def test_zero_step(dtype):
    data = reference_case(dtype)
    data.update(timestep=0, coupling=[[0, 4], [4, 0]], conductance=2)
    data['temperature'][0, 0] = [34, 80]
    data['current'][0, 0] = [1, -3]
    result = heat.run(**data)
    np.testing.assert_array_equal(result.current[0, 0], [1, -2])
    assert result.temperature.tobytes() == data['temperature'].tobytes()


def _network(start, power, capacity, cooling, links, dt):
    generator = np.zeros((4, 4))
    for row in range(3):
        for column in range(3):
            generator[row, column] += links[row, column]
            generator[row, row] -= links[row, column]
        generator[row, row] -= cooling[row]
        generator[row, 3] = power[row] + cooling[row] * 20
        generator[row] *= dt / capacity[row]
    term = np.append(start, 1.)
    total = term.copy()
    for order in range(1, 24):
        term = generator @ term / order
        total += term
    return total[:3]


@dtypes
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_network(dtype, nenv):
    rng = np.random.default_rng(2701)
    shape = (nenv, 2, 3)
    data = reference_case(dtype, 3)
    capacity = np.array([[2, 3, 5], [4, 2, 6]])
    cooling = np.array([1, 0, 0.5])
    links = np.array([[[0, 1, 0], [1, 0, 2], [0, 2, 0]], [[0, 0, 1], [0, 0, 2], [1, 2, 0]]])
    inductance = np.array([[2, -0.5, 0], [-0.5, 3, 1], [0, 1, 4]])
    data.update(capacity=capacity, conductance=cooling, coupling=links, inductance=inductance, timestep=0.125,
                actuator_moment=rng.uniform(-1, 1, (*shape, 2)).astype(dtype),
                qvel=rng.normal(size=(nenv, 2)).astype(dtype),
                temperature=rng.uniform(20, 50, shape).astype(dtype), current=rng.uniform(-1, 1, shape).astype(dtype),
                voltage=rng.uniform(-8, 8, shape).astype(dtype), torque_constant=[1, 2, 3], emf_constant=0.5)
    initial = {name: data[name].copy() for name in ('current', 'temperature')}
    amps, start = (value.astype(float) for value in initial.values())
    moment = data['actuator_moment'].astype(float)
    for _ in range(4):
        result = heat.run(**data)
        resistance = 2 + (start - 20) / 64
        for env, group in np.ndindex(shape[:2]):
            index = (env, group)
            emf = moment[index] @ data['qvel'][env] / 2
            system = inductance + np.diag(resistance[index]/8)
            residual = data['voltage'][index] - emf - resistance[index] * amps[index]
            amps[index] = np.clip(amps[index] + np.linalg.solve(system, residual/8), -4, 4)
            start[index] = _network(start[index], amps[index]**2 * resistance[index], capacity[group],
                                    cooling, links[group], 0.125)
        force = amps * [1, 2, 3]
        terms = moment * force[..., None]
        assert not result.bad_env.any()
        reference_check(result.resistance, resistance, dtype)
        reference_check(result.current, amps, dtype)
        reference_check(result.temperature, start, dtype)
        reference_check(result.copper_loss, resistance * amps**2, dtype)
        reference_check(result.actuator_force, force, dtype)
        reference_check(result.torque, force.sum(-1), dtype, np.abs(force).sum(-1))
        reference_check(result.qfrc_actuator, terms.sum((1, 2)), dtype, np.abs(terms).sum((1, 2)))
        for name in initial:
            np.testing.assert_array_equal(data[name], initial[name])
            data[name] = getattr(result, name)
            initial[name] = data[name].copy()


@dtypes
def test_bad_environment(dtype):
    data = reference_case(dtype)
    for name in ('current', 'temperature', 'actuator_moment', 'qvel'):
        data[name] = data[name].repeat(2, axis=0)
    data.update(inductance=np.array([np.eye(2), np.ones((2, 2))])[:, None], voltage=4)
    result = heat.run(**data)
    np.testing.assert_array_equal(result.bad_env, [False, True])
    for field in result[:-1]:
        np.testing.assert_array_equal(field[1], 0)
    reference_check(result.temperature[0], 20.5, dtype)


@dtypes
@pytest.mark.parametrize('invalid', [dict(capacity=0), dict(conductance=-1), dict(onset=100),
                                    dict(coupling=[[0, 1], [0, 0]]), dict(coupling=[[0, -1], [-1, 0]]),
                                    dict(coupling=np.eye(2)), dict(ambient=np.nan), dict(reference_temperature=200)])
def test_invalid(dtype, invalid):
    with pytest.raises(ValueError):
        heat.run(**(reference_case(dtype) | invalid))


CASES = ['cross', 'derate', 'reconnect', 'cooldown', 'zero', 'bad', 'dynamic', 'history', 'tail', 'dense',
         'single', 'coupled_history']


def kernel_case(case):
    nenv = {'single': 1, 'cross': 1, 'tail': 129, 'dense': 2048}.get(case, 7)
    width = 1 if case == 'single' else 3
    shape = (nenv, 2, width)
    rng = np.random.default_rng(127)
    links = np.array([[0, 1, .5], [1, 0, 2], [.5, 2, 0]], np.float32)[:width, :width]
    matrix = np.array([[2, -.25, 0], [-.25, 3, .5], [0, .5, 4]], np.float32)[:width, :width]
    inputs = dict(actuator_moment=rng.uniform(-1, 1, (*shape, 2)).astype(np.float32),
                  qvel=rng.normal(size=(nenv, 2)).astype(np.float32),
                  current=rng.uniform(-1, 1, shape).astype(np.float32),
                  temperature=rng.uniform(20, 55, shape).astype(np.float32),
                  voltage=rng.uniform(-8, 8, shape).astype(np.float32), resistance=2,
                  inductance=np.broadcast_to(matrix, (*shape, width)).copy(), timestep=.125,
                  emf_constant=.5, torque_constant=[1, -2, 3][:width], current_limit=4,
                  reference_temperature=20, temperature_coeff=1/128, capacity=[2, 3, 5][:width], ambient=20,
                  conductance=[1, 0, .5][:width], coupling=links, onset=60, cutoff=100, enabled=True)
    if case == 'cross':
        inputs['temperature'][:] = [80, 20, 20]
        inputs.update(enabled=False, conductance=0, timestep=1.)
    elif case in ('derate', 'cooldown', 'zero', 'reconnect'):
        inputs['temperature'][:] = [108, 75, 35]
        inputs.update(voltage=[100, -100, 100], timestep=.5, conductance=2)
        if case == 'zero':
            inputs.update(timestep=0.)
            inputs['current'][:] = [1, -5, 2]
        if case == 'reconnect':
            inputs.update(enabled=[True, False, True])
    elif case == 'bad':
        matrix = inputs['inductance']
        matrix[0, 1, 0, 0] = -1
        matrix[1, 0, 0, 1] = .5
        matrix[2, 1, 2, 2] = np.nan
        matrix[3, 0, 1, 1] = np.inf
        matrix[4, 1] = 1
        matrix[5, 0] = 2
        inputs.update(enabled=[True, False, True])
    elif case == 'history':
        inputs['temperature'].fill(20)
        inputs.update(onset=24, cutoff=56, voltage=[100, -100, 100], timestep=.5,
                      coupling=links * 0, conductance=0, capacity=[2, 8, 16])
    elif case == 'tail':
        inputs.update(enabled=rng.random(shape) > .3, conductance=rng.random(shape),
                      coupling=links * rng.random((*shape[:2], 1, 1)), resistance=rng.uniform(1, 3, shape))
    return inputs


def kernel_check(actual, expected, inputs):
    worst = (0., '', 0)
    for name, target in expected._asdict().items():
        value = getattr(actual, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'bad_env' or (name == 'temperature' and inputs['timestep'] == 0):
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[target == 0], 0.)
        scale = np.abs(target.astype(float))
        if name == 'torque':
            scale = np.abs(expected.actuator_force.astype(float)).sum(axis=-1)
        if name == 'qfrc_actuator':
            scale = np.abs(inputs['actuator_moment'] * expected.actuator_force[..., None]).sum((1, 2), dtype=float)
        ratio = np.abs(value.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
        env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        worst = max(worst, (float(ratio.max()), name, int(env)))
    assert worst[0] <= 1, worst


def _sequence(case, launch):
    from neuron_sim.actuation.core.actuator_winding_heat import kernel as heat

    inputs = kernel_case(case)
    reference = inputs.copy()
    steps = {'history': 12, 'dynamic': 3, 'cooldown': 3, 'reconnect': 2, 'coupled_history': 5}.get(case, 1)
    for step in range(steps):
        if case == 'dynamic' and step:
            updated = kernel_case(case)
            if step == 1:
                updated.update(current=updated['current'] * -2, resistance=[1, 3, 2], conductance=[2, 1, 3],
                               coupling=updated['coupling'] * 3, capacity=[3, 4, 2], enabled=[False, True, True],
                               timestep=.375, temperature_coeff=.005, current_limit=[2, 3, 1])
            inputs, reference = updated, updated.copy()
        if case == 'reconnect' and step:
            inputs['enabled'] = reference['enabled'] = True
            inputs['voltage'] = reference['voltage'] = 0
        expected = numpy_ref.run(**reference)
        model, data = heat.bind(**inputs)
        result = launch(model, data)
        kernel_check(result, expected, reference)
        if case == 'cross':
            assert (result.temperature[..., 1:] > 20).all()
        if case == 'derate':
            np.testing.assert_array_equal(result.current[0, 0], [0, -2.5, 4])
        if case == 'cooldown' and step:
            assert (result.current_limit[..., 0] > 0).all()
        inputs.update(current=result.current, temperature=result.temperature)
        reference.update(current=expected.current, temperature=expected.temperature)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.actuation.core.actuator_winding_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    models = {}

    def launch(model, data):
        model = models.setdefault(model, model)
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, heat.BINDING.segment)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('actuator_winding_heat', 'kernel')
        return result

    _sequence(case, launch)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.actuation.core.actuator_winding_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    compiler = compiled.namespace()
    root = Path(find_spec('neuronxcc').origin).parent
    programs = {}

    def launch(model, data):
        if model not in programs:
            kernel = heat.build(model)
            folder = tmp_path_factory.mktemp('winding')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                        artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            work = folder / 'sg00'
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
                       '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                       '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
                       '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
            programs[model] = kernel, work, command
        else:
            first = None
        kernel, work, command = programs[model]
        chunks = {name: [] for name in kernel.writes}
        files = [work / f'value_output_{index}-birsim.npy' for index in range(len(chunks))]
        for batch, args in enumerate(kernel.batches(data)):
            for name, array in zip(kernel.reads, args, strict=True):
                np.save(work / f'{name}.npy', array)
            for path in files:
                path.unlink()
            run = subprocess.run(command, cwd=work, capture_output=True, text=True, check=True, timeout=60)
            assert 'bir_sim_0 finished' in run.stdout + run.stderr
            for index, (name, path) in enumerate(zip(kernel.writes, files, strict=True)):
                tile = np.load(path)
                assert tile.dtype == (np.int32 if name == 'bad_env' else np.float32)
                if name == 'bad_env':
                    assert np.isin(tile, [0, 1]).all()
                if first is not None and batch == 0:
                    np.testing.assert_array_equal(tile, first[index])
                host = getattr(data, name)
                chunks[name].append(tile.reshape(128, *host.shape[1:]).astype(host.dtype))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, compiled):
    _sequence(case, compiled)
