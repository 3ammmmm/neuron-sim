"""Replay the declared SSA edges with physical NKI and compiled leaf outputs.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports as ports
from neuron_sim.mpm.core import mpm_step_state as state
from tests.coupling.mpm_rigid.test_mpm_rigid_ports import _model, _scene

CASES = ('closed', 'moving', 'shared', 'crossing', 'withdraw', 'inactive', 'geometry', 'tail')
EPS = 16 * np.finfo(np.float32).eps


def _launch(kernel, args, folder, level):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert kernel.G == 1 and kernel.sbuf_peak <= _conv.CAPACITY
    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    from tests.support.compiled import compile_trn2

    folder.mkdir()
    path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path).stat().st_size > 0
    return outputs


def _advance(program, data, level, folder):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device

    device.validate_frame(data)
    chunks = {name: [] for name in program.commits}
    for start in range(0, data.nenv, 128):
        rows = np.arange(start, start + 128)
        rows[rows >= data.nenv] = 0
        values = {name: getattr(data, name)[rows].astype(spec.dtype, copy=False)
                  for name, spec in program.specs.items() if name not in program.slots}
        for step in program.steps:
            kernel = step.kernel
            args = tuple(values[step.inputs[name]].reshape(shape) for name, shape in
                         zip(kernel.input_names or kernel.reads, kernel.shapes, strict=True))
            outputs = _launch(kernel, args, folder / f'{start}_{step.path}', level)
            for port, result in zip(kernel.output_names or kernel.writes, outputs, strict=True):
                target = step.outputs[port]
                spec = program.specs[target]
                assert result.dtype == spec.dtype and target not in values
                values[target] = result.reshape(128, *spec.shape)
        for name, value in program.commits.items():
            chunks[name].append(values[value][:data.nenv - start])
    return data.replace(**{name: np.concatenate(parts).astype(getattr(data, name).dtype, copy=False)
                           for name, parts in chunks.items()})


def _compare(model, actual, expected):
    worst = (0., '')
    binding = ports.build(model).binding
    for name in dict.fromkeys(binding.writes + binding.reads):
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if name not in binding.writes or result.dtype != np.float32:
            assert_array_equal(result, reference, err_msg=name, strict=True)
            continue
        target = reference.astype(np.float64)
        ratio = abs(result - target) / (EPS * (1 + abs(target)))
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak)
        worst = max(worst, (float(peak), name))


def _prepare(case):
    count = 129 if case == 'tail' else 1 if case == 'closed' else 7
    model, data = _scene(count, fibers=case == 'geometry')
    for index, name in enumerate(state.build(model, count).history, 1):
        if name not in ('particle_velocity', 'particle_position'):
            field = getattr(data, name)
            field[:] = (np.arange(field.size).reshape(field.shape) + index) / 32
    for name in state.CLEAR + ('body_impulse', 'angular_impulse', 'wall_velocity', 'grid_position'):
        getattr(data, name).fill(17)
    if case == 'moving':
        data.fixed[:, 1] = False
        data.body_velocity[:, 1, 1] = .375
        data.omega[:, 1, 2] = .125
    elif case == 'shared':
        data.enabled[:] = True
        data.boundary_body_id[:] = 14
        data.point[:, 1, 2] = 3
    elif case == 'crossing':
        data.particle_position[..., 0] = 1.4375
        data.particle_velocity[..., 0] = 2
    elif case == 'inactive':
        data.particle_valid[::2, 0] = False
        data.particle_mass[1::2, 1] = 0
        data.particle_mass[-1] = 0
    elif case == 'geometry':
        data.grid_origin[:] = [-1, .5, -2]
        data.grid_spacing[:] = [2, .5, 2]
        data.grid_spacing[::2, 0] = 1.5
    elif case == 'tail':
        data.body_velocity[:, 1, 1] = np.arange(count) / 256
        data.particle_mass[-1] = [3, 5]
        data.particle_version[-1] = data.grid_version[-1] = data.response_version[-1] = 2**31 - 2
        data.contact_version[-1] = 2**31 - 1
    return model, data


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_resident(case, level, tmp_path, monkeypatch):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as mpm_rigid_exchange

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    model, data = _prepare(case)
    program = device.program(model)
    assert program.steps[1].kernel is mpm_rigid_exchange.build(model)
    binding = ports.build(model).binding
    assert tuple(device.build(model).inputs) == binding.reads
    assert tuple(program.commits) == binding.writes
    assert not set(device.build(model).inputs).intersection(state.CLEAR + ('body_impulse', 'angular_impulse'))
    expected = data
    frames = {'withdraw': 3, 'crossing': 2}.get(case, 1)
    for frame in range(frames):
        if frame:
            enabled = np.zeros_like(data.enabled)
            enabled[:, 0] = case != 'withdraw' or frame == 2
            data = data.replace(enabled=enabled, contact_version=data.particle_version + 1)
            expected = expected.replace(enabled=enabled, contact_version=expected.particle_version + 1)
        expected = ports.run_reference(model, expected)
        folder = tmp_path / str(frame)
        folder.mkdir()
        previous = data
        data = _advance(program, data, level, folder)
        _compare(model, data, expected)
        if case == 'closed':
            assert_array_equal(data.grid_mass[:, 22], 1.6875)
            assert_array_equal(data.particle_velocity[..., 1], -1.15625)
            assert_array_equal(data.body_impulse[0, 1], [0, -3.375, 0])
            assert_array_equal(data.angular_impulse[0, 1], [0, 0, -3.375])
        if case == 'shared':
            assert (data.reaction[..., 1] < 0).all()
            assert_array_equal(data.body_impulse[:, 1], data.reaction.sum(axis=1))
            assert (data.angular_impulse[:, 1, 0] > 0).all()
        if case == 'crossing' and frame:
            assert not np.array_equal(data.node_index, previous.node_index)
            assert not np.array_equal(data.grid_mass, previous.grid_mass)
        if case == 'withdraw':
            if frame == 1:
                for name in ('reaction', 'impulse', 'body_impulse', 'angular_impulse'):
                    assert_array_equal(getattr(data, name), 0)
                with pytest.raises(AssertionError, match='body_impulse'):
                    _compare(model, data.replace(body_impulse=previous.body_impulse), expected)
            else:
                assert (data.body_impulse[:, 1, 1] < 0).all()
        if case == 'tail':
            assert data.body_impulse[-1, 1, 1] != data.body_impulse[0, 1, 1]


@pytest.mark.simulator
@pytest.mark.parametrize('fibers', [False, True])
def test_nki_static_ports(fibers, monkeypatch):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device

    model, _ = _scene(fibers=fibers)
    expected = ports.build(model).binding
    monkeypatch.setattr(ports, 'build', lambda *args: pytest.fail('host extension in resident build'))
    plan = device.build(model)
    assert tuple(plan.inputs) == expected.reads
    assert tuple(plan.outputs) == expected.writes


@pytest.mark.simulator
def test_nki_contract():
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device

    model, data = _scene(129)
    assert device.BINDING == ports.build(model, device.BINDING.segment).binding
    assert device.build(model) is device.build(model)
    with pytest.raises(ValueError, match='27'):
        device.build(_model(8))
    data.contact_version[-1] += 1
    with pytest.raises(ValueError, match='stale contact'):
        device.validate_frame(data)
    data.grid_version[-1] += 1
    with pytest.raises(ValueError, match='committed'):
        device.validate_frame(data)


@pytest.mark.simulator
def test_nki_empty_binding():
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    model, data = _scene()
    program = device.program(model)
    names = device.build(model).inputs.keys() | program.commits.keys()
    fields = {name: (getattr(data, name).shape[1:], getattr(data, name).dtype) for name in names}
    empty = _device.DeviceData(0, np.float32, fields, {name: [] for name in names}, {})
    assert _resident_plan.Bound(program, empty).run() == []
    assert not empty.written


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['grid', 'boundary', 'free'])
def test_nki_wrong_source(fault, tmp_path, monkeypatch):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as device

    model, data = _prepare('closed')
    expected = ports.run_reference(model, data)
    program = device.program(model)
    _, exchange, gather = program.steps
    if fault == 'grid':
        program.specs['grid_mass'] = program.specs[exchange.inputs['grid_mass']]
        monkeypatch.setitem(exchange.inputs, 'grid_mass', 'grid_mass')
    elif fault == 'boundary':
        following = data.replace(enabled=np.zeros_like(data.enabled), contact_version=data.contact_version + 1)
        data = data.replace(enabled=following.enabled)
    else:
        monkeypatch.setitem(gather.inputs, 'grid_velocity', exchange.outputs['free_velocity'])
    wrong = _advance(program, data, 'nki', tmp_path)
    with pytest.raises(AssertionError, match='free_velocity|grid_velocity|particle_velocity_new'):
        _compare(model, wrong, expected)
