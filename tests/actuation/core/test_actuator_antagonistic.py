"""Closed-form pair and independent joint/branch active-set checks, then runtime antagonistic drives in physical batch execution with float32 checks.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.core.actuator_antagonistic import reference as drive
from neuron_sim.actuation.core.actuator_antagonistic import reference as numpy_ref
from neuron_sim.runtime import launcher
from neuron_sim.types import Model, Option
from tests.support.chip_probe import resources

EPS = 16 * np.finfo(np.float32).eps


def reference_pair(dtype):
    return dict(inertia=np.array([[[2]]], dtype), actuator_moment=np.array([[[-1], [1]]], dtype),
                actuator_length=[1, 1], actuator_velocity=[0, 0], rest_length=1, kp=8, kd=3,
                preload=4, differential=0, timestep=0.125)


def reference_check(result, tension, torque, delta, scales, dtype):
    assert result.active.dtype == np.bool_
    assert np.all(result.tension >= 0)
    np.testing.assert_array_equal(result.active, tension > 0)
    np.testing.assert_array_equal(result.tension[tension == 0], 0)
    ratios = []
    for actual, expected, scale in zip((result.tension, result.qfrc_actuator, result.delta_qvel),
                                       (tension, torque, delta), scales, strict=True):
        assert actual.shape == expected.shape and actual.dtype == dtype
        bound = 16 * np.finfo(dtype).eps * (scale + 1)
        ratio = abs(actual.astype(float) - expected) / bound
        assert np.all(ratio <= 1), ratio.max()
        ratios.append(float(ratio.max()))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('arms, differential', [(1, 0), (1, 2), (1, -2), (2, 0), (0.5, -1)])
def test_both_taut(dtype, arms, differential):
    data = reference_pair(dtype)
    data['actuator_moment'][0, 0, 0] = -arms
    data['differential'] = differential
    change = (arms * (4 + differential) - (4 - differential)) / (16 + 4 * (arms**2 + 1))
    tension = np.array([[4 + differential - 4 * arms * change, 4 - differential + 4 * change]])
    torque = np.array([[16 * change]])
    result = drive.step(**data)
    reference_check(result, tension, torque, torque / 16, (tension, abs(torque), abs(torque / 16)), dtype)
    if arms == 1 and not differential:
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
        np.testing.assert_array_equal(result.delta_qvel, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options, expected', [
    (dict(differential=7), [8.8, 0]),
    (dict(differential=-7), [0, 8.8]),
    (dict(enabled=[False, True]), [0, 3.2]),
    (dict(force_max=[1, 8]), [1, 3.4]),
    (dict(force_max=[3, 1]), [3, 1]),
    (dict(force_max=[0, 0]), [0, 0]),
    (dict(actuator_length=[0, 0]), [0, 0]),
    (dict(differential=5), [22 / 3, 2 / 3]),
    (dict(differential=5, force_max=[2, 5]), [2, 0]),
    (dict(kp=0, kd=0, differential=-7), [0, 11]),
])
def test_limits(dtype, options, expected):
    result = drive.step(**(reference_pair(dtype) | options))
    tension = np.array([expected])
    torque = np.array([[expected[0] - expected[1]]])
    reference_check(result, tension, torque, torque / 16, (tension, abs(torque), abs(torque / 16)), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversal_through_slack(dtype):
    data = reference_pair(dtype)
    command = np.linspace(-8, 8, 129)
    data['differential'] = command.astype(dtype)
    for name in ('inertia', 'actuator_moment'):
        data[name] = np.repeat(data[name], len(command), axis=0)
    torque = np.where(abs(command) <= 6, 4 * command / 3, np.sign(command) * (4 + abs(command)) / 1.25)[:, None]
    raw = 4 + (command[:, None] - torque / 4) * np.array([1, -1])
    tension = np.maximum(raw, 0)
    near = abs(raw) < 16 * np.finfo(np.float32).eps
    assert near.sum() == 2 and near.mean() <= 0.01
    reference_check(drive.step(**data), tension, torque, torque / 16, (tension, abs(torque), abs(torque / 16)), dtype)


def _enumerate(mass, moment, length, speed, rest, kp, kd, preload, differential, dt, limit, enabled, applied):
    size = len(mass)
    command = np.array([preload + differential, preload - differential])
    system = np.zeros((size + 2, size + 2))
    system[:size, :size] = mass
    system[:size, size:] = dt * moment.T
    rhs = np.zeros(size + 2)
    rhs[:size] = dt * applied
    for states in product(('off', 'free', 'cap'), repeat=2):
        for index, state in enumerate(states):
            row = size + index
            system[row, row] = 1
            system[row, :size] = 0
            rhs[row] = limit[index] if state == 'cap' else 0
            if state == 'free':
                system[row, :size] = -(kp[index] * dt + kd[index]) * moment[index]
                rhs[row] = (command[index] + kp[index] * (length[index] + dt * speed[index] - rest[index])
                            + kd[index] * speed[index])
        solution = np.linalg.solve(system, rhs)
        delta, tension = solution[:size], solution[size:]
        final_speed = speed + moment @ delta
        elastic = kp * (length + dt * final_speed - rest)
        viscous = kd * final_speed
        raw = command + elastic + viscous
        labels = np.where(~enabled | (raw <= 0), 'off', np.where(raw >= limit, 'cap', 'free'))
        if np.array_equal(labels, states):
            terms = -moment.T * tension
            scale = abs(preload) + abs(differential) + abs(elastic) + abs(viscous)
            delta_scale = dt * (abs(np.linalg.inv(mass)) @ (abs(applied) + abs(terms).sum(axis=1)))
            return tension, terms.sum(axis=1), delta, scale, abs(terms).sum(axis=1), delta_scale, raw
    raise AssertionError('no feasible active set')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv, nv', [(1, 1), (7, 2), (129, 3)])
def test_mixed_batch(dtype, nenv, nv):
    rng = np.random.default_rng(3300 + nenv)

    def sample(low, high, width=2):
        return rng.uniform(low, high, (nenv, width)).astype(dtype)

    basis = rng.uniform(-1, 1, (nenv, nv, nv))
    mass = (basis @ basis.swapaxes(1, 2) + np.eye(nv)).astype(dtype)
    moment = rng.uniform(-1, 1, (nenv, 2, nv)).astype(dtype)
    moment[:, 0, 0] -= 1
    moment[:, 1, 0] += 1
    data = dict(inertia=mass, actuator_moment=moment, actuator_length=sample(0, 2),
                actuator_velocity=sample(-2, 2), rest_length=sample(0.5, 1.5), kp=sample(0, 9), kd=sample(0, 4),
                preload=sample(0, 5, 1).ravel(), differential=sample(-6, 6, 1).ravel(),
                timestep=sample(0.01, 0.25, 1).ravel(), force_max=sample(1, 8), enabled=sample(0, 1) > 0.15,
                qfrc_applied=sample(-4, 4, nv))
    rows = zip(*(value.astype(float) if value.dtype != bool else value for value in data.values()), strict=True)
    tension, torque, delta, *scales, raw = map(np.stack, zip(*(_enumerate(*row) for row in rows), strict=True))
    result = drive.step(**data)
    assert np.all(result.tension <= data['force_max'])
    np.testing.assert_array_equal(result.tension[~data['enabled']], 0)
    np.testing.assert_array_equal(result.tension[tension == data['force_max']], tension[tension == data['force_max']])
    near = data['enabled'] & (abs(raw) < 16 * np.finfo(np.float32).eps)
    assert not near.any()
    reference_check(result, tension, torque, delta, scales, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_only_external_load(dtype):
    data = reference_pair(dtype) | dict(enabled=False, actuator_velocity=np.nan, qfrc_applied=8)
    result = drive.step(**data)
    np.testing.assert_array_equal(result.tension, [[0, 0]])
    np.testing.assert_array_equal(result.active, [[False, False]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[0]])
    assert abs(result.delta_qvel.item() - 0.5) <= 16 * np.finfo(dtype).eps


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [dict(force_max=-1), dict(kd=-1), dict(kp=-1), dict(timestep=0),
                                     dict(actuator_moment=[[[1]]]), dict(preload=np.nan)])
def test_invalid(dtype, options):
    with pytest.raises(ValueError):
        drive.step(**(reference_pair(dtype) | options))


@pytest.fixture(params=["nki", pytest.param("trn2", marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path):
    from neuron_sim.actuation.core.actuator_antagonistic import kernel as drive
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = None
    launches = 0

    def prepare(inputs):
        nonlocal model
        data = drive.bind(**inputs)
        if model is None:
            model = Model(Option(), {"nv": data.inertia.shape[1]}, {}, {}, np.float32)
        return data, drive.build(model)

    if request.param == "nki":
        def simulate(inputs):
            with _testing.simulator_only():
                data, kernel = prepare(inputs)
                result = launcher.run_segment(model, data, kernel.segment, device="sim")
            info = launcher.last_run()
            assert info["executed"] == "simulator" and info["kernel_module"] == ops.label("actuator_antagonistic",
                                                                                          "kernel")
            assert info["instructions"]["DMA"] == kernel.instructions["DMA"] * ((data.nenv + 127) // 128)
            return result

        return simulate

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, "--internal-print-after=coloring_allocator_sb")
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == "trn2"
        return compiled

    monkeypatch.setattr(compiled, "_compile_bir_to_neff", with_stats)

    def compiled_step(inputs):
        nonlocal launches
        data, kernel = prepare(inputs)
        size = data.inertia.shape[1]
        chunks = []
        for _batch, args in enumerate(kernel.batches(data)):
            folder = tmp_path / str(launches)
            folder.mkdir()
            launches += 1
            path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats["sbuf_bytes_per_partition"] <= kernel.sbuf_peak <= _conv.CAPACITY
            assert stats["instructions"]["DMA"] == kernel.instructions["DMA"]
            for tile, rows, dtype in zip(outputs, (2, 2, size, size),
                                         (np.float32, np.int32, np.float32, np.float32), strict=True):
                assert tile.shape == (128, 1, rows, 1) and tile.dtype == dtype
            assert np.isin(outputs[1], [0, 1]).all()
            chunks.append(tuple(tile[:, 0, :, 0] for tile in outputs))
        assert len(chunks) == (data.nenv + 127) // 128
        fields = [np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)]
        fields[1] = fields[1].astype(bool)
        return drive.DriveResult(*fields)

    return compiled_step


def kernel_check(inputs, actual):
    from neuron_sim.actuation.core.actuator_antagonistic import kernel as drive

    reference = numpy_ref.step(**inputs)
    data = drive.bind(**inputs)
    moment = np.where(data.enabled[..., None], data.actuator_moment, 0).astype(float)
    velocity = data.actuator_velocity + (moment @ reference.delta_qvel[..., None])[..., 0]
    elastic = data.kp * (data.actuator_length + data.timestep * velocity - data.rest_length)
    viscous = data.kd * velocity
    raw = data.preload + data.differential * np.array([1, -1]) + elastic + viscous
    near = data.enabled & (data.force_max > 0) & (abs(raw) < EPS)
    assert near.mean() <= .01
    assert np.linalg.eigvalsh(data.inertia).min() >= .99
    assert actual.active.dtype == bool and actual.active.shape == data.enabled.shape
    np.testing.assert_array_equal(actual.active, actual.tension > 0)
    np.testing.assert_array_equal(actual.active[~near], reference.active[~near])
    assert (actual.tension >= 0).all() and (actual.tension <= np.where(data.enabled, data.force_max, 0)).all()
    fixed = ((reference.tension == 0) & ~near) | (reference.tension == data.force_max)
    np.testing.assert_array_equal(actual.tension[fixed], reference.tension[fixed])
    tension_scale = np.where(data.enabled, abs(data.preload) + abs(data.differential) + abs(elastic) + abs(viscous), 0)
    torque_scale = (abs(moment) * reference.tension[..., None]).sum(axis=1)
    delta_scale = data.timestep * (abs(np.linalg.inv(data.inertia.astype(float))) @
                                   (abs(data.qfrc_applied) + torque_scale)[..., None])[..., 0]
    for name, scale in zip(("tension", "qfrc_actuator", "delta_qvel"),
                           (tension_scale, torque_scale, delta_scale), strict=True):
        got, expected = getattr(actual, name), getattr(reference, name)
        assert got.dtype == expected.dtype == np.float32 and got.shape == expected.shape
        error = abs(got.astype(float) - expected)
        ratio = error / (EPS * (scale + 1))
        assert np.all(ratio <= 1), ratio.max()


def kernel_pair(count=1):
    return dict(inertia=np.full((count, 1, 1), 2, np.float32),
                actuator_moment=np.tile(np.array([[[-1], [1]]], np.float32), (count, 1, 1)),
                actuator_length=1, actuator_velocity=0, rest_length=1, kp=8, kd=3,
                preload=4, differential=0, timestep=.125)


@pytest.mark.simulator
@pytest.mark.parametrize("options, expected", [
    ({}, [4, 4]),
    (dict(differential=5), [22 / 3, 2 / 3]),
    (dict(differential=-7), [0, 8.8]),
    (dict(force_max=[1, 8]), [1, 3.4]),
    (dict(force_max=[3, 1]), [3, 1]),
    (dict(differential=5, force_max=[2, 5]), [2, 0]),
    (dict(actuator_length=[0, 0]), [0, 0]),
    (dict(enabled=[False, True], actuator_velocity=[np.nan, 0]), [0, 3.2]),
    (dict(enabled=False, qfrc_applied=8), [0, 0]),
    (dict(actuator_moment=np.array([[[-2], [1]]], np.float32)), [28 / 9, 40 / 9]),
    (dict(force_max=[0, 0]), [0, 0]),
    (dict(kp=0, kd=0, differential=-7), [0, 11]),
    (dict(qfrc_applied=6), [3, 5]),
    (dict(enabled=[True, False], actuator_moment=np.array([[[-1], [np.nan]]], np.float32)), [3.2, 0]),
], ids=["preload", "feedback", "slack", "cap", "both_capped", "cap_slack", "short", "disabled", "external", "arms",
        "locked", "no_drag", "loaded", "masked_arm"])
def test_pair(execute, options, expected):
    inputs = kernel_pair() | options
    result = execute(inputs)
    kernel_check(inputs, result)
    tension = np.array([expected])
    assert np.all(abs(result.tension - tension) <= EPS * (1 + tension))
    if not options:
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
        np.testing.assert_array_equal(result.delta_qvel, 0)


@pytest.mark.simulator
def test_rebind(execute):
    from neuron_sim.actuation.core.actuator_antagonistic import kernel as drive

    first = kernel_pair(7)
    second = kernel_pair(7) | dict(actuator_length=np.ones((7, 2), np.float32), differential=np.zeros(7, np.float32))
    second["actuator_moment"][-1, 0, 0] = -2
    second["actuator_length"][-1, 1] = .75
    second["differential"][-1] = -9
    before, after = execute(first), execute(second)
    kernel_check(first, before)
    kernel_check(second, after)
    for name in drive.BINDING.writes:
        initial, changed = getattr(before, name), getattr(after, name)
        np.testing.assert_array_equal(initial[:-1], changed[:-1])
        assert np.any(initial[-1] != changed[-1])


@pytest.mark.simulator
def test_switch(execute):
    command = np.linspace(-8, 8, 129, dtype=np.float32)
    inputs = kernel_pair(len(command)) | dict(differential=command)
    result = execute(inputs)
    kernel_check(inputs, result)
    np.testing.assert_array_equal(result.active[[0, 64, -1]], [[False, True], [True, True], [True, False]])
    torque = np.where(abs(command) <= 6, 4 * command / 3, np.sign(command) * (4 + abs(command)) / 1.25)
    assert np.all(abs(result.qfrc_actuator[:, 0] - torque) <= EPS * (1 + abs(torque)))


@pytest.mark.simulator
@pytest.mark.parametrize("count, size", [(7, 2), (129, 3)])
def test_coupled(execute, count, size):
    rng = np.random.default_rng(13300 + count)

    def sample(low, high, width=2):
        return rng.uniform(low, high, (count, width)).astype(np.float32)

    basis = rng.uniform(-1, 1, (count, size, size))
    mass = (basis @ basis.swapaxes(1, 2) + np.eye(size)).astype(np.float32)
    moment = rng.uniform(-1, 1, (count, 2, size)).astype(np.float32)
    moment[:, 0, 0] -= 1
    moment[:, 1, 0] += 1
    inputs = dict(inertia=mass, actuator_moment=moment, actuator_length=sample(0, 2),
                  actuator_velocity=sample(-2, 2), rest_length=sample(.5, 1.5), kp=sample(0, 9), kd=sample(0, 4),
                  preload=sample(0, 5, 1).ravel(), differential=sample(-6, 6, 1).ravel(),
                  timestep=sample(.01, .25, 1).ravel(), force_max=sample(1, 8), enabled=sample(0, 1) > .15,
                  qfrc_applied=sample(-4, 4, size))
    result = execute(inputs)
    kernel_check(inputs, result)
    if count == 129:
        states = (result.tension > 0).astype(int) + (result.tension == inputs["force_max"])
        assert len(np.unique(states, axis=0)) == 9
