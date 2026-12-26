"""Independent event integration, slot queue and calorimetry for MPM thermal inlets.

Compare every thermal inlet state and flux against both NKI execution levels.
"""

from copy import deepcopy
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_thermal_inlet import static as ports
from neuron_sim.mpm.core.mpm_thermal_inlet import reference as thermal
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_inlet_spawn.reference import Inlets
from neuron_sim.mpm.core.mpm_layout import Layout


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, nenv=1):
    layout = Layout(nenv, 5, (3, 3, 3), dtype=dtype)
    rows = (nenv, 3)
    slots = (nenv, 5)

    def records(shape):
        def values(*tail):
            return np.arange(np.prod(shape + tail), dtype=dtype).reshape(shape + tail) + 1

        return Particles(values(3), -values(3), values(), values(), np.zeros(shape, np.int32),
                         np.ones(shape, bool), values(3, 3), values(3, 3), values(2))

    template = records(rows)
    template.material[:] = [0, 1, 0]
    template.particle_mass[:] = [0.5, 0.75, 0.25]
    particles = records(slots)
    particles.particle_valid[:, ::2] = False
    state = thermal.State(particles, *(np.full(slots, value, dtype) for value in (-10, -20, -30)),
                          np.zeros(rows, dtype), np.zeros(rows, dtype), np.zeros(rows, np.int64),
                          np.zeros(rows, np.int64), template.material.copy())
    samples = np.arange(nenv * 18, dtype=dtype).reshape(*rows, 2, 3)
    flow = Inlets(np.ones(rows, dtype), template, samples)
    sources = thermal.Inlets(flow, np.full(rows, 3, dtype), state.generation.copy(),
                             np.zeros(rows, dtype), np.ones(rows, dtype))
    curves = thermal.Curves(np.array([[0, 2, 6], [1, 3, 7]], dtype), np.array([[2, 4, 2], [3, 1, 5]], dtype),
                            np.array([1, 4], dtype), np.array([5, -2], dtype))
    return layout, state, sources, np.ones(nenv, dtype), curves


def enthalpy(curves, material, temperature):
    knots, capacity, origin, base = (field[material].astype(float) for field in curves)
    low, high = sorted((origin, temperature))
    cuts = [low, *(point for point in knots if low < point < high), high]
    area = sum((right - left) * np.interp((left + right) / 2, knots, capacity)
               for left, right in zip(cuts[:-1], cuts[1:], strict=True))
    return base + (area if temperature >= origin else -area)


def exact(actual, expected):
    if isinstance(actual, tuple):
        for field, reference in zip(actual, expected, strict=True):
            exact(field, reference)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('intermittent', [False, True])
def test_frames(dtype, nenv, intermittent):
    layout, state, sources, dt, curves = scene(dtype, nenv)
    flow = sources.flow
    env_id = np.arange(nenv)
    dt[:] = (4 + env_id % 5) / 8
    sources.arrival_start[:] = [-1, 0.125, 0.25]
    sources.arrival_stop[:] = [0.875, 1.5, 0.625]
    mass = np.zeros_like(flow.mass_rate, float)
    stock = np.zeros_like(mass)
    cursor = state.cursor.copy()
    peak = 0.0

    @cache
    def invert(material, target):
        lower, upper = -20., 20.
        for _ in range(60):
            midpoint = (lower + upper) / 2
            if enthalpy(curves, material, midpoint) < target:
                lower = midpoint
            else:
                upper = midpoint
        return midpoint

    def check(actual, expected, scale=None):
        nonlocal peak
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0.)
        assert ratio <= 1, ratio
        peak = max(peak, ratio)

    for step in range(8):
        flow.mass_rate[:] = [0.625, 1.375, 0.875] if step < 6 else 0
        sources.inlet_temperature[:] = [step + 0.25, 9 - step, 2 * step - 1]
        if intermittent:
            flow.initial.particle_valid[:] = (env_id[:, None] + np.arange(3) + step) % 4 != 1
            sources.arrival_stop[:, 1] = 0.125 if step % 3 == 0 else 1.5
        if step == 2:
            state.particles.particle_valid[:] = True
        if step in (3, 5, 6, 7):
            state.particles.particle_valid[:, :4] = False
        reset = (env_id % 3 == 1) & (step == 4)
        snapshot = deepcopy((state, sources))
        result = thermal.run(layout, state, sources, dt, curves, reset)
        exact((state, sources), snapshot)
        updated = result.state
        before_mass, before_stock = mass.copy(), stock.copy()
        check(result.discarded_mass, np.where(reset[:, None], mass, 0))
        check(result.discarded_enthalpy, np.where(reset[:, None], stock, 0))
        mass[reset], stock[reset], cursor[reset] = 0, 0, 0
        added, heat, used, released = (np.zeros_like(mass) for _ in range(4))
        count = np.zeros_like(cursor)
        entry = np.full(state.particle_temperature.shape, -1, np.int64)
        expected = deepcopy(state.particles)
        temperatures, specific, energy = (field.astype(float) for field in state[1:4])
        for env in range(nenv):
            free = list(np.flatnonzero(~state.particles.particle_valid[env]))
            for inlet in range(3):
                key = env, inlet
                if not flow.initial.particle_valid[key]:
                    continue
                material = flow.initial.material[key]
                start, stop = float(sources.arrival_start[key]), float(sources.arrival_stop[key])
                events = sorted({0., float(dt[env]), start, stop})
                for left, right in zip(events[:-1], events[1:], strict=True):
                    if 0 <= left < dt[env] and start <= left < stop:
                        added[key] += (right - left) * float(flow.mass_rate[key])
                heat[key] = added[key] * enthalpy(curves, material, float(sources.inlet_temperature[key]))
                mass[key] += added[key]
                stock[key] += heat[key]
                unit = float(flow.initial.particle_mass[key])
                mixed = stock[key] / mass[key] if mass[key] else 0
                while free and mass[key] >= unit:
                    dest = env, free.pop(0)
                    entry[dest] = inlet
                    for field, template in zip(expected, flow.initial, strict=True):
                        field[dest] = template[key]
                    expected.particle_position[dest] = flow.samples[key][cursor[key]]
                    cursor[key] = (cursor[key] + 1) % 2
                    count[key] += 1
                    temperatures[dest] = invert(material, mixed)
                    specific[dest], energy[dest] = mixed, unit * mixed
                    used[key] += unit
                    released[key] += energy[dest]
                    mass[key] -= unit
                    stock[key] -= energy[dest]
                if not mass[key]:
                    stock[key] = 0
        exact(updated.particles, expected)
        exact((result.entry_inlet, result.count, updated.cursor), (entry, count, cursor))
        for actual, old, target in zip(updated[1:4], state[1:4], (temperatures, specific, energy), strict=True):
            exact(actual[entry < 0], old[entry < 0])
            check(actual, target)
        check(result.momentum, used[..., None] * flow.initial.particle_velocity)
        check(result.supplied_mass, added)
        check(result.supplied_enthalpy, heat)
        check(result.released_mass, used)
        check(result.released_enthalpy, released)
        check(updated.remaining_mass, mass)
        scale = abs(before_stock) + abs(heat) + abs(released)
        check(updated.remaining_enthalpy, stock, scale)
        check(result.released_mass + updated.remaining_mass + result.discarded_mass, before_mass + added)
        check(result.released_enthalpy + updated.remaining_enthalpy + result.discarded_enthalpy,
              before_stock + heat, scale)
        state = updated


def test_no_slot_then_recover(dtype):
    layout, state, sources, dt, curves = scene(dtype)
    state.particles.particle_valid[:] = True
    blocked = thermal.run(layout, state, sources, dt, curves)
    exact(blocked.state.remaining_mass, sources.flow.mass_rate)
    exact(blocked.state.remaining_enthalpy, np.array([[12.25, -3.5, 12.25]], dtype))
    exact(blocked.released_enthalpy, np.zeros_like(sources.flow.mass_rate))
    exact(blocked.state.cursor, state.cursor)
    blocked.state.particles.particle_valid[:, 1:4] = False
    sources.flow.mass_rate[:] = 0
    sources.inlet_temperature[:] = np.nan
    result = thermal.run(layout, blocked.state, sources, dt, curves)
    exact(result.entry_inlet, np.array([[-1, 0, 0, 1, -1]], np.int64))
    exact(result.state.particle_temperature[:, 1:4], np.full((1, 3), 3, dtype))
    exact(result.state.remaining_enthalpy, np.array([[0, -0.875, 12.25]], dtype))


@pytest.mark.parametrize('change', ['generation', 'closed_generation', 'material', 'pause', 'reset'])
def test_retirement(dtype, change):
    layout, state, sources, dt, curves = scene(dtype, 2)
    state.remaining_mass[:] = 2
    state.remaining_enthalpy[:] = 18
    state.cursor[:] = 1
    sources.flow.mass_rate[:] = 0
    reset = np.array([change == 'reset', False])
    if change.endswith('generation'):
        sources.source_generation[0, 0] += 1
    if change in ('pause', 'closed_generation'):
        sources.flow.initial.particle_valid[0, 0] = False
        sources.flow.initial.material[0, 0] = -1
    if change == 'material':
        sources.flow.initial.material[0, 0] = 1
    result = thermal.run(layout, state, sources, dt, curves, reset)
    retired = np.zeros((2, 3), bool)
    retired[0, 0] = change != 'pause'
    retired[0, 1:] = change == 'reset'
    exact(result.discarded_mass, np.where(retired, state.remaining_mass, 0))
    exact(result.discarded_enthalpy, np.where(retired, state.remaining_enthalpy, 0))
    exact(result.state.generation, sources.source_generation)
    assert result.count[0, 0] == 0 and result.count[1, 0] == 3
    assert result.state.remaining_mass[0, 0] == (2 if change == 'pause' else 0)
    assert result.state.remaining_enthalpy[0, 0] == (18 if change == 'pause' else 0)
    assert result.state.cursor[0, 0] == (1 if change == 'pause' else 0)
    sources.flow.initial.particle_valid[:] = True
    if change != 'material':
        sources.flow.initial.material[0, 0] = 0
    result.state.particles.particle_valid[:] = False
    sources.flow.mass_rate[0, 0] = 0.5
    resumed = thermal.run(layout, result.state, sources, dt, curves)
    assert resumed.count[0, 0] == (5 if change == 'pause' else 1)
    if change != 'pause':
        assert resumed.state.particle_temperature[0, 0] == 3
        assert resumed.discarded_mass[0, 0] == 0


def test_new_generation_arrives_immediately(dtype):
    layout, state, sources, dt, curves = scene(dtype)
    state.remaining_mass[:] = 1
    state.remaining_enthalpy[:] = -10
    state.cursor[:] = 1
    sources.source_generation[0, 0] = 9
    sources.flow.mass_rate[:] = [0.625, 0, 0]
    result = thermal.run(layout, state, sources, dt, curves)
    exact(result.count, np.array([[1, 1, 1]], np.int64))
    exact(result.state.particles.particle_position[0, 0], sources.flow.samples[0, 0, 0])
    exact(result.discarded_enthalpy, np.array([[-10, 0, 0]], dtype))
    exact(result.released_enthalpy, np.array([[6.125, -7.5, -2.5]], dtype))
    exact(result.state.remaining_enthalpy, np.array([[1.53125, -2.5, -7.5]], dtype))


def test_signed_heat_cancels(dtype):
    layout, state, sources, dt, curves = scene(dtype)
    state.remaining_mass[0, 1] = 0.5
    state.remaining_enthalpy[0, 1] = 1.75
    sources.flow.mass_rate[:] = [0, 0.5, 0]
    result = thermal.run(layout, state, sources, dt, curves)
    assert result.state.particle_energy[0, 0] == 0
    assert result.state.remaining_enthalpy[0, 1] == 0
    assert result.state.remaining_mass[0, 1] == 0.25
    expected = 2 + np.sqrt(8.)
    assert abs(float(result.state.particle_temperature[0, 0]) - expected) <= 16 * np.finfo(dtype).eps * (1 + expected)


@pytest.mark.parametrize('bad', ['time', 'stock', 'temperature', 'material'])
def test_invalid_inputs(dtype, bad):
    layout, state, sources, dt, curves = scene(dtype)
    if bad == 'time':
        sources.arrival_start[0, 1] = 2
    elif bad == 'stock':
        state.remaining_enthalpy[0, 0] = 1
    elif bad == 'temperature':
        sources.inlet_temperature[0, 2] = np.nan
    else:
        sources.flow.initial.material[0, 1] = -1
    with pytest.raises(ValueError):
        thermal.run(layout, state, sources, dt, curves)


def test_binding():
    assert thermal.BINDING is ports.BINDING
    assert ports.BINDING.segment == 'mpm_thermal_inlet'
    fields = Particles._fields + thermal.State._fields[1:]
    assert ports.BINDING.writes == fields + thermal.Result._fields[1:]
    assert ports.BINDING.reads == fields + ('mass_rate',) + tuple('initial_' + name for name in Particles._fields) + (
        'samples', *thermal.Inlets._fields[1:], 'dt', 'reset')


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path, monkeypatch):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulated(kernel, args):
            with simulator_only():
                return kernel.simulate_batch(*args)

        return simulated
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        assert (folder / 'sg00' / 'instruction_stats.txt').stat().st_size > 0
        return kernel.unpack(outputs)

    return compiled


def _frame(kernel, launch, layout, state, sources, dt, reset, expected):
    from neuron_sim.mpm.core.mpm_thermal_inlet import kernel as device

    flow = sources.flow
    inputs = (*state.particles, *state[1:], flow.mass_rate, *flow.initial, flow.samples, *sources[1:], dt, reset)
    data = SimpleNamespace(nenv=layout.nenv, **dict(zip(kernel.reads, inputs, strict=True)))
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    assert len(batches) == (layout.nenv + 127) // 128
    outputs = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    targets = (*expected.state.particles, *expected.state[1:], *expected[1:])
    actual = {}
    peak = 0.
    for name, target in zip(kernel.writes, targets, strict=True):
        if not target.size:
            assert name not in outputs
            actual[name] = np.empty_like(target)
            continue
        values = np.concatenate(outputs[name]).reshape(-1, *target.shape[1:])
        indices = np.arange(len(values))
        indices[indices >= layout.nenv] = 0
        wanted = target[indices]
        if target.dtype == np.float32:
            assert values.dtype == np.float32
            if name == 'remaining_enthalpy':
                frozen = ~flow.initial.particle_valid & (expected.discarded_mass == 0)
                before = state.remaining_enthalpy[frozen]
                np.testing.assert_array_equal(values[:layout.nenv][frozen].view('u4'), before.view('u4'))
                empty = expected.state.remaining_mass[indices] == 0
                np.testing.assert_array_equal(values[empty].view('u4'), wanted[empty].view('u4'))
            if name in device._THERMAL:
                untouched = expected.entry_inlet[indices] < 0
                previous = getattr(state, name)[indices]
                np.testing.assert_array_equal(values[untouched].view('u4'), previous[untouched].view('u4'),
                                              err_msg=name)
                if name == 'particle_temperature':
                    owner = expected.entry_inlet[indices].clip(min=0)
                    fresh = (~untouched) & (state.remaining_mass[indices[:, None], owner] == 0)
                    np.testing.assert_array_equal(values[fresh].view('u4'), wanted[fresh].view('u4'))
            if name in (*device._THERMAL, 'supplied_enthalpy', 'remaining_enthalpy', 'released_enthalpy',
                        'discarded_enthalpy'):
                bound = 16 * np.finfo(np.float32).eps * (np.abs(wanted.astype(float)) + 1)
                ratio = np.abs(values.astype(float) - wanted) / bound
                assert ratio.max() <= 1, (name, ratio.max())
                peak = max(peak, ratio.max())
            else:
                np.testing.assert_array_equal(values.view('u4'), wanted.view('u4'), err_msg=name)
        else:
            assert values.dtype == (np.int64 if name == 'generation' else np.int32)
            np.testing.assert_array_equal(values, wanted, err_msg=name)
        actual[name] = values[:layout.nenv].astype(target.dtype)
    particles = type(state.particles)(*(actual[name] for name in state.particles._fields))
    return thermal.State(particles, *(actual[name] for name in state._fields[1:]))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', [
    ('windows', 1), ('mix', 7), ('full', 7), ('compete', 1), ('generation', 7), ('reset', 7),
    ('material', 7), ('closed', 1), ('tail', 129), ('decimal', 7), ('cancel', 1), ('no_slots', 7),
])
def test_thermal(launch, case, nenv):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_thermal_inlet import kernel as device

    layout, state, sources, dt, curves = scene(np.float32, nenv)
    flow = sources.flow
    rows = np.arange(nenv)
    reset = np.zeros(nenv, bool)
    sources.inlet_temperature[:] = [-2, 9, 5]
    flow.mass_rate[:] = [.625, 1.125, .375]
    state.particles.particle_valid[:] = False
    if case == 'windows':
        sources.arrival_start[:] = [-1, .25, 1.25]
        sources.arrival_stop[:] = [.875, 2, 1.75]
    elif case == 'full':
        state.particles.particle_valid[:] = True
    elif case == 'no_slots':
        layout = replace(layout, nparticle=0)
        particles = type(state.particles)(*(field[:, :0] for field in state.particles))
        state = thermal.State(particles, *(field[:, :0] for field in state[1:4]), *state[4:])
    elif case == 'cancel':
        state.remaining_mass[:, 1] = .5
        state.remaining_enthalpy[:, 1] = 1.75
        flow.mass_rate[:] = [0, .5, 0]
        sources.inlet_temperature[:, 1] = 3
    elif case == 'compete':
        state.particles.particle_valid[:, 1::2] = True
        flow.mass_rate[:] = [1, 3, 4]
    elif case == 'tail':
        dt[:] = (rows % 7 + 1) / 8
        flow.initial.particle_valid[::3, 0] = False
        flow.initial.material[::2, 2] = 1
        sources.inlet_temperature[:, 1] += rows / 8
        flow.mass_rate[-1] = [0, 0, 9]
    elif case == 'decimal':
        curves.specific_heat[1] = [2.75, 3.25, 1.5]
        dt[:] = np.linspace(.31, .61, nenv)
        flow.mass_rate[:] = [1.37, 2.63, .87]
        sources.inlet_temperature[:] = [2.71, 4.31, 6.55]
    else:
        state.remaining_mass[:] = [.375, .625, .125]
        state.remaining_enthalpy[:] = [7, -5, 2]
        state.cursor[:] = 1
        if case == 'generation':
            state.generation[:] = (1 << 54) + 7
            sources.source_generation[:] = state.generation
            sources.source_generation[::2, 0] += 1
            sources.source_generation[1::2, 2] -= 1 << 45
        elif case == 'reset':
            reset[1::2] = True
        elif case == 'material':
            flow.initial.material[:, :2] = [1, 0]
            flow.initial.particle_valid[::2, 0] = False
        elif case == 'closed':
            flow.initial.particle_valid[:, :2] = False
            sources.source_generation[:, 1] = -1
            sources.inlet_temperature[:, :2] = np.nan
            flow.initial.particle_mass[:, :2] = np.nan
    kernel = device.build(nparticle=layout.nparticle, ninlet=flow.mass_rate.shape[1], period=flow.samples.shape[2],
                          history_width=state.particles.history.shape[2], curves=curves)
    assert device.BINDING is thermal.BINDING
    assert (kernel.reads, kernel.writes) == (thermal.BINDING.reads, thermal.BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    reference = state
    for frame in range(3 if case in ('mix', 'full') else 1):
        if frame:
            for current in (state, reference):
                current.particles.particle_valid[:, ::2] = False
            sources.inlet_temperature[:] = [6, 2, -1] if frame == 1 else [4, 1, 7]
            flow.initial.history[:] += 11
            if case == 'full':
                flow.mass_rate.fill(0)
            else:
                flow.mass_rate[:] = [.25, .625, .125]
        expected = thermal.run(layout, reference, sources, dt, curves, reset)
        state = _frame(kernel, launch, layout, state, sources, dt, reset, expected)
        reference = expected.state
