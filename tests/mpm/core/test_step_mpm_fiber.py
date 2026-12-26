"""Frame exchange of the fiber advance and ``sim.solver('mpm').write`` with ``Options(fibers=True)``."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core import step_mpm_fiber
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

HEAT = ops.Use('mpm_heat_transfer', specific_heat=2, conductance=.5, boundary_power=0, fixed=False,
               fixed_temperature=0)
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)


def _frame(sim):
    """The committed fiber frame with its scratch cleared: a valid exchange of itself."""
    frame = sim.solver('mpm').read(*ns.mpm.layout(sim).shapes)
    for name in state.CLEAR:
        frame[name] = np.zeros_like(frame[name])
    return frame


def test_exchange_writes_through_write_state(monkeypatch):
    sim, _ = scene_sim(fiber=True)
    sim.step()
    frame = _frame(sim)
    calls = []
    original = step_mpm_fiber.attach.write_state

    def record(target, **fields):
        calls.append(sorted(fields))
        original(target, **fields)

    monkeypatch.setattr(step_mpm_fiber.attach, 'write_state', record)
    sim.solver('mpm').write(**frame)
    assert calls == [sorted(step_mpm_fiber.attach.qualified(sim, 'mpm', frame))]
    after = sim.solver('mpm').read(*frame)
    for name, value in frame.items():
        assert_array_equal(after[name], value, err_msg=name)


def test_write_added_state_alone():
    sim, _ = scene_sim(fiber=True, terms=(HEAT,), added={'temperature': TEMPERATURE.copy()})
    sim.step()
    frame = sim.solver('mpm').read(*ns.mpm.layout(sim).shapes)
    temperature = np.full_like(TEMPERATURE, 320)
    sim.solver('mpm').write(temperature=temperature)
    assert_array_equal(sim.solver('mpm').read('temperature')['temperature'], temperature)
    after = sim.solver('mpm').read(*frame)
    for name, value in frame.items():
        assert_array_equal(after[name], value, err_msg=name)
    sim.step()
    assert np.isfinite(sim.solver('mpm').read('temperature')['temperature']).all()


def test_write_frame_with_added_state():
    sim, _ = scene_sim(fiber=True, terms=(HEAT,), added={'temperature': TEMPERATURE.copy()})
    sim.step()
    frame = _frame(sim)
    temperature = np.full_like(TEMPERATURE, 310)
    sim.solver('mpm').write(env_ids=[0], temperature=temperature, **frame)
    result = sim.solver('mpm').read()
    assert_array_equal(result['temperature'], temperature)
    for name, value in frame.items():
        assert_array_equal(result[name], value, err_msg=name)


def test_write_refuses_bad_added_state_before_the_exchange():
    sim, _ = scene_sim(fiber=True, terms=(HEAT,), added={'temperature': TEMPERATURE.copy()})
    sim.step()
    frame = _frame(sim)
    frame['particle_position'] = frame['particle_position'] + 1
    before = sim.solver('mpm').read()
    with pytest.raises(ValueError, match='temperature'):
        sim.solver('mpm').write(temperature=TEMPERATURE.astype(np.float64), **frame)
    after = sim.solver('mpm').read()
    for name, value in before.items():
        assert_array_equal(after[name], value, err_msg=name)


def test_env_ids_need_the_frame():
    sim, _ = scene_sim(fiber=True, terms=(HEAT,), added={'temperature': TEMPERATURE.copy()})
    with pytest.raises(ValueError, match='env_ids'):
        sim.solver('mpm').write(env_ids=[0], temperature=TEMPERATURE.copy())


def test_partial_frame_is_refused():
    sim, _ = scene_sim(fiber=True)
    sim.step()
    frame = _frame(sim)
    with pytest.raises(ValueError, match='missing or unexpected'):
        sim.solver('mpm').write(particle_position=frame['particle_position'])
