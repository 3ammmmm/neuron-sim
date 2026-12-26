"""The step options run their operator on the Sim's device: the reference on cpu, the kernel in the simulator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import fem, ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML

NAME = 'fem_prestrain'


def prestrain():
    return ops.reference(NAME, 'directional_prestrain')(
        np.array([[1, 0, 0], [0, 1, 0]], np.float32), np.array([1.1, .9], np.float32))


def stepped(device_name, monkeypatch):
    """One step with ``Options(stress=fem_prestrain)``; returns the FEM state and the devices ops.run was given."""
    calls = []
    original = ops.run

    def recorded(name, /, *args, **kwargs):
        calls.append((name, kwargs.get('device')))
        return original(name, *args, **kwargs)

    mesh, data = _case()
    sim = Sim(XML, data.nenv, device_name)
    sim.attach(fem.Options(mesh, data, stress=ops.Use(NAME, prestrain=prestrain())))
    monkeypatch.setattr(ops, 'run', recorded)
    sim.step()
    monkeypatch.setattr(ops, 'run', original)
    return sim.solver('fem').read(), [entry for entry in calls if entry[0] == NAME]


def test_device_of_the_inputs():
    assert device({}) == 'reference'
    assert device({'device': 'sim'}) == 'sim'


def test_option_runs_the_reference_on_cpu(monkeypatch):
    _, calls = stepped('cpu', monkeypatch)
    assert calls == [(NAME, 'reference')]


@pytest.mark.simulator
def test_option_launches_its_kernel_in_the_simulator(monkeypatch):
    actual, calls = stepped('simulator', monkeypatch)
    assert calls == [(NAME, 'sim')]
    expected, _ = stepped('cpu', monkeypatch)
    for field in ('elastic_force', 'second_piola', 'position', 'velocity'):
        assert_allclose(actual[field], expected[field], rtol=1e-4, atol=1e-5, err_msg=field)
