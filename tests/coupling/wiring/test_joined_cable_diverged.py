"""A cable that diverges (NaN or Inf) in one environment does not stop the joined terms with the cable: the other
environments exchange as in a batch without the diverged row, and the diverged environment passes through
unchanged (its other topic keeps its values, its cable keeps its temperatures and takes no load)."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.runtime import attach
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring import test_cable_pbd_heat as pbd_heat
from tests.coupling.wiring import test_cloth_cable_coupling as coupling
from tests.coupling.wiring import test_cloth_cable_eyelet as eyelet
from tests.coupling.wiring import test_cloth_cable_heat as cloth_heat
from tests.coupling.wiring import test_fem_cable_heat as fem_heat
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD

BAD = 1
GOOD = [env for env in range(NENV) if env != BAD]


def _first_node(sim, env):
    ids = sim.solver('cable').committed('node_id')['node_id'][env]
    return tuple(np.argwhere(ids >= 0)[0])


def poison_temperature(sim, env=BAD):
    """Put a NaN into the cable node temperature of the first live node of ``env``."""
    grid = sim.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    grid[(env, *_first_node(sim, env))] = np.nan
    attach.write_state(sim, **attach.qualified(sim, 'cable', {'cable_node_temperature': grid}))


def poison_position(sim, env=BAD):
    """Put a NaN into the committed position of the first live node of ``env`` (after a step)."""
    name = attach.field(sim, 'cable', 'restored')
    restored = np.array(getattr(sim._data, name), copy=True)
    restored[(env, *_first_node(sim, env), 1)] = np.nan
    sim._data = sim._data.replace(**{name: restored})


def _diverged(sim):
    equal(sim.solver('cable').diverged(), np.arange(NENV) == BAD)


def _temperatures(sim, topic, name):
    return (sim.solver(topic).read(name)[name],
            sim.solver('cable').read('cable_node_temperature')['cable_node_temperature'])


def _heat(make, use, topic, name):
    """Run ``use`` once on a clean Sim and on one whose cable temperature diverged in environment BAD."""
    clean, poisoned = make(use), make(use)
    poison_temperature(poisoned)
    _diverged(poisoned)
    before = _temperatures(poisoned, topic, name)
    coupling.call(clean, use)
    coupling.call(poisoned, use)
    expected, after = _temperatures(clean, topic, name), _temperatures(poisoned, topic, name)
    for kept, new, want in zip(before, after, expected, strict=True):
        equal(new[BAD], kept[BAD])                  # NaN in the same places, every other value unchanged
        close(new[GOOD], want[GOOD])


@pytest.mark.simulator
def test_fem_cable_heat_passes_a_diverged_row_through():
    _heat(fem_heat.joined, ops.Use('fem_cable_heat', **fem_heat.CONSTANTS), 'fem', 'temperature')


@pytest.mark.simulator
def test_cable_pbd_heat_passes_a_diverged_row_through():
    _heat(pbd_heat.joined, ops.Use('cable_pbd_heat', **pbd_heat.CONSTANTS), 'pbd', 'thermal_temperature')


@pytest.mark.simulator
def test_cloth_cable_heat_passes_a_diverged_row_through():
    _heat(cloth_heat.joined, ops.Use('cloth_cable_heat', **cloth_heat.CONSTANTS), 'cloth', 'cloth_temperature')


def _loads(use):
    """Step a clean Sim and one whose cable position diverged in environment BAD, run ``use`` once on both and
    return the two Sims with the poisoned one's loads before the call."""
    clean, poisoned = (cloth_heat.joined(use, cloth=(ZERO_LOAD,)) for _ in range(2))
    clean.step()
    poisoned.step()
    poison_position(poisoned)
    _diverged(poisoned)
    before = coupling.loads(poisoned)
    coupling.call(clean, use)
    coupling.call(poisoned, use)
    expected, after = coupling.loads(clean), coupling.loads(poisoned)
    for kept, new, want in zip(before, after, expected, strict=True):
        equal(new[BAD], kept[BAD])                  # no cloth force and no cable load in the diverged row
        close(new[GOOD], want[GOOD])
    return clean, poisoned


def _goes_on(sim):
    """The batch steps on with the term in it; the other environments stay finite."""
    sim.solver('cable').write()
    sim.step()
    assert np.isfinite(sim.solver('cable').committed('position')['position'][GOOD]).all()


@pytest.mark.simulator
def test_cloth_cable_coupling_passes_a_diverged_row_through():
    _, poisoned = _loads(coupling.USE)
    _goes_on(poisoned)


@pytest.mark.simulator
def test_cloth_cable_eyelet_skips_a_diverged_row():
    clean, poisoned = (cloth_heat.joined(eyelet.USE, cloth=(ZERO_LOAD,)) for _ in range(2))
    clean.step()
    poisoned.step()
    poison_position(poisoned)
    start = poisoned.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate']
    before = coupling.loads(poisoned)
    coupling.call(clean, eyelet.USE)
    coupling.call(poisoned, eyelet.USE)
    moved = poisoned.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate']
    equal(moved[BAD], start[BAD])
    close(moved[GOOD], clean.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate'][GOOD])
    for kept, new, want in zip(before, coupling.loads(poisoned), coupling.loads(clean), strict=True):
        equal(new[BAD], kept[BAD])
        close(new[GOOD], want[GOOD])
    _goes_on(poisoned)
