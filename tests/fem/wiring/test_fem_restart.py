"""fem_restart as a tool: export the FEM state of a simulation, step on, restore it."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.fem.core import fem_restart
from neuron_sim.fem.core.fem_step_state import STATE
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def _start():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    sim.step()
    return mesh, sim


def test_fem_restart_export_and_restore():
    mesh, sim = _start()
    solver = sim.solver('fem')
    saved = sim.tool('fem_restart', action='export')
    entry = solver.read(*(spec.name for spec in fem.FIELDS))
    expected = fem_restart.export(mesh, fem.FemData(len(entry['position']), entry['position'].dtype,
                                                    **{name: value.copy() for name, value in entry.items()}))
    assert saved.checksum == expected.checksum
    sim.step(3)
    moved = solver.read('position')['position']
    assert not np.array_equal(moved, entry['position'])
    restored = sim.tool('fem_restart', action='restore', saved=saved)
    after = solver.read()
    for name in STATE:
        assert_array_equal(after[name], entry[name], name)
        assert_array_equal(getattr(restored, name), entry[name], name)


def test_fem_restart_reset_rows_keep_current_state():
    _, sim = _start()
    solver = sim.solver('fem')
    saved = sim.tool('fem_restart', action='export')
    entry = solver.read('position')['position']
    sim.step()
    current = solver.read('position')['position']
    reset = np.zeros(len(current), bool)
    reset[1] = True
    sim.tool('fem_restart', action='restore', saved=saved, reset=reset)
    after = solver.read('position')['position']
    assert_array_equal(after[~reset], entry[~reset])
    assert_array_equal(after[reset], current[reset])


def test_fem_restart_actions():
    _, sim = _start()
    with pytest.raises(ValueError, match='action'):
        sim.tool('fem_restart', action='load')
    with pytest.raises(ValueError, match='saved'):
        sim.tool('fem_restart', action='restore')


def test_fem_restart_refuses_term_state():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, stress=ops.Use('fem_creep', bulk=np.float32(10), shear=np.float32(5),
                                                         mobility=np.float32(.1), substeps=1)))
    with pytest.raises(NotImplementedError, match='creep_strain'):
        sim.tool('fem_restart', action='export')


@pytest.mark.parametrize('name', ['fem.fem_phase_enthalpy', '_fem_phase_enthalpy'])
def test_fem_restart_refuses_term_state_of_any_term_spelling(name):
    from tests.fem.wiring.test_fem_phase_enthalpy import CONSTANTS
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use(name, **CONSTANTS),)))
    with pytest.raises(NotImplementedError, match='enthalpy'):
        sim.tool('fem_restart', action='export')
