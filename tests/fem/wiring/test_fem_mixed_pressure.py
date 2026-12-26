import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_linear_implicit import check_written, stepped

CONSTANTS = dict(bulk=np.float32(5), shear=np.float32(2), rounds=2)


def _no_acceleration(data):
    data.acceleration[:] = 0


def test_fem_mixed_pressure_advance():
    mesh, entry, after = stepped(_no_acceleration, advance=ops.Use('fem_mixed_pressure', **CONSTANTS))
    assert not np.any(entry['element_pressure'])
    load = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed'])
    mixed = ops.reference('fem_mixed_pressure')
    rows = [mixed(mesh.reference, mesh.tets, entry['position'][env:env + 1], entry['velocity'][env:env + 1],
                  entry['element_pressure'][env:env + 1], np.full(2, 5, np.float32), np.full(2, 2, np.float32),
                  load.inv_mass[env:env + 1], entry['dt'][env, 0], 2, entry['valid'][env:env + 1],
                  entry['fixed'][env:env + 1])
            for env in range(len(entry['position']))]
    result = {name: np.concatenate([getattr(row, name) for row in rows])
              for name in ('position', 'velocity', 'pressure')}
    assert np.any(result['pressure'])
    check_written(after, dict(position=result['position'], velocity=result['velocity'],
                              element_pressure=result['pressure']), entry, kept=('reaction',))


def test_fem_mixed_pressure_refusals():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, advance=ops.Use('fem_mixed_pressure', **CONSTANTS)))
    with pytest.raises(ValueError, match='body acceleration'):
        sim.step()
    sim = Sim(XML, data.nenv, 'reference')
    with pytest.raises(ValueError, match='stress and nodal must be None'):
        sim.attach(fem.Options(mesh, data, advance=ops.Use('fem_mixed_pressure', **CONSTANTS),
                               nodal=ops.Use('fem_consistent_damping', alpha=np.float32(.5), beta=np.float32(.01))))
    with pytest.raises(ValueError, match='Options\\(advance'):
        sim.attach(fem.Options(mesh, data, terms=('fem_mixed_pressure',)))
    with pytest.raises(ValueError, match='history=True'):
        sim.attach(fem.Options(mesh, data, history=True, advance=ops.Use('fem_mixed_pressure', **CONSTANTS)))
