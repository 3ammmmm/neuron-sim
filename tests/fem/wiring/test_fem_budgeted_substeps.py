import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_active_fiber import CONSTANTS as FIBER
from tests.fem.wiring.test_fem_linear_implicit import check_written, stepped
from tests.fem.wiring.test_fem_thermal_strain import per_tet


def _expected(mesh, entry, budget):
    return ops.reference('fem_budgeted_substeps')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'],
        *(per_tet(mesh, name) for name in ('lame_lambda', 'lame_mu', 'bulk', 'shear')), entry['density'],
        entry['acceleration'], entry['valid'], entry['fixed'], entry['remaining_dt'] + entry['dt'][:, 0], budget,
        np.float32(.5))


def test_fem_budgeted_substeps_advance():
    option = ops.Use('fem_budgeted_substeps', max_substeps=4, safety=np.float32(.5))
    mesh, entry, after = stepped(advance=option)
    assert not np.any(entry['remaining_dt'])
    result = _expected(mesh, entry, 4)
    assert np.any(result.substeps > 0)
    check_written(after, dict(position=result.position, velocity=result.velocity,
                              remaining_dt=result.remaining_dt), entry, kept=('reaction', 'strain'))


def test_fem_budgeted_substeps_refuses_loads():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    with pytest.raises(ValueError, match='takes no external_force'):
        sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_active_fiber', **FIBER),),
                               advance=ops.Use('fem_budgeted_substeps', max_substeps=4, safety=np.float32(.5))))
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, advance=ops.Use('fem_budgeted_substeps', max_substeps=4,
                                                       safety=np.float32(.5))))
    sim.solver('fem').write(external_force=np.ones((data.nenv, 6, 3), np.float32))
    with pytest.raises(ValueError, match='takes no external_force'):
        sim.step()
