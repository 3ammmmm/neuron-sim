"""``Options(transfer='mpm_domain_transfer')``: finite-grid quadratic PIC as the whole step.

The helpers here build the step-entry scene on a model with another stencil width and grid, for
the transfers that advance the whole step.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.core.test_mpm_step_entry import ORIGIN, SPACING
from tests.mpm.wiring.test_advance import DT, _values

GRID = '3 2 2'


def _wide_sim(nneighbor, grid=GRID, nenv=2):
    xml = f'''<mujoco><option timestep=".0625" gravity="0 0 -1"/>
    <custom><numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="{grid}"/>
    <numeric name="mpm_nneighbor" data="{nneighbor}"/></custom>
    <worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
    return ns.Sim(xml, nenv=nenv, device='reference')


def _wide_values(nneighbor, grid=GRID, nenv=2):
    """The step-entry scene's particles on a model with ``nneighbor`` slots and the grid ``grid``."""
    values = _values(nenv)
    layout = state.build(_wide_sim(nneighbor, grid, nenv)._model, nenv, np.float32)
    shape = tuple(int(size) for size in grid.split())
    wide = {name: value if value.shape == layout.shapes[name] else np.zeros(layout.shapes[name], value.dtype)
            for name, value in values.items()}
    wide['grid_position'][:] = ORIGIN + np.indices(shape, dtype='f').reshape(3, -1).T * SPACING
    wide['external_force'][:] = 0
    wide['external_force'][..., 1] = .001
    return wide


def _wide_run(nneighbor, values, grid=GRID, **fields):
    """Attach ``values`` on the wider model with the given ``Options`` fields, step once, read the state."""
    sim = _wide_sim(nneighbor, grid)
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()}, **fields))
    sim.step()
    return sim.solver('mpm').read()


def _geometry(values, grid=GRID):
    """``(origin, spacing, grid_shape)`` of each environment's grid."""
    shape = np.array([int(size) for size in grid.split()])
    return [(*_thermal.geometry(values['grid_position'], shape, row), shape)
            for row in range(len(values['particle_valid']))]


def _rows(call, names, nenv=2):
    """``{name: stacked field}`` of ``call(row, rows)`` for each environment."""
    results = [call(row, slice(row, row + 1)) for row in range(nenv)]
    return {name: np.concatenate([getattr(result, name) for result in results]) for name in names}


def _check_commit(result, values, expected, updated, grid=('grid_mass', 'grid_momentum', 'grid_velocity')):
    """The stencil, grid, velocity and positions a whole-step transfer commits."""
    for name in ('node_index', 'neighbor_valid', 'weight', *grid, 'particle_velocity_new', 'particle_position'):
        assert_array_equal(result[name], expected[name], err_msg=name)
    assert_array_equal(result['particle_velocity'],
                       np.where(updated[..., None], expected['particle_velocity_new'], values['particle_velocity']))
    assert_array_equal(result['grid_force'], 0)


def test_wide_transfer_attaches_and_trilinear_width_is_checked():
    """The whole-step transfer attaches on its 27 slots; PIC still needs eight, the transfer 27."""
    _wide_sim(27).attach(ns.mpm.Options(state=_wide_values(27), transfer='mpm_domain_transfer'))
    with pytest.raises(ValueError, match='eight neighbors'):
        _wide_sim(27).attach(ns.mpm.Options(state=_wide_values(27)))
    with pytest.raises(ValueError, match='needs mpm_nneighbor = 27'):
        _wide_sim(8).attach(ns.mpm.Options(state=_wide_values(8), transfer='mpm_domain_transfer'))


def test_mpm_domain_transfer_step():
    values = _wide_values(27)
    result = _wide_run(27, values, transfer='mpm_domain_transfer')
    transfer = ops.reference('mpm_domain_transfer')
    geometry = _geometry(values)
    expected = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['particle_valid'][rows], *geometry[row], DT),
        ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
         'particle_velocity_new', 'particle_position'))
    assert expected['updated'].any()
    _check_commit(result, values, expected, expected['updated'])
    assert_array_equal(result['deformation_gradient'], values['deformation_gradient'])


@pytest.mark.parametrize(('fields', 'match'), [
    (dict(transfer='mpm_domain_transfer', stress='mpm_fluid_stress'), 'whole step'),
    (dict(transfer='mpm_domain_transfer', velocity_terms=('mpm_viscous_stress',)), 'whole step'),
])
def test_mpm_domain_transfer_refused_with_stages(fields, match):
    sim = _wide_sim(27)
    with pytest.raises(ValueError, match=match):
        sim.attach(ns.mpm.Options(state=_wide_values(27), **fields))


def test_mpm_domain_transfer_needs_27_neighbors():
    sim = _wide_sim(8)
    with pytest.raises(ValueError, match='mpm_nneighbor = 27'):
        sim.attach(ns.mpm.Options(state=_values(), transfer='mpm_domain_transfer'))
