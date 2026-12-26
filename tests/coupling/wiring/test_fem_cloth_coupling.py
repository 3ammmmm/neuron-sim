"""fem_cloth_coupling switched on in the fem-cloth link: one step with the ties equals one step after loading
the velocities the reference gives on the same state, with the current cloth triangle normals and the link's
cloth masses."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.coupling.wiring.test_fem_cloth_heat import link_sim
from tests.support.cases.cloth_attachment_reference import DT

FIELDS = ('fem_position', 'fem_velocity', 'cloth_position', 'cloth_velocity')


@pytest.mark.simulator
def test_fem_cloth_coupling():
    _, snapshot = link_sim(3)
    constants = dict(fem_nodes=np.array([[3, 1, 5]]), fem_weights=np.array([.25, .25, .5], np.float32),
                     cloth_nodes=snapshot.faces[0, :1], cloth_weights=np.array([.5, .25, .25], np.float32),
                     normal_stiffness=4., tangent_stiffness=2., normal_damping=.5, tangent_damping=.25)
    plain, _ = link_sim(3)
    tied, _ = link_sim(3, terms=(ops.Use('fem_cloth_coupling', **constants),))
    state = tied.solver('coupling').read(*FIELDS, 'fem_inv_mass', 'fem_fixed', 'cloth_mass', 'cloth_fixed')
    corners = state['cloth_position'][:, constants['cloth_nodes']]
    normal = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
    free = ~state['cloth_fixed'] & (state['cloth_mass'] > 0)
    cloth_inv_mass = np.where(free, 1 / np.where(free, state['cloth_mass'], 1), 0).astype(np.float32)
    expected = ops.reference('fem_cloth_coupling')(
        fem_position=state['fem_position'], fem_velocity=state['fem_velocity'], cloth_position=state['cloth_position'],
        cloth_velocity=state['cloth_velocity'], fem_inv_mass=state['fem_inv_mass'], cloth_inv_mass=cloth_inv_mass,
        normal=normal, dt=np.float32(DT), fem_fixed=state['fem_fixed'], cloth_fixed=state['cloth_fixed'],
        **constants)
    plain.solver('coupling').write(fem_velocity=expected.fem.velocity, cloth_velocity=expected.cloth.velocity)
    plain.step()
    tied.step()
    actual, reference = tied.solver('coupling').read(*FIELDS), plain.solver('coupling').read(*FIELDS)
    for name in FIELDS:
        assert_array_equal(actual[name], reference[name], err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['cloth_position', 'fem_velocity'])
def test_diverged_row_is_not_tied(field):
    """A NaN on a tied node of environment 1 (cloth position or FEM velocity) neither stops the batch nor ties
    that row: both meshes of the row keep their velocities (the NaN stays where it was), and environments 0 and 2
    take the velocities the reference gives on the clean state."""
    from neuron_sim.coupling.deformable import step_fem_cloth
    from neuron_sim.coupling.wiring import fem_cloth_coupling as wiring

    sim, snapshot = link_sim(3)
    constants = dict(fem_nodes=np.array([[3, 1, 5]]), fem_weights=np.array([.25, .25, .5], np.float32),
                     cloth_nodes=snapshot.faces[0, :1], cloth_weights=np.array([.5, .25, .25], np.float32),
                     normal_stiffness=4., tangent_stiffness=2., normal_damping=.5, tangent_damping=.25)
    names = (*FIELDS, 'fem_inv_mass', 'fem_fixed', 'cloth_mass', 'cloth_fixed')
    clean = sim.solver('coupling').read(*names)
    node = int(constants['cloth_nodes'][0, 0] if field == 'cloth_position' else constants['fem_nodes'][0, 0])
    value = clean[field].copy()
    value[1, node] = np.nan
    # A row diverges inside the step; the public load refuses to put a new non-finite value, so the NaN goes
    # straight into the state, as a diverged step leaves it.
    domain, _, key = field.partition('_')
    sim._data = sim._data.replace(**{step_fem_cloth._ports(sim, domain).name(key): value})
    state = sim.solver('coupling').read(*names)
    corners = clean['cloth_position'][:, constants['cloth_nodes']]
    normal = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
    expected = ops.reference('fem_cloth_coupling')(
        fem_position=clean['fem_position'], fem_velocity=clean['fem_velocity'],
        cloth_position=clean['cloth_position'], cloth_velocity=clean['cloth_velocity'],
        fem_inv_mass=clean['fem_inv_mass'], cloth_inv_mass=wiring.inverse_mass(clean['cloth_mass'],
                                                                                clean['cloth_fixed']),
        normal=normal, dt=np.float32(DT), fem_fixed=clean['fem_fixed'], cloth_fixed=clean['cloth_fixed'],
        **constants)
    wiring.entry(**state, sim=sim, device='reference', **constants)
    actual = sim.solver('coupling').read('fem_velocity', 'cloth_velocity')
    for name, tied in (('fem_velocity', expected.fem.velocity), ('cloth_velocity', expected.cloth.velocity)):
        assert_array_equal(actual[name][[0, 2]], tied[[0, 2]], err_msg=name)
        assert_array_equal(actual[name][1], state[name][1], err_msg=name)
    assert not np.array_equal(expected.fem.velocity[1], clean['fem_velocity'][1])
