import re

import numpy as np
import pytest

from neuron_sim import ops
from tests.fem.wiring.test_fem_linear_implicit import all_valid, check_written, explicit, stepped
from tests.fem.wiring.test_fem_thermal_strain import per_tet


def test_fem_consistent_damping_nodal():
    option = ops.Use('fem_consistent_damping', alpha=np.float32(.5), beta=np.float32(.01))
    mesh, entry, after = stepped(all_valid, nodal=option)
    plain = explicit(mesh, entry)
    dt = entry['dt'][:, 0]
    result = ops.reference('fem_consistent_damping')(
        mesh.reference, mesh.tets, entry['velocity'], plain.nodal.total_force, entry['density'],
        per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'), np.float32(.5), np.float32(.01), dt,
        entry['fixed'], entry['velocity'], entry['valid'])
    fixed = entry['fixed'][..., None]
    position = np.where(fixed, entry['position'], entry['position'] + dt[:, None, None] * result.next_velocity)
    assert np.any(result.next_velocity != plain.nodal.velocity)
    check_written(after, dict(position=position, velocity=result.next_velocity, reaction=result.reaction,
                              internal_force=plain.nodal.internal_force), entry)


def test_fem_consistent_damping_massless_free_nodes():
    """The standard case turns elements off through valid (envs 1 and 4: element 0, envs 2 and 5: both).

    Free nodes that no valid element touches keep their velocity, drift by dt v and have no reaction;
    the other nodes follow the solve with those nodes held.
    """
    option = ops.Use('fem_consistent_damping', alpha=np.float32(.5), beta=np.float32(.01))
    mesh, entry, after = stepped(nodal=option)
    plain = explicit(mesh, entry)
    dt = entry['dt'][:, 0]
    mass = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed']).nodal_mass
    massless = (mass <= 0) & ~entry['fixed']
    assert massless[2].any() and massless[4].any() and not massless[0].any()
    held = entry['fixed'] | (mass <= 0)
    result = ops.reference('fem_consistent_damping')(
        mesh.reference, mesh.tets, entry['velocity'], plain.nodal.total_force, entry['density'],
        per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'), np.float32(.5), np.float32(.01), dt,
        held, entry['velocity'], entry['valid'])
    fixed = entry['fixed'][..., None]
    position = np.where(fixed, entry['position'], entry['position'] + dt[:, None, None] * result.next_velocity)
    reaction = np.where(massless[..., None], 0, result.reaction)
    check_written(after, dict(position=position, velocity=result.next_velocity, reaction=reaction,
                              internal_force=plain.nodal.internal_force), entry)
    drift = entry['position'] + dt[:, None, None] * entry['velocity']
    assert np.array_equal(after['velocity'][massless], entry['velocity'][massless])
    assert np.array_equal(after['position'][massless], drift[massless])
    assert not np.any(after['reaction'][massless])


def test_fem_consistent_damping_bare_name_names_its_constants():
    hint = "nodal=ns.ops.Use('fem_consistent_damping', alpha=..., beta=...)"
    with pytest.raises(ValueError, match=re.escape(hint)):
        stepped(nodal='fem_consistent_damping')


def test_step_option_refuses_a_dt_not_uniform_per_environment():
    """The option takes one step per environment; a node of another dt is refused at the first step, not read
    as node 0's step."""
    from neuron_sim import fem
    from neuron_sim.sim import Sim
    from tests.fem.core.test_fem_step_state import _case
    from tests.fem.core.test_step_fem_behaviour import XML

    mesh, data = _case()
    data.dt[:, 0] = 0
    option = ops.Use('fem_consistent_damping', alpha=np.float32(.5), beta=np.float32(.01))
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, nodal=option))
    with pytest.raises(ValueError, match='uniform within each environment'):
        sim.step()
