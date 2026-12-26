"""The cable-rigid link reads and writes its cable grid when an MPM frame is attached next to it.

Both topics declare ``grid_velocity``, so ``Sim.attach`` stores each copy under a topic-qualified name. The
link's frame owner must follow those names: ``sim.solver('coupling').read`` and ``write(target=...)`` keep
working, and the MPM grid is left as it was.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.runtime import loader, step_extension
from tests.mpm.core.test_step_mpm_behaviour import _frame
from tests.support.cases import cable_rigid_sequence as sequence

XML = """<mujoco><option timestep=".125" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/>
<numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
<numeric name="mpm_nneighbor" data="8"/></custom>
<worldbody>
<body pos="-1.95 .04 -.07"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
<body pos="2 -.06 .04"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>"""
MATERIALS = {5: batch.Binding(.0625, .03125, 1.)}
NENV = 2


def _link():
    """The cable grid, the mounts and the sequence data of a two-body cable-rigid case."""
    data = sequence.inputs(NENV, False, 5)
    sample = next(sequence.frames(data))
    state = batch.empty(NENV, 1, 5, np.float32)
    state.cable_id[:] = 5
    state.node_id[:] = np.arange(5)
    state.arc[:] = sample['arc'][..., ::2]
    state.position[:] = sample['position'][:, :, ::2]
    state.velocity[:] = sample['velocity'][:, :, ::2]
    state.fixed[..., [0, -1]] = True
    state.reference_length[:] = [.75, .875, 1., .9375]
    state.mass[:] = [.5, .75, 1., .625]
    target = grid.pack(loader.put_model(loader.compile_source(XML)), state, length=np.full_like(state.mass, 1.625),
                       moving=np.ones((*state.cable_id.shape, 2), bool))
    mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                    coordinate=float(data['coordinate'][0, link]))
                   for link, identity in enumerate(data['connection_id'][0]))
    return target, mounts, data


@pytest.mark.simulator
def test_cable_grid_follows_qualified_names_next_to_mpm():
    target, mounts, data = _link()
    sim = ns.Sim(XML, NENV, 'reference')
    layout, initial = _frame(sim)
    values = {name: getattr(initial, name).copy() for name in layout.shapes}
    sim.attach(ns.mpm.Options(state=values),
               ns.coupling.Options(ns.coupling.Link('cable', 'rigid', target=target, bindings=MATERIALS,
                                                    endpoints=mounts, link_stiffness=data['stiffness'] / 4,
                                                    link_damping=data['damping'])))
    coupling = sim.solver('coupling')
    # the premise: both topics declare grid_velocity, so each copy is stored under a qualified name
    assert 'grid_velocity' in step_extension.qualified_names(sim, 'coupling')
    read = coupling.read('position', 'velocity')
    assert_array_equal(read['position'], target['position'])
    assert_array_equal(read['velocity'], target['velocity'])
    mpm_before = sim.solver('mpm').read('grid_velocity')['grid_velocity'].copy()

    moved = {name: value.copy() for name, value in target.items()}
    moved['position'] = moved['position'] + np.float32(.25)
    coupling.write(target=moved)
    assert_array_equal(coupling.read('position')['position'], moved['position'])
    assert_array_equal(sim.solver('mpm').read('grid_velocity')['grid_velocity'], mpm_before)
    sim.step()
    assert np.isfinite(coupling.read('position')['position']).all()
