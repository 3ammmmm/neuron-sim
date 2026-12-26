"""Float32 reference for the single cable predictor and same-frame impulse exchange."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_step.host import transact
from neuron_sim.coupling.cable_rigid.cable_rigid_step.static import BINDING as BINDING
from neuron_sim.coupling.exchange.coupling_generalized_load import reference as coupling_generalized_load
from neuron_sim.coupling.exchange.coupling_history_reset import reference as coupling_history_reset
from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion
from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as coupling_wrench_merge
from neuron_sim.coupling.wiring import cable_rigid_slider


def _advance(model, target, materials, step, old, reset, drive):
    initial = batch.State(**grid.unpack(model, target))
    previous = batch.State(**grid.unpack(model, old))
    previous = previous._replace(fixed=np.zeros_like(previous.fixed))
    state = batch.reset(batch.restore(previous, initial), initial, reset)
    response = batch.run(materials, state, step)
    output = grid.pack(model, response.state, length=target['length'], moving=target['moving'])
    for index in np.ndindex(state.cable_id.shape):
        live = state.node_id[index] >= 0
        nodes = np.flatnonzero(live)
        if not nodes.size:
            continue
        slots = nodes[:-1]
        edges = np.column_stack((slots, nodes[1:]))
        fixed = state.fixed[index]
        weights = np.where(fixed, 0, drive['inv_mass'][index])
        pose, velocity = state.position[index][None], state.velocity[index][None]
        force = response.node_force[index] + drive['external_force'][index]
        axial = cable_full_step.run(pose, velocity, weights, edges, state.reference_length[index][slots],
                                    drive['stiffness'][index][slots], drive['damping'][index][slots],
                                    drive['rest_position'][index], drive['bending_stiffness'][index], force, step,
                                    node_valid=live, fixed=fixed)
        winch = cable_winch.run(pose, velocity, weights, edges, target['length'][index][slots],
                                drive['speed'][index][slots], drive['min_length'][index][slots],
                                drive['max_length'][index][slots], axial.node_force, step, 3)
        output['actual_length'][index][slots] = cable_bending_geometry.run(pose, edges).edge_length[0]
        for name in ('length', 'actual_change', 'tension', 'work', 'no_response'):
            output[name][index][slots] = getattr(winch, name)[0]
        for name in ('position', 'velocity', 'reaction'):
            output[name][index][nodes] = getattr(winch, name)[0, nodes]
        output['predicted_position'][index][nodes] = axial.position[0, nodes]
        output['node_force'][index][nodes] = axial.node_force[0, nodes]
        for end in np.flatnonzero(target['moving'][index]):
            slot = nodes[0 if end == state.reverse[index] else -1]
            output['velocity'][index][slot] = velocity[0, slot]
    return output


def _exchange(data):
    return cable_rigid_exchange.run(*(getattr(data, name) for name in cable_rigid_exchange.BINDING.reads))


def _kick(velocity, force, weight, fixed, step):
    return velocity + np.where(fixed, 0, weight)[..., None] * (force * step)


def run(model, data):
    leaves = SimpleNamespace(advance=_advance, motion=coupling_point_motion.run, history=coupling_history_reset.run,
                             exchange=_exchange, merge=coupling_wrench_merge.run,
                             project=coupling_generalized_load.run, kick=_kick, slider=cable_rigid_slider.run)
    return transact(model, data, leaves)
