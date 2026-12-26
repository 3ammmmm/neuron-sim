"""Saves the committed PBD step of a simulation as a checkpoint, and binds the next step from one."""


def run(sim, snapshot=None, reset=None):
    """Return the checkpoint of the last committed PBD step, or, given ``snapshot``, restore it and return None.

    Saving reads the step state through ``sim.solver('pbd')`` at the step boundary (call it after
    ``sim.step``). An environment the step has not advanced yet (disabled through ``enabled``, or
    nothing stepped) is saved from its bound state, as a commit of that state would leave it.
    Restoring binds the next step with ``pbd_restart.restore``: the node, family and
    timestep inputs are the simulation's current ones, positions, velocities and distance history
    come from the checkpoint except in the environments ``reset`` marks (``(nenv,)`` bools, an array
    or a list), and the bound state fields replace the simulation's.
    """
    import numpy as np

    from neuron_sim.pbd.core import pbd_restart, step_pbd
    from neuron_sim.pbd.core import pbd_step_state as ports
    from neuron_sim.runtime import attach

    solver = sim.solver('pbd')
    plan = solver.options.plan
    state = solver.read(*ports.AXES)
    if snapshot is None:
        return pbd_restart.save(ports.StepState(plan, _committed(plan, state), committed=True))
    if reset is not None:
        reset = np.asarray(reset)
    families = {name: tuple(state[name + suffix] for suffix in ('_id', '_rest', '_compliance', '_valid'))
                for name in ports.FAMILIES if getattr(plan, name)}
    bound = pbd_restart.restore(snapshot, plan, state['timestep'][0], state['position'], state['velocity'],
                                state['acceleration'], state['inv_mass'], state['valid'], families, reset=reset)
    attach.write_state(sim, **{step_pbd._key(name): step_pbd._pack(name, bound.data[name]) for name in ports.STATE})
    return None


def _committed(plan, state):
    """Return a copy of the read step state with every environment still in its bound form filled as a commit.

    An environment the step has not advanced keeps its bound start state: the original position
    equals the position, the predicted position is zero and, in frame and batch modes, the history
    timestep is zero. Such a row gets the predicted position of a step that kept every node in place,
    the distance multiplier of its history and, when it holds no history, the step timestep as its
    history timestep. The checkpoint stores neither the predicted position nor the distance
    multiplier, and a row without history ignores its history timestep, so the saved values of an
    advanced environment are unchanged.
    """
    import numpy as np

    from neuron_sim.pbd.core import pbd_step_state as ports

    data = {name: np.array(value, order='C', copy=True) for name, value in state.items()}
    position, original = data['position'], data['original_position']
    same = (position == original) | (np.isnan(position) & np.isnan(original))
    bound = same.all(axis=(1, 2)) & ~data['predicted_position'].any(axis=(1, 2))
    if bound.any():
        data['predicted_position'][bound] = position[bound]
        if plan.mode in ports.HISTORY_MODES:
            data['distance_multiplier'][bound] = data['history_multiplier'][bound]
            empty = bound & ~data['history_valid'].any(axis=1)
            data['history_timestep'][empty] = data['timestep'][empty]
    return data
