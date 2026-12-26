"""Hand the corrected Euler velocity to one maximal-coordinate sleep commit."""

import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING as BINDING
from neuron_sim.solver.sleep.sleep_after_noslip.static import SOLVE_READS, SOLVE_WRITES
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.types import make_data_class

_Solve = make_data_class(SOLVE_READS + ('qacc_warmstart',))


def run(model, data):
    """Use model.solve for the current solved frame and model for sleep_step.

    The caller supplies world COM Jacobians (linear, angular) for mapped
    bodies. Unmapped bodies retain their incoming twists. The solve excludes
    the pending sleep-step wrench and independent body qacc. Only its Euler
    velocity feeds the decision; sleep_step owns pose and history writes.
    """
    if data.dtype.type(model.dt) != data.dtype.type(model.solve.opt.timestep):
        raise ValueError('solve and sleep timesteps must match')
    if data.mapped.dtype != np.bool_ or data.mapped.shape != (data.nenv, model.nbody):
        raise ValueError('invalid mapped body mask')
    if data.body_jacobian.dtype != data.dtype or data.body_jacobian.shape != (*data.mapped.shape, 6, model.solve.nv):
        raise ValueError('invalid body_jacobian')

    fields = {name: getattr(data, 'solve_' + name) for name in SOLVE_READS}
    entry = _Solve(data.nenv, data.dtype, **fields, qacc_warmstart=fields['qacc'])
    corrected = noslip_step.run(model.solve, entry)
    velocity = integrate_euler.run(model.solve, corrected).qvel
    twist = np.einsum('ebij,ej->ebi', data.body_jacobian, velocity)
    bad = 1 << bit('BAD_STATE')
    live = ~data.reset & ((data.flags & bad) == 0)
    update = live[:, None] & data.mapped & ~data.fixed & ~data.sleeping
    motion = np.where(update[..., None], twist, data.qvel)
    result = sleep_step.run(model, data.replace(qvel=motion))

    commit = ~data.reset & ((result.flags & bad) == 0)
    writes = {}
    for name in SOLVE_WRITES:
        value = getattr(corrected, name)
        mask = commit.reshape((data.nenv,) + (1,) * (value.ndim - 1))
        writes['solve_' + name] = np.where(mask, value, fields[name])
    return result.replace(qvel=np.where(commit[:, None, None], result.qvel, data.qvel), **writes)
