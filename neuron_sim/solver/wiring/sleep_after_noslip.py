"""sleep_after_noslip in place of noslip_step and the sleep step: the sleep decision takes the model's velocities.

With ``Options(noslip_iterations=n, sleep=Sleep(..., source="noslip", bodies=...))`` the NoSlip pass after
the Newton solve is sleep_after_noslip: it corrects the solve with noslip_step, integrates the
corrected velocity once (Euler) and gives each sleep body that ``Sleep(bodies=...)`` maps to a model
body the twist of that body's COM (linear, then angular; COM Jacobians of the solved frame) before
the sleep step decides and commits. Unmapped, fixed and sleeping bodies keep their own twists. The
solve's NoSlip writes are committed where the sleep environment is neither reset nor held for a bad
state. The sleep step runs inside the NoSlip schedule, so no separate sleep advance is declared: the
sleep fields are state of the NoSlip extension, which is their only writer.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.support import reference as _support
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING as LINKED
from neuron_sim.solver.sleep.sleep_after_noslip.static import SOLVE_READS, SOLVE_WRITES
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.types import make_data_class

NAME = 'Sleep(source="noslip") (sleep_after_noslip)'
_SLEEP = tuple(spec.name for spec in FIELDS)
READS = (*SOLVE_READS, 'xipos', 'cdof', 'subtree_com', *('sleep_' + name for name in _SLEEP))
"""Simulation fields and sleep advance fields the hook reads."""
WRITES = tuple('sleep_' + name for name in PORTS.writes)
"""Sleep fields the hook commits (state of the NoSlip extension that runs it)."""
_Batch = make_data_class(dict.fromkeys(LINKED.reads + LINKED.writes))


def check(model, bodies):
    """Refuse sleep bodies that name no model body."""
    from neuron_sim.errors import OptionsError

    if np.any(bodies >= model.nbody):
        raise OptionsError(f'solver Options.sleep: {NAME}: sleep bodies name model bodies beyond {model.nbody - 1}')


def step(model, data, *, config, bodies):
    """Correction hook of the NoSlip schedule: the solve's NoSlip fields and the committed sleep fields."""
    nenv, dtype = data.qvel.shape[0], data.qvel.dtype
    mapped = bodies >= 0
    jacobian = np.zeros((nenv, len(bodies), 6, model.nv), dtype)
    if mapped.any():
        ids = bodies[mapped]
        linear, angular = _support.jac(model, data, data.xipos[:, ids], ids)
        jacobian[:, mapped] = np.concatenate((linear, angular), axis=-1).swapaxes(-1, -2)
    fields = {name: getattr(data, 'sleep_' + name) for name in _SLEEP}
    fields.update(('solve_' + name, getattr(data, name)) for name in SOLVE_READS)
    batch = _Batch(nenv, dtype, **fields, mapped=np.broadcast_to(mapped, (nenv, len(bodies))).copy(),
                   body_jacobian=jacobian)
    linked = SimpleNamespace(**vars(config), solve=model)
    result = ops.reference('sleep_after_noslip')(linked, batch)
    updates = {'sleep_' + name: getattr(result, name) for name in PORTS.writes}
    updates.update((name, getattr(result, 'solve_' + name)) for name in SOLVE_WRITES)
    return updates


def carry(model, batch):
    """Pass-through transition for a sleep advance whose sleep step already ran; the solver options no
    longer declare such an advance (the NoSlip extension owns the sleep fields)."""
    return batch
