"""Opt-in replacement of the monolithic Newton or CG solve in a rigid step."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import step_extension
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.core.cone_step.static import BINDING
from neuron_sim.types import DisableBit, SolverType

OPERATOR = Operator(
    name="step_friction_cone",
    summary="Opt-in replacement of the monolithic Newton or CG solve in a rigid step by the cone step.",
    reference=(),
    kernel=(),
    static=(),
    host=("EXTENSION", "prepare", "FrictionConeSim"),
    device_entry=None,
    status="chip",
    internal=False,
)

EXTENSION = step_extension.StepExtension(BINDING, 'solve')


def _extensions(model):
    if model.opt.disableflags & DisableBit.CONSTRAINT:
        return ()
    if model.opt.solver not in (SolverType.NEWTON, SolverType.CG) or model.opt.noslip_iterations:
        raise NotImplementedError('cone_step requires Newton or CG without noslip')
    if not model.opt.disableflags & DisableBit.ISLAND:
        raise NotImplementedError('cone_step requires disabled islands')
    return (EXTENSION,)


def _row_keys(model, nenv):
    rows = make_constraint_layout(model)
    for name in ('efc_type', 'efc_id'):
        yield name, np.broadcast_to(getattr(rows, name), (nenv, rows.nefc_max))


def prepare(model, data):
    """Bind fixed row keys once; pass the returned pair to launcher.run_plan."""
    model = step_extension.with_extensions(model, *_extensions(model))
    return model, data.replace(**{name: values.copy() for name, values in _row_keys(model, data.nenv)})


class FrictionConeSim(Sim):
    """Sim with cone routing and fixed row ownership restored on partial resets."""

    def __init__(self, source, nenv=1, device='reference', dtype=np.float32):
        super().__init__(source, nenv, device, dtype)
        step_extension.enable(self, *_extensions(self._model))
        # The full keys are also the reset value of every row, as solver._bind_row_keys makes them for
        # Options(cone_groups=True): paths that build rows from a blank batch (restore, set_state, fork,
        # ns.load) take the keys from that table (Sim._with_row_keys), so they keep them like reset does.
        keys = {name: np.array(values) for name, values in _row_keys(self._model, self._data.nenv)}
        if self._adapter:
            self._data.spare['reset'] = {**self._data.spare.get('reset', {}), **keys}
        else:
            self._step_initial = {**self.__dict__.get('_step_initial', {}), **keys}

    def reset(self, env_ids=None, *, qpos=None, qvel=None, keyframe=None, policy=None):
        """Reset like :meth:`Sim.reset`, then restore the fixed row keys of the reset environments."""
        super().reset(env_ids, qpos=qpos, qvel=qvel, keyframe=keyframe, policy=policy)
        ids = self._env_ids(env_ids)
        for name, values in _row_keys(self._model, len(ids)):
            self._store(name, ids, values)
