"""Resident Newton → optional NoSlip → Euler, starting at assembled constraint rows."""

from numbers import Integral

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.runtime import plan
from neuron_sim.runtime import resident_plan as _resident_plan
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.noslip.noslip_step import kernel as noslip_step
from neuron_sim.types import Binding, DisableBit, IntegratorType, SolverType

OPERATOR = Operator(
    name="noslip_resident",
    summary="Resident plan of the Newton solve, the optional NoSlip pass and the Euler step.",
    reference=(),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

_SOLVE = step_noslip.BINDING
_EULER = integrate_euler.BINDING
BINDING = Binding('noslip_resident', _SOLVE.reads + tuple(
    field for field in _EULER.reads if field not in _SOLVE.reads + _SOLVE.writes
), _SOLVE.writes + _EULER.writes)


def build(m, G=1, *, integrate=True):
    """Leave Euler to the public step when building its solve replacement."""
    if type(G) is not int or G != 1:
        raise ValueError('resident plans require G=1')
    if m.opt.integrator != IntegratorType.EULER:
        raise NotImplementedError('resident NoSlip requires Euler')
    if m.opt.solver != SolverType.NEWTON or not m.opt.disableflags & DisableBit.ISLAND:
        raise NotImplementedError('NoSlip requires Newton with islands disabled')
    count = m.opt.noslip_iterations
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError('noslip_iterations must be a nonnegative integer')
    if count and step_noslip.EXTENSION not in plan.declarations(m):
        raise ValueError('enable NoSlip with step_noslip.with_noslip before building')

    modules = (solve_newton, noslip_step) if count else (solve_newton,)
    if integrate:
        modules += (integrate_euler,)
    inputs, values, latest, stages = {}, {}, {}, []
    for module in modules:
        kernel = module.build(m)
        segment = kernel.segment
        if any(shape[0] != nl.tile_size.pmax for shape in kernel.shapes):
            raise ValueError(f'{segment}: expected full partition tiles')
        sources = {}
        for field in kernel.input_names:
            if field not in latest:
                inputs[field] = field
            sources[field] = latest.get(field, field)
        targets = {field: f'{segment}_{field}' for field in kernel.output_names}
        values.update({value: field for field, value in targets.items()})
        stages.append(_resident_plan.Stage(segment, kernel, sources, targets))
        latest.update(targets)
    return _resident_plan.Plan(inputs, values, tuple(stages), latest)
