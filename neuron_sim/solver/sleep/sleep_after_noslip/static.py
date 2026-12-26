"""Standalone sleep ports plus a separate reduced-coordinate solve workspace."""

from neuron_sim.runtime import layout
from neuron_sim.rigid.integrators.integrate_euler import static as integrate_euler
from neuron_sim.solver.noslip.noslip_step import static as noslip_step
from neuron_sim.solver.sleep.sleep_step import static as sleep_step
from neuron_sim.types import Binding

STAGES = ()
SOLVE_READS = tuple(dict.fromkeys(noslip_step.BINDING.reads + integrate_euler.BINDING.reads))
SOLVE_WRITES = noslip_step.BINDING.writes
BINDING = Binding(
    'sleep_after_noslip',
    sleep_step.BINDING.reads + ('mapped', 'body_jacobian') + tuple('solve_' + name for name in SOLVE_READS),
    sleep_step.BINDING.writes + tuple('solve_' + name for name in SOLVE_WRITES),
    calls=('noslip_step', 'integrate_euler', 'sleep_step'),
)


def _solve_field(spec):
    name = 'solve_' + spec.name
    shape = tuple(lambda model, axis=axis: layout.field_shapes(spec, model.solve)[0][axis]
                  for axis in range(len(spec.shape)))
    return layout.FieldSpec(name, shape, spec.kind, BINDING.segment, name)


_layout = layout.table(None)
FIELDS = sleep_step.FIELDS + (
    layout.FieldSpec('mapped', ('nbody',), 'bool', BINDING.segment, 'mapped'),
    layout.FieldSpec('body_jacobian', ('nbody', 6, lambda model: model.solve.nv), 'real',
                     BINDING.segment, 'body_jacobian'),
) + tuple(_solve_field(_layout[name]) for name in SOLVE_READS)
