"""Binds the attached FEM mesh and state to checkpoint export and restore by stable node, element and environment IDs."""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.core import fem_restart
from neuron_sim.fem.core import fem_step_state


def _current(solver):
    values = solver.read(*(spec.name for spec in fem_step_state.FIELDS))
    position = values['position']
    return fem_step_state.FemData(len(position), position.dtype,
                                  **{name: np.array(value) for name, value in values.items()})


# Term fields a user writes before a step: inputs, kept at their current values like the other inputs.
_INPUTS = frozenset(('external_force', 'target_position', 'constrained', 'interface_opening', 'interface_damage'))
# Term fields the step options carry from step to step.
_OPTION_STATE = {
    'fem_creep': ('creep_strain',), 'fem_thermal_creep': ('creep_strain',), 'fem_creep_consistent': ('creep_strain',),
    'fem_mixed_pressure': ('element_pressure',), 'fem_budgeted_substeps': ('remaining_dt',),
    'fem_thermal_clock': ('clock_time', 'pending_heat', 'pending_dt', 'next_thermal_time', 'remaining_dt'),
}


def _term_state(solver):
    """The term fields the attached selection carries from step to step, sorted."""
    names = {spec.name for spec in fem_step_state.TERM_FIELDS} - _INPUTS
    options = solver.options
    kept = set()
    for item in options.terms:
        # The table is keyed by the plain unit name; a term may be spelled topic-qualified or with leading
        # underscores, which Options.attach accepts.
        stage = solver.OPERATORS[ops.get(getattr(item, 'name', item)).name]
        kept |= {port[6:] for port in (*stage.reads.values(), *stage.writes.values())
                 if port.startswith('state.') and port[6:] in names}
    for value in (options.stress, options.nodal, options.advance):
        kept.update(_OPTION_STATE.get(getattr(value, 'name', value), ()))
    return sorted(kept)


def run(sim, action, saved=None, reset=None):
    """``action='export'`` returns a ``Snapshot`` of the current FEM state; ``action='restore'`` writes one back.

    Export detaches the persistent state (``ns.fem`` state fields position, velocity, temperature and the
    material history) with the mesh identities. Restore matches nodes, elements and environments by their
    IDs, writes the restored state fields through the FEM solver for the following steps and returns the
    restored record. Inputs and scratch keep their current values, and so do environments that are not in
    the snapshot or are selected by ``reset`` (boolean, one per environment).
    With terms or options that carry term state from step to step (``ns.fem.TERM_FIELDS`` other than the
    inputs ``external_force``, ``target_position``, ``constrained``, ``interface_opening`` and
    ``interface_damage``) it raises ``NotImplementedError``: that state is not in the snapshot.
    """
    solver = sim.solver('fem')
    kept = _term_state(solver)
    if kept:
        raise NotImplementedError(f'fem_restart: the snapshot holds the ns.fem state fields only; the selected terms '
                                  f'or options keep {", ".join(kept)}')
    mesh = solver.options.mesh
    current = _current(solver)
    if action == 'export':
        if saved is not None or reset is not None:
            raise ValueError("fem_restart: action='export' takes no saved snapshot or reset mask")
        return fem_restart.export(mesh, current)
    if action != 'restore':
        raise ValueError(f"fem_restart: action is 'export' or 'restore', not {action!r}")
    if saved is None:
        raise ValueError("fem_restart: action='restore' needs saved=<the Snapshot of action='export'>")
    restored = fem_restart.restore(saved, mesh, current, reset)
    solver.write(**{name: getattr(restored, name) for name in fem_step_state.STATE})
    return restored
