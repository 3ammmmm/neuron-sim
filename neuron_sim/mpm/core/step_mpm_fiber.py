"""Opt in to the fixed fiber PIC advance and exchange complete MPM frames."""

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_fiber_step_entry import static as entry
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import attach, step_extension

OPERATOR = Operator(
    name="step_mpm_fiber",
    summary="Opt in to the fixed fiber PIC advance and exchange complete MPM frames.",
    reference=(),
    kernel=(),
    static=(),
    host=("extension", "enable", "exchange"),
    device_entry=None,
    status="reference",
    internal=False,
)


def extension(layout):
    """Select by declared fiber layout, including zero group capacity."""
    if layout.materials is None or layout.binding != state.WITH_FIBERS or layout.fields != entry.FIELDS:
        raise ValueError('expected an MPM fiber layout')
    if layout.dimensions.nparticle and layout.dimensions.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    return entry.EXTENSION


def enable(sim, values, axes):
    """Validate and bind an initial frame by value on device cpu or simulator."""
    layout = state.build(sim._model, sim._data.nenv, sim._data.dtype)
    advance = extension(layout)
    layout.validate(values, axes)
    step_extension.enable(sim, advance, **values)


def exchange(sim, values, axes, *, reset=None):
    """Install a new complete MPM frame (for example one produced by mpm_fiber_batch.migrate).

    Rigid state and the plan are left as they are.

    reset is a boolean mask in committed row order. Only these environments
    and new identities may receive fresh history. Incoming scratch must be zero.
    On device trainium the frame is written into the resident batch.
    """
    if not any(getattr(item, 'binding', None) == entry.EXTENSION.binding
               for item in step_extension.declarations(sim._model)):
        raise ValueError('expected the fiber advance to be enabled')
    layout = state.build(sim._model, sim._data.nenv, sim._data.dtype)
    committed = {name: value for name, value in step_extension.read_state(sim, 'mpm').items()
                 if name in layout.shapes}
    if reset is not None:
        if not isinstance(reset, np.ndarray) or reset.dtype != np.bool_ or reset.shape != (sim._data.nenv,):
            raise ValueError('expected a boolean reset mask of shape (nenv,)')
        committed['particle_valid'][reset] = False
        committed['group_id'][reset] = -1
        committed['material_slot'][reset] = -1
    layout.validate_exchange(committed, values, layout.axes, axes)
    # write_state copies each array and, on device trainium, writes it into the resident batch.
    attach.write_state(sim, **attach.qualified(sim, 'mpm', values))
