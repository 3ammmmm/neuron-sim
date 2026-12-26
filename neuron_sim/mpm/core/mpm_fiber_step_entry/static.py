"""Explicit advance for models declaring MPM fiber slots, including zero capacity."""

from dataclasses import replace

from neuron_sim.runtime.plan import StepExtension
from neuron_sim.mpm.core.mpm_fiber_batch.static import FIELDS
from neuron_sim.mpm.core.mpm_step_state import WITH_FIBERS

STAGES = ()
BINDING = replace(WITH_FIBERS, segment='mpm_fiber_step_entry')
EXTENSION = StepExtension(BINDING, 'advance', state=FIELDS)
