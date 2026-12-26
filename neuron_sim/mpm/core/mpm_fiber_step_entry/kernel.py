"""Fused PIC advance with a fixed fiber ABI, including zero group capacity."""

import nki.language as nl

from neuron_sim.mpm.core.mpm_step_entry import kernel as mpm_step_entry
from neuron_sim.mpm.core.mpm_fiber_batch.static import group_materials
from neuron_sim.mpm.core.mpm_fiber_step_entry.static import BINDING as BINDING
from neuron_sim.mpm.core.mpm_fiber_step_entry.static import FIELDS as FIELDS


def build(m, G=1):
    def create():
        group_materials(m, nl.float32)
        kernel = mpm_step_entry._build(m, G)
        if (kernel.reads, kernel.writes) != (BINDING.reads, BINDING.writes):
            raise ValueError('incompatible MPM fiber ports')
        kernel.segment = BINDING.segment
        return kernel

    return m.cache((__name__, G), create)
