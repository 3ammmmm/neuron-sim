"""LocalPlan adapters retaining the original NKI leaves and batch packing."""

from copy import copy
from functools import partial

import nki

from neuron_sim.cloth.core.cloth_batch_state import kernel as cloth_batch_state
from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
from neuron_sim.coupling.deformable import step_fem_cloth
from neuron_sim.fem.core import fem_step_entry
from neuron_sim.runtime import conv as _conv

BINDING = step_fem_cloth.CLOTH.binding


def _simulate(leaf, *args):
    return nki.simulate(leaf.function)(*args)


def build(model, G=1, *, ports=step_fem_cloth.CLOTH):
    if ports is step_fem_cloth.CLOTH:
        bound = cloth_batch_state.Bound(model.stat[ports.local.segment])
        advance = cloth_step_entry.build(bound, G).run
    else:
        leaf = fem_step_entry.build(model.stat['fem_cloth_mesh'], G, history=ports is step_fem_cloth.HISTORY)

        def advance(current, launch):
            program = copy(leaf)
            program.simulate_batch = partial(launch, leaf)
            return program.simulate(current)

    def run(data, launch=_simulate):
        return ports.commit(data, advance(ports.project(model, data), launch))

    return _conv.LocalPlan(run)
