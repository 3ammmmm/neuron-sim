"""Opt-in lighting of the current pre-integration raster frame."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import step_extension
from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.lighting.render_light_step import static as render_light_step

OPERATOR = Operator(
    name="step_lighting",
    summary="Opt-in lighting of the current pre-integration raster frame.",
    reference=(),
    kernel=(),
    static=(),
    host=("build_resident", "LIGHTING", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


def build_resident(model):
    from neuron_sim.render.lighting import render_light_resident

    return render_light_resident.build(model)


LIGHTING = step_extension.ResidentChain(
    (raster.BINDING, render_light_step.BINDING),
    groups=(((raster.BINDING.segment, render_light_step.BINDING.segment), build_resident),),
)


def enable(sim):
    """Publish depth, geom IDs, world normals and lit RGB on each Sim.step."""
    step_extension.enable(sim, LIGHTING)
