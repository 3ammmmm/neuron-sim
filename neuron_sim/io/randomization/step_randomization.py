"""Model-local randomization declarations and lossless record ports."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.plan import Implementation
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.io.randomization.randomize_com_entry import static as randomize_com_entry
from neuron_sim.io.randomization.randomize_material_entry import static as randomize_material_entry
from neuron_sim.io.randomization.randomize_step_adapter import static as randomize_step_adapter
from neuron_sim.io.randomization.randomize_step_adapter.static import unpack as unpack

OPERATOR = Operator(
    name="step_randomization",
    summary="Step extensions that declare a randomization draw and its body and material consumers.",
    reference=(),
    kernel=(),
    static=(),
    host=("extensions",),
    device_entry=None,
    status="chip",
    internal=False,
)


def _build(model, G=1):
    from neuron_sim.io.randomization.randomize_step.kernel import resident_leaf

    return resident_leaf(model, G)


def extensions(config, *, material=False, geom_source=None):
    """Declare a draw and its consumers. Geometry sources default to model order."""
    from neuron_sim.io.randomization.randomize_step_adapter.reference import run

    sample = StepExtension(randomize_step_adapter.BINDING, 'pre_step', config.fields,
                           implementation=Implementation(randomize_step_adapter.BINDING, run, _build),
                           static_config=(('randomize_config', config),))
    body = StepExtension(randomize_com_entry.BINDING, 'replace_com_pos')
    if not material:
        if geom_source is not None:
            raise ValueError('geom_source requires material=True')
        return sample, body
    mapping = () if geom_source is None else (('randomize_geom_source', tuple(geom_source)),)
    return sample, body, StepExtension(randomize_material_entry.BINDING, 'material', static_config=mapping)
