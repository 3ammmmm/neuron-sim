"""Render current world poses without advancing the simulation."""

from neuron_sim.runtime import launcher
from neuron_sim.runtime.device_names import canonical
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.core.batch_camera.static import BINDING


class BatchCamera(RenderChain):
    """Single producer for step_extension.enable; publish images, not diagnostics."""

    def validate(self, model):
        if self.bindings != (BINDING,):
            raise ValueError('expected one batch_camera producer')
        RenderChain((raster.BINDING,), self.outputs).validate(model)


CHAIN = BatchCamera((BINDING,))


def run(model, data, *, device='reference'):
    """Return the batch and its dispatch record, including physical simulator steps."""
    device = canonical(device)
    if device not in ('reference', 'sim', 'trn'):
        raise ValueError(f'unsupported batch_camera device: {device}')
    result = launcher.run_segment(model, data, BINDING.segment, device=device)
    return result, launcher.last_run()
