"""Camera clip planes for the raster (``Options.clip``): raster_clip replaces raster.

With ``clip`` set, the raster pass of the Sim's step on the host (the render chain's lit and textured frame,
and the shadow step's frame) renders through raster_clip; ``camera.render()`` and
``sim.query('batch_camera')`` ignore clip. In the step a primitive or curved hit counts only when its axial
depth lies in the camera's closed [near, far] interval, so what lies behind a clipped surface shows through.
The published images keep their layout. On the host only: on reference, and on sim, where the raster pass runs its
reference on the host (``RenderChain.host``) and the shadow step its host form.

``clip`` is (C,2): per camera the near and far axial distances in world units, ``0 <= near <= far``.
"""

from neuron_sim import ops
from neuron_sim.render.core.raster_clip.static import make_raster_clip


def table(value, model):
    """``clip`` checked against ``model``: a read-only (C,2) float64 table."""
    from neuron_sim.errors import OptionsError

    try:
        return make_raster_clip(model, value, 'float64')
    except ValueError as error:
        raise OptionsError(f'render Options.clip: clip: {error}') from None


def run(m, d, clip):
    """The raster frame of ``d`` rendered with the clip table ``clip``."""
    return ops.reference('raster_clip')(m, d, clip)
