"""Opt-in texturing of the step-start surface, publishing only final RGB."""

from dataclasses import replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, step_extension
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.texture.render_texture_step import static as render_texture_step

OPERATOR = Operator(
    name="step_texture",
    summary="Opt-in texturing of the step-start surface, publishing only final RGB.",
    reference=(),
    kernel=(),
    static=(),
    host=("CHAIN", "MATERIAL", "TEXTURE", "TextureChain", "resident_chain", "enable", "write_uv"),
    device_entry=None,
    status="chip",
    internal=False,
)

CHAIN = RenderChain((raster.BINDING, render_texture_step.BINDING), render_texture_step.BINDING.writes)


MATERIAL = layout.FieldSpec('geom_matid', ('ngeom',), 'int', 'raster', 'geom_matid')
TEXTURE = replace(render_texture_step.BINDING, reads=(*render_texture_step.BINDING.reads, MATERIAL.name))


def _resident(model):
    from neuron_sim.render.texture.render_texture_step.kernel import build_resident

    return build_resident(model, dynamic=True)


class TextureChain(step_extension.ResidentChain):
    @property
    def inputs(self):
        return (*CHAIN.inputs, MATERIAL)

    def validate(self, model):
        if self.bindings != (raster.BINDING, TEXTURE) or self.groups != (((TEXTURE.segment,), _resident),):
            raise ValueError('expected raster followed by dynamic texture')
        step_extension.ResidentChain(CHAIN.bindings, self.outputs, self.groups).validate(model)


def resident_chain(outputs=('raster_geomid', 'raster_depth', 'raster_rgb')):
    """Declare a trn-only group; the ordinary reference and NKI pass keep their original ABI."""
    return TextureChain((raster.BINDING, TEXTURE), outputs, (((TEXTURE.segment,), _resident),))


def enable(sim, raster_uv, geom_matid=None):
    """Bind normalized UV and optionally an int32 [environment, geom] table on trn.

    Dynamic mode also publishes geometry and depth. Replace either input with Sim.write.
    """
    if geom_matid is None:
        step_extension.enable(sim, CHAIN, raster_uv=raster_uv)
    else:
        if sim._device != 'trn':
            raise ValueError('dynamic texture requires device trainium')
        step_extension.enable(sim, resident_chain(), raster_uv=raster_uv, geom_matid=geom_matid)


def write_uv(sim, raster_uv):
    """Replace the local coordinates for subsequent steps without changing the published frame.

    A wrong value is refused with the same error class on every device, as ``Sim.write`` refuses it on
    trainium: ``InvalidTypeError`` (also a TypeError) for a value that is not a NumPy array of the batch dtype,
    ``ShapeError`` (also a ValueError) for a wrong shape. ``ValueError`` when no ``raster_uv`` input is declared.
    """
    current = None if sim._adapter else getattr(sim._data, 'raster_uv', None)
    if isinstance(current, np.ndarray):
        # On the host; on trainium Sim.write (through step_extension.write_uv) checks the value itself.
        if not isinstance(raster_uv, np.ndarray) or raster_uv.dtype != current.dtype:
            from neuron_sim.errors import InvalidTypeError

            what = type(raster_uv).__name__ if not isinstance(raster_uv, np.ndarray) else f'dtype {raster_uv.dtype}'
            raise InvalidTypeError(f'raster_uv must be a NumPy array with dtype {current.dtype}; got {what}. '
                                   f'Convert it with np.asarray(value, dtype=np.{current.dtype.name})')
        if raster_uv.shape != current.shape:
            from neuron_sim.errors import ShapeError

            raise ShapeError(f'raster_uv must have shape {current.shape}, got {raster_uv.shape}')
    step_extension.write_uv(sim, raster_uv)
