"""Tiled rasterisation with closed per-camera clipping intervals along the viewing axis.

Called by name: ``ns.ops.run('raster_clip', model, data, intervals)`` runs the reference ``run`` with an
explicit (ncam, 2) table; without ``intervals`` it reads the table ``Options(clip=...)`` stored in the model
statics. The kernel is called directly: ``ns.ops.build('raster_clip', model, intervals)`` (or
``kernel.build(model, intervals)``) returns a kernel whose ``simulate(data)`` renders a float32 engine batch,
on the chip inside ``neuron_sim.runtime.executor.using('trainium')``; ``ns.ops.launch`` does not take it. In
the step, ``Options(clip=...)`` renders through the reference on the host on cpu and simulator; device
trainium refuses ``clip``.
"""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="raster_clip",
    summary="Tiled rasterisation with closed per-camera clipping intervals along the viewing axis.",
    reference=("bin", "run"),
    kernel=("build", "BINDING", "FRONT", "emit", "ClipKernel", "build_setup", "sbuf_bytes"),
    static=("make_raster_clip",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
