"""Bindings of the path tracer's film.

    ACCUMULATE  total += value on valid lanes             (one lane per pixel, RGB)
    RESOLVE     linear = total * (exposure / count)
    AOV         out_total = total + [albedo, normal, depth, 1] on lanes whose ray hit a surface
    TONEMAP     display = tone curve(linear)              (per colour channel)

The kernels take ``valid`` and ``hit`` as float32 0/1 lanes; the ``out_<name>`` fields of a kernel context hold the
writes (the AOV write is already named ``out_total``). An AOV total has ``AOV_WIDTH`` columns: the albedo sum (3),
the normal sum (3), the depth sum and the number of hit samples. The sRGB encoding of the resolved image has no
binding: it runs on the host on every device.
"""

from neuron_sim.types import Binding

ACCUMULATE = Binding('pathtrace_accumulate', ('total', 'value', 'valid'), ('total',))

RESOLVE = Binding('pathtrace_resolve', ('total',), ('linear',))

AOV = Binding('pathtrace_film_aov', ('total', 'albedo', 'normal', 'depth', 'hit'), ('out_total',))

TONEMAP = Binding('pathtrace_tonemap', ('linear',), ('display',))

AOV_WIDTH = 8
