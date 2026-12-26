"""Operation kinds the convex lowering issues as plain tile operations.

Prism loops of the height-field kernels and the prism feature emitter issue only these, plus their own
loop kinds. Anything else would need a lowering of its own.
"""


def convex_tile_kinds():
    """The plain tile operations of ``runtime.conv`` and the five extra operations of the convex kernels."""
    from neuron_sim.runtime import conv as _conv

    plain = {'copy', *_conv._ACTIVATIONS, 'recip_exact', 'rsqrt_exact', 'min_cols', 'sum_cols', 'signbit', 'neg',
             'fill', 'lt', 'ge', 'le', 'or_mask', 'recip_step', 'rsqrt_step', 'scale', 'offset', 'mask_bits',
             'mul', 'mul_rows', 'add', 'sub', 'copy_if', 'greater'}
    return frozenset(plain | {'max8', 'find8', 'expand', 'clamp01', 'convex_sqrt'})
