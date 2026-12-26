"""Binding, draw blocks and Philox4x32-10 constants of the path tracer's random numbers.

Philox4x32-10 (Salmon et al. 2011) maps a 64-bit key and a 128-bit counter to four 32-bit words. The path tracer
addresses it as

    key     (key0, key1)         = (seed, environment id)
    counter (c0, c1, c2, c3)     = (pixel, sample, bounce, block)

where ``pixel`` is the index inside one environment, ``cam * H * W + row * W + column``. Every word becomes a
float32 uniform ``(word >> 8) * 2**-24``, exact and in [0, 1). One call gives four uniforms ``u0 .. u3`` per ray.

Draw table (which uniform is used where):

    BLOCK_CAMERA  bounce 0 only: u0, u1 pixel jitter; u2, u3 unused
    BLOCK_LIGHT   u0 light choice, u1, u2 position on the light, u3 box face
    BLOCK_BSDF    u0 lobe choice, u1, u2 direction, u3 Russian roulette
"""

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_random', ('key0', 'key1', 'c0', 'c1', 'c2', 'c3'), ('unit',))

BLOCK_CAMERA, BLOCK_LIGHT, BLOCK_BSDF = 0, 1, 2

# Round multipliers and key increments (Weyl constants) of Philox4x32.
M0 = 0xD2511F53
M1 = 0xCD9E8D57
W0 = 0x9E3779B9
W1 = 0xBB67AE85
