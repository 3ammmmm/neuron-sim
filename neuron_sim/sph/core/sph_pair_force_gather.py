"""Gather supplied SPH internal forces independently in each environment."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pair_force_gather",
    summary="Gather supplied SPH pair forces onto particles independently in each environment.",
    reference=("sph_pair_force_gather",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def sph_pair_force_gather(pair, force_i, pair_valid, nparticle):
    """Return force (E, N, 3) and int32 contribution count (E, N), N=nparticle.

    Each enabled (E, P) slot names two distinct local IDs in pair (E, P, 2).
    Add force_i (E, P, 3) to the first and its negative to the second.
    Process records once in slot order, including repeated pairs and zero forces.
    Disabled slots may contain arbitrary padding.
    """
    pair = np.asarray(pair)
    force_i = np.asarray(force_i)
    pair_valid = np.asarray(pair_valid, dtype=bool)
    if pair_valid.ndim != 2 or pair.shape != (*pair_valid.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if force_i.shape != (*pair_valid.shape, 3) or force_i.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 force_i (env, slot, 3)')

    env, slot = np.nonzero(pair_valid)
    endpoints = pair[env, slot]
    if np.any(endpoints < 0) or np.any(endpoints >= nparticle) or np.any(endpoints[:, 0] == endpoints[:, 1]):
        raise ValueError('active pairs require two distinct particle IDs in [0, nparticle)')

    force = np.zeros((len(pair), nparticle, 3), dtype=force_i.dtype)
    count = np.zeros((len(pair), nparticle), dtype=np.int32)
    active_force = force_i[env, slot]
    index = (env[:, None], endpoints)
    np.add.at(force, index, np.stack((active_force, -active_force), axis=1))
    np.add.at(count, index, 1)
    return force, count
