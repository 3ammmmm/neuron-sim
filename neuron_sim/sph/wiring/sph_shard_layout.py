"""Tool glue of ``sph_shard_layout``: ``sim.tool('sph_shard_layout', groups=...)``.

Builds the per-shard field transfers of the attached SPH batch for the environment ``groups``
(one sequence of environment ids per shard) and returns the ``SphShardLayout``: ``split(env)``
and ``reassemble(env)`` give the transfers of one environment's row, ``particles(env, slots)`` the
sparse particle payload. Particle values are not read and nothing is written.

The layout covers the SPH step fields of the plain advance only. With declared term state
(``concentration``, ``inlets``, ``frame``, ``boundary_normal`` and the other ``Options`` fields of
``TERM_STATE``) or on ``device='trn'`` the tool raises ``NotImplementedError`` naming them.
"""

from neuron_sim.sph.core import sph_shard_layout

__all__ = ['entry']


def entry(sim, groups, G=1):
    """Return ``sph_shard_layout.build`` for the model and batch of ``sim``."""
    solver = sim.solver('sph')
    unsupported = []
    if solver._terms:
        unsupported.append('declared term state ' + ', '.join(solver._terms))
    if sim._device == 'trn':
        unsupported.append("device='trn'")
    if unsupported:
        raise NotImplementedError('sph_shard_layout covers only the SPH step fields of the plain advance; '
                                  'not available with ' + '; '.join(unsupported))
    return sph_shard_layout.build(sim._model, sim._data, groups, G=G)
