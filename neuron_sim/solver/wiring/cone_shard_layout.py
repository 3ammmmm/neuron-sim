"""Row transfer plans of the attached cone-group solve between a global batch and one shard.

``sim.tool('cone_shard_layout', physical_envs=n, mapping=((global_env, local_env), ...))`` returns the
``ConeShardLayout`` of ``cone_shard_layout.plan_cone_shard_layout`` for the current constraint rows of the
simulation: the fixed row prefix and every contact group of each mapped environment, as flattened record
ranges of the global batch and of a shard of ``physical_envs`` environments. Nothing is moved. Needs
``Options(cone_groups=True)``.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim.solver.core.cone_shard_layout import plan_cone_shard_layout
from neuron_sim.solver.wiring import _read

_FIELDS = ('efc_type', 'efc_id', 'efc_active', 'contact_dim', 'contact_cand', 'contact_geom')


def run(sim, physical_envs, mapping):
    if not sim.solver('solver').options.cone_groups:
        raise ValueError('cone_shard_layout: plans the rows of the cone-group solve; '
                         'attach ns.solver.Options(cone_groups=True)')
    data = SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **_read.read(sim, *_FIELDS))
    return plan_cone_shard_layout(sim._model, data, physical_envs, mapping)
