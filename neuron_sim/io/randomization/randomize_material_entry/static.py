"""Map committed geometry tables to uncompacted collision candidates."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.io.randomization.randomize_step.static import MATERIAL
from neuron_sim.types import Binding

STAGES = ('mj_kinematics', 'mj_comPos', 'mj_collision')
OUTPUTS = ('contact_friction', 'contact_solref', 'contact_solimp')
BINDING = Binding('randomize_material_entry',
                  ('contact_cand', 'randomize_env_ids', *('randomize_' + name for name in MATERIAL), *OUTPUTS),
                  OUTPUTS)


def topology(model):
    config = model.stat['randomize_config']
    group = config.material['group']
    source = np.asarray(model.stat.get('randomize_geom_source', np.arange(model.ngeom)))
    if (source.shape != (model.ngeom,) or source.dtype.kind not in 'iu'
            or (source < -1).any() or (source >= len(group)).any()):
        raise ValueError('invalid randomization geometry mapping')
    layout = make_contact_layout(model)
    pairs = np.empty(layout.ncand, np.int32)
    for entries in layout.candidates.values():
        for pair, start, count in entries:
            pairs[start:start + count] = pair
    if model.opt.solmix:
        raise NotImplementedError('randomize_material_entry requires default solmix')
    return source, group, len(config.ranges['material_offset']), layout.pair_id[pairs]
