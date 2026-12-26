"""``sim.tool('sph_shard_layout', groups=...)`` against ``sph_shard_layout.build`` on the same batch.

With declared term state the tool refuses and names the fields.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.sph.core import sph_shard_layout
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, FRACTIONS, cloud
from tests.sph.wiring.test_sph_split_merge import attached


def test_transfers_match_build():
    sim = attached(nenv=3)
    groups = [[2, 0], [1]]
    layout = sim.tool('sph_shard_layout', groups=groups)
    expected = sph_shard_layout.build(sim._model, sim._data, groups)
    for env in range(3):
        assert layout.split(env) == expected.split(env)
        assert layout.reassemble(env) == expected.reassemble(env)
        assert layout.particles(env, [0, 2]) == expected.particles(env, [0, 2])


def test_term_state_is_refused_by_name():
    sim = ns.Sim(XML, 2, device='reference')
    sim.attach(ns.sph.Options(CONFIG, cloud(), concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()))
    with pytest.raises(NotImplementedError, match='concentration'):
        sim.tool('sph_shard_layout', groups=[[0], [1]])
