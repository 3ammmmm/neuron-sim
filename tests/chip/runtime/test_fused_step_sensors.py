"""The quadruped's whole step as one fused program on the chip, sensors included.

The fused step (one or two environments per partition) runs one launch per step and gives the same bytes as
the segment-by-segment step on the chip.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import launcher, plan
from neuron_sim.sim import Sim
from tests.support import fixtures as testing

pytestmark = pytest.mark.chip

SIZE = 256
STEPS = 3
FIELDS = ('qpos', 'qvel', 'act', 'time', 'qacc', 'qacc_warmstart', 'sensordata')


def start(source):
    states = testing.states(source, SIZE, 14)
    return {key: np.asarray([getattr(state, key) for state in states], np.float32) for key in ('qpos', 'qvel', 'ctrl')}


def run(source, values, *, fused, group=1):
    with ns.envs_per_partition(group):
        sim = Sim(source, SIZE, device='trn')
        sim.write(**values)
        if fused:
            with plan.fused():
                sim.step(STEPS)
        else:
            sim.step(STEPS)
    return launcher.last_run(), sim.read(*FIELDS)


@pytest.mark.parametrize('group', [1, 2])
def test_quadruped_fused_matches_segments(group):
    source = testing.model('quadruped')
    values = start(source)
    record, expected = run(source, values, fused=False)
    assert record.get('path') != 'step'
    record, got = run(source, values, fused=True, group=group)
    assert record['path'] == 'step' and record['fallback_reason'] is None
    assert {launch['kernel'] for step in record['steps'] for launch in step['launches']} == {'fused_step'}
    for name in FIELDS:
        assert np.isfinite(got[name]).all(), name
        assert got[name].tobytes() == expected[name].tobytes(), name
