"""Measured full steps."""

import json

import numpy as np
import pytest

from tests.support.cases import limits_sequence as case
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


def check_report(directory, level):
    report = json.loads((directory / f'limits_l{level}.json').read_text())
    assert report['level'] == level and report['nenv'] == case.NENV and report['source'] == case.SOURCE
    assert min(report['warmup_allocations'].values()) > 0
    assert len(report['frames']) == 4
    initial = case.initial()
    initial.update(time=np.zeros(case.NENV, np.float32), qacc_warmstart=np.zeros_like(initial['qvel']))
    previous = {name: gate.digest(value) for name, value in initial.items()}
    for index, sample in enumerate(report['frames']):
        gate.check_step(sample, case.NENV, case.REQUIRED)
        route = [step['segment'] for step in sample['plan']['steps']]
        assert tuple(name for name in route if name in case.REQUIRED) == case.REQUIRED
        assert sample['entry'] == previous | {'qfrc_applied': gate.digest(case.drive(index))}
        assert sample['outputs'].keys() == set(case.OUTPUTS)
        previous = {name: sample['outputs'][name] for name in case.STATE}
        for key, dtype in (('active', bool), ('forces', np.float32)):
            field = 'efc_active' if key == 'active' else 'efc_force'
            assert gate.digest(np.asarray(sample[key], dtype)) == sample['outputs'][field]
        ratios = sample['max_ratios']
        for key, ratio in ratios.items():
            assert np.isfinite(ratio) and 0 <= ratio <= 1, (index, key, ratio)
        for segment, fields in [('constraint_assemble', case.ROWS), ('solve', case.SOLVE),
                                ('integrate_euler', case.STATE), ('step', ('qpos', 'qvel', 'time')),
                                ('forward', (*case.SOLVE, 'qacc_warmstart')), ('tendon', ('ten_length', 'ten_J')),
                                ('velocity', ('ten_velocity',))]:
            assert all(f'{segment}:{field}' in ratios for field in fields)
    return report


@pytest.mark.parametrize('segment,field', [('step', 'qpos'), ('forward', 'qacc_warmstart'),
                                           ('forward', 'qfrc_constraint')])
def test_reject_trajectory_error(segment, field):
    row = 'qacc' if field == 'qacc_warmstart' else field
    floor, tolerance = case.tolerances().lookup(segment, row, 'float32')
    with pytest.raises(AssertionError, match=f'{segment}:{field}'):
        case.compare({}, segment, field, np.float32(2 * floor * tolerance), 0.0)
