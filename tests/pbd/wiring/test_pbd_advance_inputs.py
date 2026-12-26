"""The values of Options.advance_inputs are checked at attach: a bad value is refused with the advance, the
input and the value, instead of failing the first step for the whole batch or being truncated."""

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from tests.pbd.wiring.test_pbd_axial_creep import rows
from tests.pbd.wiring.test_pbd_colored_step import INPUTS as COLORED
from tests.pbd.wiring.test_pbd_colored_step import RIGID, advanced, rigid
from tests.pbd.wiring.test_pbd_dynamic_coloring import OUTPUTS as COLORING_OUTPUTS
from tests.pbd.wiring.test_pbd_dynamic_topology import EDGES as RUNTIME_EDGES
from tests.pbd.wiring.test_pbd_dynamic_topology import HISTORY as RUNTIME_HISTORY
from tests.pbd.wiring.test_pbd_dynamic_topology import RUNTIME, runtime
from tests.pbd.wiring.test_pbd_mixed_step import BEND
from tests.pbd.wiring.test_pbd_mixed_step import INPUTS as MIXED_INPUTS
from tests.pbd.wiring.test_pbd_multirate import CARRIED as RATES
from tests.pbd.wiring.test_pbd_multirate import EDGES, edges
from tests.pbd.wiring.test_pbd_multirate import INPUTS as MULTIRATE
from tests.pbd.wiring.test_pbd_region_iterations import CARRIED as REGIONS
from tests.pbd.wiring.test_pbd_region_iterations import COMPLIANT, compliant
from tests.pbd.wiring.test_pbd_region_iterations import INPUTS as REGION_INPUTS

SOLVED = dict(color_solved=rows([0, 0, 0], bool))


def refused(match):
    return pytest.raises(OptionsError, match=match)


@pytest.mark.parametrize('change, match', [
    (dict(iterations=2.5), "advance 'pbd_colored_step' input iterations must be an integer of at least 0, got 2.5"),
    (dict(iterations=-1), 'input iterations must be an integer of at least 0, got -1'),
    (dict(iterations=True), 'input iterations must be an integer of at least 0, got True'),
    (dict(colors=np.array([0, 1])), r'input colors must be integer colors, .* of shape \(3,\), got'),
    (dict(colors=np.array([0., 1., 2.])), 'input colors must be integer colors'),
    (dict(colors=np.array([0, -1, 2])), 'input colors must be nonnegative'),
])
def test_colored_step_inputs(change, match):
    with refused(match):
        advanced(RIGID, rigid(), 'pbd_colored_step', dict(COLORED, **change), carried=SOLVED)


@pytest.mark.parametrize('change, match', [
    (dict(batch_count=0), 'input batch_count must be an integer of at least 1, got 0'),
    (dict(batch_count=2.), 'input batch_count must be an integer of at least 1, got 2.0'),
    (dict(workload=np.array([1., 2., 3.])), 'input workload must be integer work'),
    (dict(workload=np.array([1, 2])), r'input workload must be .* of shape \(3,\) or \(2, 3\)'),
])
def test_color_balance_inputs(change, match):
    carried = dict(SOLVED, color_executions=rows([0, 0, 0], np.int64))
    balance = dict(COLORED, workload=np.array([3, 1, 2]), batch_count=2)
    with refused(match):
        advanced(RIGID, rigid(), 'pbd_color_balance', dict(balance, **change), carried=carried)


@pytest.mark.parametrize('budget', [2.5, -1, '2', None])
def test_dynamic_coloring_budget(budget):
    with refused('input color_budget must be an integer of at least 0'):
        advanced(RUNTIME, runtime(), 'pbd_dynamic_coloring', dict(color_budget=budget),
                 carried=dict(RUNTIME_EDGES, **RUNTIME_HISTORY, **COLORING_OUTPUTS))


@pytest.mark.parametrize('change, match', [
    (dict(volume_endpoints=np.array([[0, 1, 2]])), r'input volume_endpoints must be integer node slots of shape '
                                                   r'\(1, 4\)'),
    (dict(volume_endpoints=np.array([[0, 1, 2, 99]])), r'input volume_endpoints must be node slots in \[0, '),
    (dict(rest_volume=rows([.25, .5])), r'input rest_volume must be real numbers of shape \(2, 1\)'),
    (dict(strength=rows([np.inf])), 'input strength must be finite in float64 on its valid rows .*active volume'),
    (dict(volume_valid=rows([.5])), 'input volume_valid must be a validity mask'),
])
def test_mixed_step_inputs(change, match):
    with refused(match):
        advanced(BEND, rigid('distance', 'angle'), 'pbd_mixed_step', dict(MIXED_INPUTS, **change))


@pytest.mark.parametrize('change, match', [
    # period=4 used to fail the first step with a bare TypeError; (2.5, 1) was truncated to 2
    (dict(period=4), r'input period must be 2 integer\(s\), one per group \(distance, then volume\), got 4'),
    (dict(period=(2.5, 1)), r'input period must be 2 integer\(s\).*got \(2\.5, 1\)'),
    (dict(phase=(0,)), r'input phase must be 2 integer\(s\)'),
    (dict(phase=(0, 2)), r'input phase must be in \[0, period\) for each group, with period=\(1, 2\)'),
    (dict(volume_compliance=rows([np.nan])), 'input volume_compliance must be finite in float64 on its valid rows'),
    (dict(volume_compliance=rows([-1.])), 'input volume_compliance must be nonnegative on its valid rows'),
    (dict(volume_id=rows([7.])), 'input volume_id must be integer constraint ids'),
])
def test_multirate_inputs(change, match):
    with refused(match):
        advanced(EDGES, edges(), 'pbd_multirate', dict(MULTIRATE, **change), carried=RATES)


def test_multirate_distance_group_alone_takes_one_clock():
    with refused(r'input period must be 1 integer\(s\), one per group \(distance\)'):
        advanced(EDGES, edges(), 'pbd_multirate', dict(iterations=2, period=(1, 2), phase=(0,)), carried=RATES)


@pytest.mark.parametrize('change, match', [
    (dict(region_id=rows([0, 1, 2], np.int64)), r'input region_id must be .* of shape \(2, 2\)'),
    (dict(region_weight=rows([1, np.inf])), 'input region_weight must be finite in float64'),
    (dict(region_weight=np.ones(2)), r'input region_weight must be real numbers of shape \(2, regions\)'),
    (dict(min_rounds=rows([1, -1], np.int64)), 'input min_rounds must be nonnegative'),
    (dict(min_rounds=rows([1, 0, 0], np.int64)), r'input min_rounds must be integer rounds of shape \(2, 2\)'),
    (dict(tolerance=np.nan), 'input tolerance must be finite'),
    (dict(tolerance=(1e-6,)), 'input tolerance must be a finite nonnegative number'),
])
def test_region_iterations_inputs(change, match):
    with refused(match):
        advanced(COMPLIANT, compliant(), 'pbd_region_iterations', dict(REGION_INPUTS, **change), carried=REGIONS)
