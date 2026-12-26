"""The cluster, frame and momentum operators called on their own with one non-finite row.

Each runs a batched decomposition (svd, eigh, pinv or a Cholesky) over every row. One row whose positions
are NaN, Inf or so large that its matrices overflow used to make the whole call raise LinAlgError. Now that
row is decomposed as an empty fit: it gets no correction and keeps its own non-finite values, and every
other row matches the same operator called on that row alone.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.pbd.shape.pbd_cluster_damping.reference import pbd_cluster_damping
from neuron_sim.pbd.shape.pbd_cluster_joint.reference import pbd_cluster_joint
from neuron_sim.pbd.shape.pbd_cluster_targets.reference import pbd_cluster_targets
from neuron_sim.pbd.shape.pbd_frame_alignment.reference import pbd_frame_alignment
from neuron_sim.pbd.shape.pbd_inertia_shape.reference import pbd_inertia_shape
from neuron_sim.pbd.shape.pbd_momentum_restore.reference import pbd_momentum_restore
from neuron_sim.pbd.shape.pbd_region_twist.reference import pbd_region_twist
from tests.pbd.shape import test_pbd_cluster_damping as cluster_damping
from tests.pbd.shape import test_pbd_cluster_joint as cluster_joint
from tests.pbd.shape import test_pbd_cluster_targets as cluster_targets
from tests.pbd.shape import test_pbd_frame_alignment as frame_alignment
from tests.pbd.shape import test_pbd_inertia_shape as inertia_shape
from tests.pbd.shape import test_pbd_momentum_restore as momentum_restore
from tests.pbd.shape import test_pbd_region_twist as region_twist

BAD, GOOD = 0, 1
DTYPE = np.float64

# operator -> (function, two-row case, inputs shared by every row)
OPERATORS = {
    'pbd_momentum_restore': (pbd_momentum_restore, lambda: momentum_restore._reference_snapshot(DTYPE, 2), ()),
    'pbd_region_twist': (pbd_region_twist, lambda: dict(region_twist._reference_case(DTYPE, 2), iterations=2),
                         ('membership',)),
    'pbd_cluster_targets': (pbd_cluster_targets, lambda: cluster_targets._reference_case(DTYPE, 2), ()),
    'pbd_cluster_damping': (pbd_cluster_damping, lambda: cluster_damping._inputs(DTYPE, 2), ('membership',)),
    'pbd_cluster_joint': (pbd_cluster_joint, lambda: cluster_joint._reference_case(DTYPE, 2), ('membership',)),
    'pbd_inertia_shape': (pbd_inertia_shape, lambda: inertia_shape.case(DTYPE, 2), ('membership',)),
    'pbd_frame_alignment': (pbd_frame_alignment, lambda: frame_alignment._reference_case(DTYPE, 2), ('nodes',)),
}


def _row(data, shared, row):
    """The inputs of environment ``row`` alone."""
    return {name: value[row:row + 1] if isinstance(value, np.ndarray) and value.ndim and name not in shared
            else value for name, value in data.items()}


def _poisoned(data, poison):
    """``data`` with row BAD poisoned: a NaN or an Inf on node 1, or (a finite ``poison``) every position
    scaled by it, so large that the row's matrices overflow."""
    position = data['position'].copy()
    if np.isfinite(poison):
        position[BAD] *= poison
    else:
        position[BAD, 1] = poison
    return dict(data, position=position)


@pytest.mark.parametrize('poison', [np.nan, np.inf, 1e200])
@pytest.mark.parametrize('name', sorted(OPERATORS))
def test_one_non_finite_row_does_not_stop_the_batch(name, poison):
    function, build, shared = OPERATORS[name]
    data = _poisoned(build(), poison)
    result = function(**data)
    alone = function(**_row(data, shared, GOOD))
    for field, value, expected in zip(result._fields, result, alone, strict=True):
        value, expected = np.asarray(value), np.asarray(expected)
        if value.dtype.kind == 'f':
            assert_allclose(value[GOOD:GOOD + 1], expected, rtol=1e-12, atol=1e-12, err_msg=field)
        else:
            assert_array_equal(value[GOOD:GOOD + 1], expected, err_msg=field)


@pytest.mark.parametrize('poison', [np.nan, 1e200])
def test_momentum_restore_leaves_a_non_finite_row_uncorrected(poison):
    data = _poisoned(momentum_restore._reference_snapshot(DTYPE, 2), poison)
    result = pbd_momentum_restore(**data)
    assert result.rank[BAD] == 0
    assert_array_equal(result.correction[BAD], 0)
    assert_array_equal(result.velocity[BAD], data['velocity'][BAD])
    assert result.rank[GOOD] > 0


def test_region_twist_clears_the_history_of_a_non_finite_row():
    data = dict(region_twist._reference_case(DTYPE, 2), iterations=2)
    position = data['position'].copy()
    position[BAD, 1] = np.nan
    data['position'] = position
    result = pbd_region_twist(**data)
    assert not result.history_valid[BAD]
    assert result.angle[BAD] == 0
    assert_array_equal(result.gradient[BAD], 0)
    assert np.isnan(result.position[BAD, 1]).all()
