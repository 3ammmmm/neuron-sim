"""Check placement by enumerating requested identities, never physical padding."""

from collections import Counter
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from neuron_sim.runtime.shard.shard_assignment import Shard, assign_shards


@pytest.mark.parametrize('nenv', [0, 1, 7, 127, 128, 129, 255, 256, 257, 1025])
@pytest.mark.parametrize(('cores', 'widths'), [
    ((17,), (128,)),
    ((95, 4, 11), (128, 1, 32)),
    ((9, 6), (3, 11, 7)),
    (tuple(range(100, 400, 2)), (1,)),
])
def test_coverage(nenv, cores, widths):
    plan = assign_shards(nenv, cores, widths)
    assert plan == assign_shards(nenv, cores, widths)
    assert plan == assign_shards(nenv, set(cores), reversed(widths))
    assert len(plan) == (nenv + max(widths) - 1) // max(widths)
    seen = []
    for ordinal, shard in enumerate(plan):
        assert shard.core_id in cores
        assert shard.core_id == sorted(cores)[ordinal % len(cores)]
        assert shard.batch_width in widths
        assert 0 < len(shard.env_ids) <= shard.batch_width
        assert all(size < len(shard.env_ids) for size in widths if size < shard.batch_width)
        seen.extend(shard.env_ids)
    assert Counter(seen) == Counter(range(nenv))
    assert seen == list(range(nenv))


def test_single_row_tail():
    assert assign_shards(129, [81, 7, 20], [128]) == (
        Shard(7, 128, tuple(range(128))), Shard(20, 128, (128,)),
    )


def test_sparse_request_and_core_reuse():
    ids = np.array([128, 3, 98, 0, 76, 15, 9, 8], dtype=np.int32)
    plan = assign_shards(np.int64(129), np.array([33, 2]), {3, 1, 2}, env_ids=ids)
    assert ids.tolist() == [128, 3, 98, 0, 76, 15, 9, 8]
    ids[:] = 0
    assert plan == (Shard(2, 3, (128, 3, 98)), Shard(33, 3, (0, 76, 15)), Shard(2, 2, (9, 8)))
    with pytest.raises(FrozenInstanceError):
        plan[0].core_id = 0


def test_empty_request_needs_no_resources():
    assert assign_shards(0, [], []) == ()
    assert assign_shards(129, [], [], env_ids=[]) == ()


@pytest.mark.parametrize(('nenv', 'cores', 'widths', 'error'), [
    (-1, [1], [1], ValueError),
    (True, [1], [1], TypeError),
    (1.5, [1], [1], TypeError),
    (1, [], [128], ValueError),
    (1, [0], [], ValueError),
    (1, [0, -1], [128], ValueError),
    (1, [2, 2], [128], ValueError),
    (1, [False], [128], TypeError),
    (1, [2.0], [128], TypeError),
    (1, [0], [0, 128], ValueError),
    (1, [0], [-1], ValueError),
    (1, [0], [128, 128], ValueError),
    (1, [0], [np.bool_(True)], TypeError),
    (1, [0], [128.0], TypeError),
    (0, [-1], [], ValueError),
    (0, [], [0], ValueError),
])
def test_invalid_configuration(nenv, cores, widths, error):
    with pytest.raises(error):
        assign_shards(nenv, cores, widths)


@pytest.mark.parametrize(('ids', 'error'), [
    ([0, 2, 0], ValueError),
    ([-1], ValueError),
    ([3], IndexError),
    ([False, 2], TypeError),
    ([1.0], TypeError),
    ({1, 2}, TypeError),
    (np.empty((0, 1), dtype=int), TypeError),
    ('12', TypeError),
])
def test_invalid_selection(ids, error):
    with pytest.raises(error):
        assign_shards(3, [0], [1], env_ids=ids)
