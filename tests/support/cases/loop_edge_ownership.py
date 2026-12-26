"""Discrete ownership reference for the two pinned bars, independent of the solver."""

from collections import Counter

import numpy as np

ENDPOINTS = ((0, 1), (0, 2), (1, 2), (2, 1))


def expected_ids(paths):
    """IDs are canonical edge numbers, not slots in a reordered exchange."""
    result = []
    for forward, reverse in paths:
        live = {0, 1}
        if forward:
            live.add(2)
        if reverse:
            live.add(3)
        result.append(live)
    return result


def check_table(paths, order, body_id, valid):
    assert sorted(order) == list(range(len(ENDPOINTS))), f'invalid edge permutation {order}'
    np.testing.assert_array_equal(body_id, [ENDPOINTS[edge] for edge in order])
    expected = expected_ids(paths)
    assert valid.shape == (len(expected), len(order)) and valid.dtype == np.bool_
    for env, live in enumerate(expected):
        actual = {order[slot] for slot in np.flatnonzero(valid[env])}
        assert actual == live, f'env={env} missing={live - actual} unexpected={actual - live}'


def check_rounds(paths, layer, rounds, iterations):
    """Each sweep contains (stable ID, directed endpoints, environment mask) visits."""
    expected = expected_ids(paths)
    count = 0
    for count, visits in enumerate(rounds, start=1):
        where = f'{layer} round={count}'
        seen = [Counter() for _ in expected]
        for edge, ends, active in visits:
            assert 0 <= edge < len(ENDPOINTS) and tuple(ends) == ENDPOINTS[edge], (
                f'{where} edge={edge} endpoints={ends}'
            )
            assert active.shape == (len(expected),) and active.dtype == np.bool_, where
            for env in np.flatnonzero(active):
                seen[env][edge] += 1
        for env, (actual, live) in enumerate(zip(seen, expected, strict=True)):
            duplicate = {edge for edge, times in actual.items() if times > 1}
            assert actual == Counter(live), (
                f'{where} env={env} missing={live - actual.keys()} '
                f'unexpected={actual.keys() - live} duplicate={duplicate}'
            )
    assert count == iterations, f'{layer} rounds={count} expected={iterations}'
