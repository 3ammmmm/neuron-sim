"""Detection at a positive margin survives rounding of the candidate distance."""

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as segment
from tests.contact.convex_ccd.test_convex_separated_margin import DIAGONAL, MARGIN, OUTSIDE, _inputs, _scene

BOUNDARY = [(131070 / 2**22, lateral / 2**22) for lateral in (724, 725)]


def _check(result, env, ref, dtype, tied=False):
    slots = np.flatnonzero(result.contact_cand[env] >= 0)
    assert result.ncon[env] == slots.size == ref.ncon
    expected_ids = np.full(result.contact_cand.shape[1], -1)
    expected_ids[:ref.ncon] = np.arange(ref.ncon)
    np.testing.assert_array_equal(result.contact_cand[env], expected_ids)
    np.testing.assert_array_equal(result.contact_geom[env, slots], ref.contact.geom)
    if not ref.ncon:
        return
    expected = dict(contact_dist=ref.contact.dist, contact_pos=ref.contact.pos.copy(),
                    contact_frame=ref.contact.frame.reshape(-1, 3, 3))
    if tied and dtype == np.float32:
        # Either endpoint of the parallel edges yields the same distance and frame.
        reflected = expected['contact_pos'] * [1, 1, -1]
        observed = result.contact_pos[env, slots]
        if np.linalg.norm(observed - reflected) < np.linalg.norm(observed - expected['contact_pos']):
            expected['contact_pos'] = reflected
    for prefix in ('cand', 'contact'):
        indices = result.contact_cand[env, slots] if prefix == 'cand' else slots
        actual = {name: getattr(result, name.replace('contact', prefix))[env, indices] for name in expected}
        assert_fields(actual, expected, 'narrowphase_box_mesh', 'convex', dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reverse', [False, True])
def test_boundary_batch(dtype, reverse):
    gaps = BOUNDARY[::-1] if reverse else BOUNDARY
    model, data, refs = _inputs(_scene(), gaps, dtype)
    result = segment.run(model, data)
    np.testing.assert_array_equal([ref.ncon for ref in refs], [0, 1] if reverse else [1, 0])
    if dtype == np.float32:
        np.testing.assert_array_equal(result.cand_dist[:, 0], [MARGIN, MARGIN])
    for env, ref in enumerate(refs):
        _check(result, env, ref, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('tied', [False, True])
def test_clear_margin(dtype, tied):
    model, data, refs = _inputs(_scene(tied=tied), [DIAGONAL, OUTSIDE], dtype, tied=tied)
    result = segment.run(model, data)
    assert [ref.ncon for ref in refs] == [1, 0]
    for env, ref in enumerate(refs):
        _check(result, env, ref, dtype, tied)


def test_optional_validity():
    model, data, _ = _inputs(_scene(), [*BOUNDARY, DIAGONAL], np.float32)
    candidates, validity = segment.candidates_with_validity(model, data)
    ordinary = _contact_compact.compact(model, candidates)
    np.testing.assert_array_equal(ordinary.ncon, [0, 0, 1])
    np.testing.assert_array_equal(_contact_compact.compact(model, candidates, validity=validity).ncon, [1, 0, 1])
    masked = candidates.replace(pair_hit=np.zeros_like(candidates.pair_hit))
    np.testing.assert_array_equal(_contact_compact.compact(model, masked, validity=validity).ncon, [0, 0, 0])
