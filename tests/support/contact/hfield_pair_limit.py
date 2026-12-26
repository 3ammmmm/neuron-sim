"""Check a height-field kernel above the 50-contact pair limit against its reference before the limit.

Shared by the simulator and chip tests of the height-field capsule and height-field convex kernels. Equal
depths in float32 may be ordered either way, so the kept set must be one that MuJoCo's deepest-then-farthest
traversal can choose, and each kept record must match its prism.
"""

from unittest.mock import patch

import mujoco
import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.contact.hfield import test_hfield_capsule_retained_origin as origin

CAND = ('cand_dist', 'cand_pos', 'cand_frame')


def unlimited(numpy_ref, model, data):
    """The candidates of reference module numpy_ref with every touching prism kept, before the 50-contact selection.

    numpy_ref looks _filter up at call time, so replacing it on the module skips the selection.
    """
    with patch.object(numpy_ref, '_filter', lambda valid, dist, pos: None):
        return numpy_ref.candidates(model, data)


def check_limited(numpy_ref, segment, interval, model, data, got):
    """Compare a single-pair scene above the pair limit prism by prism, and the compacted contacts with the
    kept slots; return the number of environments that the limit cut.

    numpy_ref is the reference module, segment the kernel's segment name, interval the pair's (start, width) in the
    candidate table and got the kernel's written fields keyed by name.
    """
    from tests.support import kernel_contract_checks as _testing

    start, width = interval
    raw = unlimited(numpy_ref, model, data)
    expected = numpy_ref.run(model, data)
    names = ('flags', 'overflow_count')
    _testing.assert_kernel_fields(segment, '*', {name: got[name] for name in names},
                                  {name: getattr(expected, name) for name in names})
    limited = 0
    for env in range(data.nenv):
        dist = raw.cand_dist[env, start:start + width]
        active = np.flatnonzero(dist < CONTACT_INACTIVE_DIST)
        kept = np.flatnonzero(got['cand_dist'][env, start:start + width] < CONTACT_INACTIVE_DIST)
        assert len(kept) == min(len(active), mujoco.mjMAXCONPAIR), env
        limited += len(active) > mujoco.mjMAXCONPAIR
        records = {int(slot): {'contact_pos': raw.cand_pos[env, start + slot], 'contact_dist': dist[slot]}
                   for slot in active}
        assert origin._legal_selection(records, kept, np.float32), f'environment {env}: illegal prism set'
        slots = start + kept
        _testing.assert_kernel_fields(segment, '*', {name: got[name][env, slots] for name in CAND},
                                      {name: getattr(raw, name)[env, slots] for name in CAND})
        sources = np.asarray(got['contact_cand'][env])
        assert np.asarray(got['ncon'][env]).item() == len(kept) == np.count_nonzero(sources >= 0), env
        np.testing.assert_array_equal(np.sort(sources[sources >= 0]), slots)
    return limited
