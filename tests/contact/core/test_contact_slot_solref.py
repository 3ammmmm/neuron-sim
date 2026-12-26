"""Fixed-slot C contact references, using the uncapped scene."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support.cases.contact_slot_witness import build_witness


def build_solref_witness(dtype):
    """Return (MjModel, Model, forwarded sources, pose-only batch, fixed-slot expectations).

    contact_cand == -1 denotes a hole; only active geom and solref entries are meaningful.
    """
    mjm, _, sources, records = build_witness()
    mjm.geom_priority[1:] = 1
    mjm.geom_solref[1:] = np.array([[.013, .61], [.027, .83], [.049, 1.17]], dtype=dtype)
    mjm.geom_solref[:] = mjm.geom_solref.astype(dtype)
    for source in sources:
        source.qpos[:] = source.qpos.astype(dtype)
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    batch = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.stack([source.geom_xpos for source in sources]).astype(dtype),
        geom_xmat=np.stack([source.geom_xmat.reshape(-1, 3, 3) for source in sources]).astype(dtype))

    shape = (len(sources), len(records[0]))
    want = dict(contact_cand=np.full(shape, -1, np.int32), contact_geom=np.full((*shape, 2), -1, np.int32),
                contact_solref=np.zeros((*shape, 2)))
    for env, (source, candidates) in enumerate(zip(sources, records, strict=True)):
        by_geom = {tuple(sorted(record.geom)): record for record in candidates}
        for contact in source.contact:
            record = by_geom.pop(tuple(sorted(contact.geom)))
            index = (env, record.slot)
            want['contact_cand'][index] = record.candidate
            want['contact_geom'][index] = contact.geom
            want['contact_solref'][index] = contact.solref
    return mjm, model, sources, batch, want


def assert_slots(result, want, dtype):
    active = want['contact_cand'] >= 0
    np.testing.assert_array_equal(result.ncon, active.sum(axis=1))
    np.testing.assert_array_equal(result.contact_cand, want['contact_cand'], err_msg='fixed slots')
    np.testing.assert_array_equal(result.contact_geom[active], want['contact_geom'][active])
    testing.assert_fields({'contact_solref': result.contact_solref[active]},
                          {'contact_solref': want['contact_solref'][active]}, 'contact_assemble', dtype=dtype)


@pytest.fixture(params=[np.float32, np.float64])
def assembled(request):
    _, model, _, batch, want = build_solref_witness(request.param)
    return contact_assemble.run(model, batch), want, request.param


def test_assembled_solref(assembled):
    result, want, dtype = assembled
    active = want['contact_cand'] >= 0
    np.testing.assert_array_equal(active, [[False, True, True], [True, False, True]])
    for values, mask in zip(want['contact_solref'], active, strict=True):
        assert len(np.unique(values[mask], axis=0)) == 2
    assert_slots(result, want, dtype)


def test_reject_dense_slots(assembled):
    result, want, dtype = assembled
    order = np.argsort(result.contact_cand < 0, axis=1, kind='stable')
    dense = result.replace(contact_cand=np.take_along_axis(result.contact_cand, order, axis=1),
                           contact_geom=np.take_along_axis(result.contact_geom, order[..., None], axis=1),
                           contact_solref=np.take_along_axis(result.contact_solref, order[..., None], axis=1))
    with pytest.raises(AssertionError, match='fixed slots'):
        assert_slots(dense, want, dtype)


def test_reject_swapped_solref(assembled):
    result, want, dtype = assembled
    swapped = result.contact_solref.copy()
    for values, active in zip(swapped, result.contact_cand >= 0, strict=True):
        values[active] = values[active][::-1]
    with pytest.raises(AssertionError, match='contact_solref:'):
        assert_slots(result.replace(contact_solref=swapped), want, dtype)
