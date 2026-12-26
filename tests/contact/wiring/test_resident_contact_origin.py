"""resident_contact_origin as a query on a stepped box stack, against the candidate table of the contact layout."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.contact.core.test_resident_contact_origin import check
from tests.contact.wiring.test_contact_without_force_rows import stack


def test_resident_contact_origin_needs_a_kernel_device():
    with pytest.raises(ops.DeviceUnavailable):
        stack('reference').query('resident_contact_origin')


@pytest.mark.simulator
def test_resident_contact_origin_query():
    sim = stack('sim')
    actual = sim.query('resident_contact_origin')
    data = sim.read('ncon', 'contact_cand', 'contact_geom')
    layout = make_contact_layout(sim._model)
    codes = data['contact_cand']
    ncon = data['ncon'].reshape(len(codes))
    valid = (codes >= 0) & (codes < layout.ncand)
    valid &= ((valid.sum(1) <= ncon) & (ncon <= layout.ncon_max))[:, None]
    assert np.any(valid)
    pair = np.full(codes.shape, -1, np.int32)
    local = np.full(codes.shape, -1, np.int32)
    for entries in layout.candidates.values():
        for index, start, width in entries:
            inside = valid & (codes >= start) & (codes < start + width)
            pair[inside] = index
            local[inside] = codes[inside] - start
    expected = dict(origin_geom=np.where(valid[..., None], data['contact_geom'], -1).astype(np.int32),
                    origin_pair=pair, origin_local=local, origin_cand=np.where(valid, codes, -1).astype(np.int32),
                    origin_valid=valid.astype(np.int32), origin_count=valid.sum(1, dtype=np.int32))
    check(actual, expected)


@pytest.mark.simulator
def test_resident_contact_origin_names_source_geoms():
    """On a Sim with decomposed meshes origin_geom holds MJCF geom ids: the groove (0) and the ball (1)."""
    pytest.importorskip('scipy')
    import neuron_sim as ns
    from neuron_sim.contact.wiring import _state, nonconvex_mesh
    from neuron_sim.sim import Sim
    from tests.contact.core.test_nonconvex_mesh import PROBES, scene

    nenv = 4
    sim = Sim(scene('groove'), nenv, 'sim', options=(ns.contact.Options(nonconvex=True),))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = PROBES[:nenv]
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)
    sim.step()
    actual = sim.query('resident_contact_origin')
    valid = actual['origin_valid'].astype(bool)
    assert valid.any()
    stored = _state.raw(sim, 'contact_geom')['contact_geom']
    # the layout's piece ids, mapped to their source geoms
    assert (stored[valid] == 3).any(axis=1).all()
    np.testing.assert_array_equal(actual['origin_geom'][valid],
                                  nonconvex_mesh.source_geoms(sim._model, stored)[valid].astype(np.int32))
    assert {tuple(pair) for pair in np.sort(actual['origin_geom'][valid], axis=1)} == {(0, 1)}
    np.testing.assert_array_equal(actual['origin_geom'][~valid], -1)
    assert actual['origin_geom'].dtype == np.int32
