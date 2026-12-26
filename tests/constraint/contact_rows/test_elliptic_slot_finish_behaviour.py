"""Rebuild contact rows and solver inputs across a pyramid/ellipse/pyramid round trip."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.contact_rows.elliptic_slot_finish.reference import elliptic_slot_finish
from tests.constraint.contact_rows.test_elliptic_slot_finish import _model
from tests.support.contact.contact_import_env import _prepare


def _match(mjm, source, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    reference = mjref.contacts(mjm, source)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, reference)]
    fields = ('geom', 'dim', 'dist', 'pos', 'frame', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
    actual = {'contact_' + name: getattr(data, 'contact_' + name) for name in fields}
    match = metrics.match_contacts(mjm, [reference], actual, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(data.dtype).name, data.dtype, params=True, pointwise=True, replay=replay)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    assert len(match.slot_to_mj[0]) == source.ncon == data.ncon[0]
    return match.slot_to_mj[0]


def _check_intervals(source, result, mapping, address, ids):
    active = np.flatnonzero(result.efc_active[0])
    assert active.size == source.nefc
    np.testing.assert_array_equal(result.efc_type[0, active], source.efc_type)
    for slot, record in mapping.items():
        expected = np.flatnonzero(source.efc_id == record)
        assert expected[0] == source.contact[record].efc_address == address[0, slot]
        np.testing.assert_array_equal(ids[0, expected], slot)
        rows = active[result.efc_id[0, active] == slot]
        np.testing.assert_array_equal(rows, expected, err_msg='wrong contact interval')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dims', [(3, 4, 6, 6), (4, 4, 4, 4), (6, 6, 6, 6)])
def test_cone_round_trip(monkeypatch, dtype, dims):
    pyramid, ellipse = _model(dtype), _model(dtype)
    pyramid.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    previous_width = None
    for mjm in (pyramid, ellipse, pyramid):
        mjm.pair_dim[:] = dims
        mjm, source, model, data = _prepare(monkeypatch, mjm, dtype)
        source.qpos[2::7] = np.array([.239, .243, .247, .251], dtype=dtype)
        source.qvel[:] = np.linspace(-.63, .92, model.nv).astype(dtype)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == 4
        layout = make_constraint_layout(model)
        data.efc_id[0], data.efc_type[0] = layout.efc_id, layout.efc_type
        data.cdof[0], data.subtree_com[0], data.qvel[0] = source.cdof, source.subtree_com, source.qvel
        data, address, ids = contact_import_env(model, data, source)
        mapping = _match(mjm, source, data)
        np.testing.assert_array_equal(layout.contact_efc_address, address[0])
        if mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
            writer, finish = constraint_contact_pyramidal, constraint_assemble.finish
        else:
            writer, finish = constraint_contact_elliptic, elliptic_slot_finish
        result = finish(model, writer.run(model, data))
        assert result.efc_J.dtype == result.efc_D.dtype == result.efc_aref.dtype == dtype
        _check_intervals(source, result, mapping, address, ids)
        active = result.efc_active[0]
        testing.assert_fields({'efc_J': result.efc_J[0, active]}, {'efc_J': source.efc_J.reshape(-1, model.nv)},
                              writer.BINDING.segment, dtype=dtype)
        names = ('efc_D', 'efc_aref')
        testing.assert_fields({name: getattr(result, name)[0, active] for name in names},
                              {name: getattr(source, name) for name in names}, 'constraint_assemble', dtype=dtype)

        width = source.contact[1].efc_address
        if previous_width is not None:
            assert previous_width != width
            stale = result.efc_id.copy()
            stale[0, :previous_width] = result.efc_id[0, 0]
            stale[0, previous_width:source.contact[2].efc_address] = result.efc_id[0, width]
            with pytest.raises(AssertionError, match='wrong contact interval'):
                _check_intervals(source, result.replace(efc_id=stale), mapping, address, ids)
        previous_width = width
