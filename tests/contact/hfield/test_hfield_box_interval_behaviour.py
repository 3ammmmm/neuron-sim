"""One shared contact slot must retain the deepest whole height-field record."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from tests.contact.hfield.test_hfield_box_interval_behaviour_2 import _scene
from tests.contact.hfield.test_hfield_box_interval import _state


def _candidates(model, layout, tables, state, dtype):
    xpos = state.geom_xpos.astype(dtype)[None]
    xmat = state.geom_xmat.astype(dtype).reshape(1, -1, 3, 3)
    fields = {name: np.full((1, layout.ncand, *tail), np.nan, dtype) for name, tail in
              [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
    for pair, (ground, solid) in enumerate(layout.pair_geom):
        terrain = tables.hfields[model.geom_dataid[ground]]
        hull = tables.hulls[tables.geom_convex[solid]]
        if solid == model.geom('mesh').id:
            fields = pair_slots(layout, pair, terrain, hull, xpos, xmat, **fields)
        else:
            fields = write_interval(layout, pair, terrain, hull, xpos[:, ground], xmat[:, ground],
                                    xpos[:, solid], xmat[:, solid], **fields)
    return fields


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('winner,box_z,mesh_z', [('box', .27, .41), ('mesh', .35, .27)])
def test_shared_slot(dtype, winner, box_z, mesh_z, monkeypatch):
    from tests.support.mujoco_reference import metrics

    model, base, tables = _scene(dtype)
    np.testing.assert_array_equal(base.pair_dim, 3)
    layout = replace(base, contact_dim=base.contact_dim[:1])
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    params = contact_params.make_contact_params(put_model(model).cast(dtype))
    quat = np.array([.94, .19, -.23, .11])
    quat /= np.linalg.norm(quat)
    state = _state(model, [0., .48, box_z, *quat, .24, .48, mesh_z, *quat], dtype)
    fields = _candidates(model, layout, tables, state, dtype)
    result = assemble(layout, params, **fields, pair_hit=np.ones((1, layout.npair), bool))

    mujoco.mj_collision(model, state)
    records = metrics.mjref.contacts(model, state)
    active = np.flatnonzero(records['active'])
    ground = model.geom('ground').id
    assert set(map(tuple, records['geom'][active])) == {(ground, model.geom(name).id) for name in ('box', 'mesh')}
    np.testing.assert_array_equal(result['ncon'], [1])
    np.testing.assert_array_equal(result['contact_overflow'], [len(active) - 1])
    depth = records['dist'][active]
    best = np.argmin(depth)
    choices = active[[best]]
    if dtype == np.float32:
        choices = active[depth <= depth[best] + 16 * np.finfo(dtype).eps * abs(depth[best])]
    assert np.all(records['geom'][choices, 1] == model.geom(winner).id)

    tolerances = metrics.Tolerances.load()
    failures = []
    for index in choices:
        reference = {name: values[index:index + 1] for name, values in records.items()}
        match = metrics.match_contacts(model, [reference], result, 'contact_assemble', tolerances,
                                       np.dtype(dtype).name, dtype, pointwise=True)
        errors = [report.line() for report in match.results if not report.ok]
        if not errors and match.slot_to_mj == [{0: 0}]:
            return
        failures.append((index, errors, match.slot_to_mj))
    pytest.fail(f'No retained record matches C: {failures}')
