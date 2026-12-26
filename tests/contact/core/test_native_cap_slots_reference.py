"""Check the native cap in its uncompacted candidate interval."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import DisableBit
from tests.runtime.test_cylinder_cap_mode_cardinality import XML
from tests.contact.core.test_narrowphase_sdf_reference import _cap_points

SEGMENT = 'narrowphase_cylinder_cylinder'
FIELDS = ('dist', 'pos', 'frame')


def _scene(dtype):
    spec = mujoco.MjSpec.from_string(XML)
    spec.pairs[0].name = 'cap'
    for name, kind, pos in [('floor', mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, -5]),
                            ('far', mujoco.mjtGeom.mjGEOM_CYLINDER, [5, 0, 0])]:
        spec.worldbody.add_geom(name=name, type=kind, size=[.2, .3, .1], pos=pos)
        spec.add_pair(geomname1=name, geomname2='tip')
    mjm = spec.compile()
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    cylinders = mjm.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    mjm.geom_rbound[cylinders] = np.linalg.norm(mjm.geom_size[cylinders, :2], axis=1)
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    return mjm


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 2])
def test_native_cap_slots(monkeypatch, dtype, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dtype)
    model = loader.put_model(mjm).cast(dtype)
    assert not model.opt.disableflags & (DisableBit.NATIVECCD | DisableBit.MULTICCD)
    layout = make_contact_layout(model)
    geom = (mjm.geom('base').id, mjm.geom('tip').id)
    (pair, start, width), = layout.candidates[(*sorted(geom), mjm.pair('cap').dim.item())]
    stop = start + width
    assert width == 4 and 0 < start < stop < layout.ncand
    slots = slice(start, stop)
    margin = make_contact_params(model).includemargin[slots]

    data = loader.make_data(model, nenv, dtype)
    data.pair_hit[:] = False
    data.pair_hit[:, pair] = True
    references = []
    for env, height in enumerate((.55, 1.)[:nenv]):
        state = mujoco.MjData(mjm)
        state.qpos[2] = dtype(height)
        mujoco.mj_kinematics(mjm, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        want = mjref.contacts(mjm, state)
        assert state.ncon == (4 if env == 0 else 0)
        assert np.all(want['geom'] == geom) and want['active'].all()
        references.append(want)

    before = {}
    for name in FIELDS:
        field = getattr(data, 'cand_' + name)
        field[:] = -1 - np.arange(field.size).reshape(field.shape)
        field[:, stop:] = CONTACT_INACTIVE_DIST if name == 'dist' else 0
        before[name] = field.copy()

    result = run_segment(model, data, SEGMENT, device='reference')
    outside = np.r_[0:start, stop:layout.ncand]
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(result, 'cand_' + name)[:, outside], before[name][:, outside])

    for env, want in enumerate(references):
        got = {name: getattr(result, 'cand_' + name)[env, slots] for name in FIELDS}
        valid = got['dist'] < margin
        testing.assert_fields(dict(cand_valid=valid), dict(cand_valid=np.arange(width) < len(want['dist'])),
                              SEGMENT, dtype=dtype)
        if not valid.any():
            continue
        got.update(geom=np.tile(layout.pair_geom[pair], (width, 1)), includemargin=margin)
        if dtype == np.float32:
            want['pos'] = _cap_points(want['pos'], got['pos'], mjm.geom_size[geom[0], 0])
        pairs, excused, problems = metrics.boundary_align(mjm, want, got, np.dtype(dtype).name)
        assert len(pairs) == width and not excused and not problems
        reference, actual = np.array(pairs).T
        want['frame'] = want['frame'].reshape(width, 3, 3)
        testing.assert_fields({'cand_' + name: got[name][actual] for name in FIELDS},
                              {'cand_' + name: want[name][reference] for name in FIELDS}, SEGMENT, dtype=dtype)
