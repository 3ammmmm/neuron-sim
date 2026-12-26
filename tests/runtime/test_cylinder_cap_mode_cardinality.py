"""Replay the coaxial cap through both model-selected assembly paths."""

import json
from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.fixtures import assert_fields
from tests.contact.core.test_narrowphase_sdf_reference import _cap_points

FIELDS = ('dist', 'pos', 'frame')
XML = '''<mujoco><option><flag multiccd="enable" nativeccd="enable"/></option>
  <custom><numeric name="max_contact_points" data="5"/></custom><worldbody>
  <geom name="base" type="cylinder" size=".2 .3"/>
  <body><freejoint/><geom name="tip" type="cylinder" size=".2 .3"/></body>
  </worldbody><contact><pair geom1="base" geom2="tip"/></contact></mujoco>'''


def _check_set(actual, reference, dtype, native, radius):
    count = len(reference['dist'])
    assert len(actual['dist']) == count, 'active contact count differs from C'
    if not count:
        return
    if native and dtype == np.float32:
        reference = dict(reference, pos=_cap_points(reference['pos'], actual['pos'], radius))
    orders = np.array(list(permutations(range(count))))
    order = orders[np.argmin(((actual['pos'][orders] - reference['pos'])**2).sum(axis=(1, 2)))]
    segment = 'narrowphase_cylinder_cylinder' + ('' if native else '@mpr')
    assert_fields({'contact_' + key: actual[key][order] for key in FIELDS},
                  {'contact_' + key: reference[key] for key in FIELDS}, segment, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
def test_cap_mode_cardinality(dtype, nenv, record_property):
    mjm = mujoco.MjModel.from_xml_string(XML)
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    mjm.geom_rbound[:] = np.linalg.norm(mjm.geom_size[:, :2], axis=1)
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    states = []
    for height in (.55, 1.)[:nenv]:
        state = mujoco.MjData(mjm)
        state.qpos[2] = dtype(height)
        mujoco.mj_kinematics(mjm, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        states.append(state)

    for native in (True, False):
        if not native:
            mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        model = loader.put_model(mjm)
        layout = make_contact_layout(model)
        assert layout.npair == 1 and layout.ncon_max == layout.ncand
        data = loader.make_data(model, nenv, dtype).replace(
            geom_xpos=np.stack([state.geom_xpos for state in states]).astype(dtype),
            geom_xmat=np.stack([state.geom_xmat for state in states]).reshape(nenv, 2, 3, 3).astype(dtype))
        result = run_segment(model, data, 'contact_assemble', device='reference')
        for env, state in enumerate(states):
            mujoco.mj_collision(mjm, state)
            contact = state.contact
            assert state.ncon == ((4 if native else 5) if env == 0 else 0)
            assert np.all(contact.geom == [0, 1]) and np.all(contact.dist < contact.includemargin)
            reference = dict(dist=contact.dist, pos=contact.pos, frame=contact.frame.reshape(-1, 3, 3))
            raw = {key: getattr(result, 'cand_' + key)[env] for key in FIELDS}
            slots = np.flatnonzero(raw['dist'] < 0)
            candidates = {key: raw[key][slots] for key in FIELDS}
            rows = result.contact_cand[env] >= 0
            witness = dict(nativeccd=native, multiccd=True, disableflags=mjm.opt.disableflags,
                           tolerance=mjm.opt.ccd_tolerance, iterations=mjm.opt.ccd_iterations,
                           size=mjm.geom_size, pos=state.geom_xpos, mat=state.geom_xmat,
                           capacity=layout.ncon_max, slots=slots, candidates=raw, c=reference)
            record_property(f'witness_{native}_{env}', json.dumps(witness, default=np.ndarray.tolist))
            _check_set(candidates, reference, dtype, native, mjm.geom_size[0, 0])
            np.testing.assert_array_equal(result.contact_cand[env, rows], slots)
            assert result.ncon[env] == rows.sum() == state.ncon
            assert result.overflow_count[env, flags.counter_index('contact_overflow')] == 0
            for key in FIELDS:
                np.testing.assert_array_equal(getattr(result, 'contact_' + key)[env, rows], candidates[key])
            if not native and env == 0:
                assert slots.tolist() == [0, 1, 2, 3, 4]
                with pytest.raises(AssertionError, match='active contact count differs from C'):
                    _check_set({key: raw[key][:4] for key in FIELDS}, reference, dtype, native, mjm.geom_size[0, 0])
