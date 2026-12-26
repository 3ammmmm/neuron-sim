"""Exchange packed C geometry through a shared, uncapped heightfield prism table."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.slots.gather_contact_geometry import gather_contact_geometry
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from neuron_sim.contact.slots.scatter_contact_geometry.reference import scatter_contact_geometry
from tests.support.contact.hfield_capsule_exchange import hfield_capsule_exchange
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour_2 import MODEL, _ball_source, _intervals
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism

FIELDS = ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')


def _match(mjm, ref, fields, replay):
    from tests.support.mujoco_reference import metrics

    dtype = fields['contact_dist'].dtype
    got = dict(fields, contact_includemargin=np.zeros_like(fields['contact_dist']))
    match = metrics.match_contacts(mjm, [ref], got, 'contact_assemble', metrics.Tolerances.load(),
                                   dtype.name, dtype.type, pointwise=True, replay=replay)
    errors = [check.line() for check in match.results if not check.ok]
    assert not errors, errors
    return match.slot_to_mj[0]


def _candidate_origins(mjm, ref, geom, sphere, capsule, replay):
    valid = np.concatenate((sphere.valid, capsule.valid), axis=1)
    table = {'contact_geom': geom}
    for name in ('dist', 'pos', 'frame'):
        values = np.concatenate((getattr(sphere, name), getattr(capsule, name)), axis=1)
        table['contact_' + name] = np.where(valid, values, CONTACT_INACTIVE_DIST) if name == 'dist' else values
    return _match(mjm, ref, table, replay)


def _check_copy(fields, ref, rows, dtype):
    for key in FIELDS:
        expected = ref[key.removeprefix('contact_')][rows]
        if key == 'contact_frame':
            expected = expected.reshape(-1, 3, 3)
        target = np.int32 if key == 'contact_geom' else dtype
        np.testing.assert_array_equal(fields[key], expected.astype(target), strict=True, err_msg=key)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cross', [False, True], ids=['before', 'after'])
def test_prism_geometry_exchange(monkeypatch, dtype, cross):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    terrains = make_convex(model).hfields
    asset = model.geom_dataid[0]
    terrain = terrains[asset]
    (ball_slots, cap_slots), count = hfield_sphere_slot_ranges(terrains, [asset, asset])
    cap, ball = mjm.geom('cap').id, mjm.geom('ball').id
    geom = np.empty((1, count, 2), np.int32)
    geom[:, ball_slots] = (0, ball)
    geom[:, cap_slots] = (0, cap)
    candidates = np.arange(count, dtype=np.int32)[None]
    data = loader.make_data(model, 1, dtype).replace(
        contact_geom=geom, contact_dist=np.full((1, count), CONTACT_INACTIVE_DIST, dtype),
        contact_pos=np.zeros((1, count, 3), dtype), contact_frame=np.zeros((1, count, 3, 3), dtype))
    state = mujoco.MjData(mjm)
    state.qpos[7:10] = np.array([-.34, -.62, .041], dtype)
    previous = set()
    for cap_x in ((.18, .68) if cross else (.18,)):
        state.qpos[:3] = np.array([cap_x, .21, .19], dtype)
        mujoco.mj_forward(mjm, state)
        ref = mjref.contacts(mjm, state)
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)]
        ground_pos, cap_pos, ball_pos = state.geom_xpos.astype(dtype)[:, None]
        ground_mat, cap_mat, _ = state.geom_xmat.astype(dtype).reshape(3, 1, 3, 3)
        args = terrain, ground_pos, ground_mat, cap_pos, cap_mat, model.geom_size[cap], (0, cap)
        to_slot, to_row = hfield_capsule_exchange(*args, _intervals(cap_slots), count, [ref])
        sphere = hfield_sphere_pair(terrain, ground_pos, ground_mat, ball_pos, model.geom_size[ball, 0])
        hit, = np.flatnonzero(sphere.valid[0])
        ball_slot = ball_slots[sphere.prism_id[hit]]
        ball_row, = np.flatnonzero((ref['geom'] == [0, ball]).all(axis=1))
        assert to_slot[0, ball_row] == to_row[0, ball_slot] == -1
        to_slot[0, ball_row], to_row[0, ball_slot] = ball_slot, ball_row

        capsule = hfield_capsule_pair(*args)
        sources = _by_prism(terrain, mjm.geom_size[cap, 0], state.geom_xpos[cap])
        assert 1 < len(sources) < mujoco.mjMAXCONPAIR
        np.testing.assert_array_equal(np.flatnonzero(capsule.valid[0]), sorted(sources))
        assert ball_slot == ball_slots[_ball_source(terrain, state.geom_xpos[ball], mjm.geom_size[ball, 0])]
        current = {cap_slots[source] for source in sources}
        if previous:
            assert previous - current and current - previous
        previous = current
        origins = _candidate_origins(mjm, ref, geom, sphere, capsule, replay)
        assert origins.keys() == current | {ball_slot}

        data = scatter_contact_geometry(data.replace(contact_cand=candidates.copy()), [ref], to_row)
        active = np.isin(candidates, list(origins))
        np.testing.assert_array_equal(data.contact_cand, np.where(active, candidates, -1))
        np.testing.assert_array_equal(data.ncon, [state.ncon])
        np.testing.assert_array_equal(data.contact_dist[~active], CONTACT_INACTIVE_DIST)
        np.testing.assert_array_equal(data.contact_pos[~active], 0)
        np.testing.assert_array_equal(data.contact_frame[~active], 0)
        fixed = {key: getattr(data, key) for key in FIELDS}
        assert _match(mjm, ref, fixed, replay) == origins
        slots, rows = zip(*origins.items(), strict=True)
        _check_copy({key: value[0, slots] for key, value in fixed.items()}, ref, list(rows), dtype)

        packed, = gather_contact_geometry(data, to_row, to_slot)
        _match(mjm, ref, {key: value[None] for key, value in packed.items()}, replay)
        _check_copy(packed, ref, slice(None), dtype)
