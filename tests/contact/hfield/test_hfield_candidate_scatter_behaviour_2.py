"""Moving a capsule must refresh its source slots without touching the stationary sphere."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism

MODEL = '''<mujoco><asset><hfield name="flat" nrow="5" ncol="5" size="1 1 1 .125"/></asset>
  <worldbody><geom type="hfield" hfield="flat"/>
  <body><freejoint/><geom name="cap" type="capsule" size=".1 .125"/></body>
  <body><freejoint/><geom name="ball" type="sphere" size=".0625"/></body></worldbody></mujoco>'''


def _intervals(slots):
    return np.column_stack((slots, np.ones(len(slots), dtype=int)))


def _ball_source(terrain, center, radius):
    """The entire sphere footprint is strictly inside one triangle of this flat grid."""
    extent = terrain.hfield_size[:2]
    cells = np.array(terrain.hfield_data.shape[::-1]) - 1
    spacing = 2 * extent / cells
    grid = (center[:2] + extent) / spacing
    col, row = np.floor(grid).astype(int)
    local = grid - [col, row]
    assert np.all(np.minimum(local, 1 - local) * spacing > radius)
    assert abs(local[0] - local[1]) / np.linalg.norm(1 / spacing) > radius
    return 2 * (row * cells[0] + col) + int(local[0] > local[1])


def _check_frame(mjm, state, terrain, ranges, fields, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    cap, ball = mjm.geom('cap').id, mjm.geom('ball').id
    records = _by_prism(terrain, mjm.geom_size[cap, 0], state.geom_xpos[cap])
    sphere = _ball_source(terrain, state.geom_xpos[ball], mjm.geom_size[ball, 0])
    assert 1 < len(records) < mujoco.mjMAXCONPAIR
    geom = np.empty((*fields['cand_dist'].shape, 2), dtype=int)
    for solid, sources in ((cap, sorted(records)), (ball, [sphere])):
        slots = ranges[solid]
        active = fields['cand_dist'][0, slots] != CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(np.flatnonzero(active), sources)
        for name in ('cand_pos', 'cand_frame'):
            np.testing.assert_array_equal(fields[name][0, slots][~active], 0)
        geom[:, slots] = (0, solid)
    for source, record in records.items():
        slot = ranges[cap][source]
        got = {key: values[0, slot] for key, values in fields.items()}
        want = {key: record[key.replace('cand_', 'contact_')] for key in got}
        testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)

    ref = mjref.contacts(mjm, state)
    assert ref['active'].sum() == len(records) + 1
    ball_row, = np.flatnonzero(ref['active'] & (ref['geom'] == [0, ball]).all(axis=1))
    ball_slot = ranges[ball][sphere]
    testing.assert_fields({key: values[0, ball_slot] for key, values in fields.items()},
                          dict(cand_dist=ref['dist'][ball_row], cand_pos=ref['pos'][ball_row],
                               cand_frame=ref['frame'][ball_row].reshape(3, 3)),
                          'narrowphase_hfield_sphere', dtype=dtype)
    contacts = {key.replace('cand_', 'contact_'): values for key, values in fields.items()}
    contacts.update(contact_geom=geom, contact_includemargin=np.zeros_like(fields['cand_dist']))
    match = metrics.match_contacts(mjm, [ref], contacts, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype)
    assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
    return set(records)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [('ball', 'cap'), ('cap', 'ball')], ids=['sphere-first', 'capsule-first'])
@pytest.mark.parametrize('cross', [False, True], ids=['before', 'after'])
def test_shared_prism_slots(monkeypatch, dtype, order, cross):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    terrains = make_convex(model).hfields
    terrain = terrains[model.geom_dataid[0]]
    spans, count = hfield_sphere_slot_ranges(terrains, [model.geom_dataid[0]] * 2)
    ranges = {mjm.geom(name).id: span for name, span in zip(order, spans, strict=True)}
    cap, ball = mjm.geom('cap').id, mjm.geom('ball').id
    fields = {name: np.full((1, count, *tail), np.nan, dtype) for name, tail in
              [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
    state = mujoco.MjData(mjm)
    state.qpos[7:10] = np.array([-.34, -.62, .041], dtype=dtype)
    previous = set()
    for step, cap_x in enumerate((.18, .68) if cross else (.18,)):
        state.qpos[:3] = np.array([cap_x, .21, .19], dtype=dtype)
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_collision(mjm, state)
        ground_pos, cap_pos, ball_pos = state.geom_xpos.astype(dtype)[:, None]
        ground_mat, cap_mat, _ = state.geom_xmat.astype(dtype).reshape(3, 1, 3, 3)
        if step == 0:
            sphere = hfield_sphere_pair(terrain, ground_pos, ground_mat, ball_pos, model.geom_size[ball, 0])
            env, index = np.nonzero(sphere.valid)
            fields = scatter(**fields, intervals=_intervals(ranges[ball]), env=env, prism=sphere.prism_id[index],
                             offset=np.zeros_like(index), dist=sphere.dist[env, index], pos=sphere.pos[env, index],
                             frame=sphere.frame[env, index])
        saved = {key: values[:, ranges[ball]].copy() for key, values in fields.items()}
        fields = pair_slots(terrain, ground_pos, ground_mat, cap_pos, cap_mat, model.geom_size[cap], (0, cap),
                            _intervals(ranges[cap]), **fields)
        for key, values in saved.items():
            np.testing.assert_array_equal(fields[key][:, ranges[ball]], values, strict=True)
        current = _check_frame(mjm, state, terrain, ranges, fields, dtype)
        if step:
            assert previous - current and current - previous
        previous = current
