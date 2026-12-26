import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from tests.contact.hfield.test_hfield_sphere_second_pair import prism_layout, scene


def _c_frame(mjm, dtype, touching, center):
    data = mujoco.MjData(mjm)
    data.qpos[:3] = np.asarray([-3.5, -.5, .1 if touching else 1.5], dtype=dtype)
    data.qpos[7:10] = np.asarray(center, dtype=dtype)
    mujoco.mj_kinematics(mjm, data)
    mujoco.mj_collision(mjm, data)
    return data


def _source_slots(model, fields, layout, frames, dtype):
    shape = (len(frames), layout.ncand)
    slots = dict(contact_dist=np.full(shape, CONTACT_INACTIVE_DIST, dtype), contact_pos=np.zeros((*shape, 3), dtype),
                 contact_frame=np.zeros((*shape, 3, 3), dtype), contact_geom=np.full((*shape, 2), -1, np.int32),
                 contact_includemargin=np.zeros(shape, dtype))
    poses = np.array([data.geom_xpos for data in frames], dtype=dtype)
    rotations = np.array([data.geom_xmat for data in frames], dtype=dtype).reshape(len(frames), -1, 3, 3)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            assert (start, width) == ((0, 2), (2, 12))[pair]
            terrain, sphere = layout.pair_geom[pair]
            records = hfield_sphere_pair(fields[model.geom_dataid[terrain]], poses[:, terrain], rotations[:, terrain],
                                         poses[:, sphere], model.geom_size[sphere, 0])
            env, index = np.nonzero(records.valid)
            dest = start + records.prism_id[index]
            assert np.all((start <= dest) & (dest < start + width))
            slots['contact_geom'][:, start:start + width] = (terrain, sphere)
            for name in ('dist', 'pos', 'frame'):
                slots['contact_' + name][env, dest] = getattr(records, name)[env, index]
    return slots


def _other_tied_face(source, center, radius, row):
    alternate = {name: values.copy() for name, values in source.items()}
    sign = -np.sign(source['frame'][row, 2])
    gap = -.125 - float(radius)
    alternate['dist'][row] = gap
    alternate['pos'][row] = center - np.array([0, 0, sign * (radius + gap / 2)])
    alternate['frame'][row] = [0, 0, sign, 0, 1, 0, -sign, 0, 0]
    return alternate


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
@pytest.mark.parametrize('case', ['last-prism', 'across-diagonal', 'tied-faces'])
def test_slot_map(monkeypatch, dtype, nenv, case):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, model = scene(dtype)
    fields = make_convex(model).hfields
    layout = prism_layout(model, fields)
    tolerances = metrics.Tolerances.load()
    cases = {'last-prism': ((5.25, .25, .12), (11,)), 'across-diagonal': ((5.03, .5, .12), (10, 11)),
             'tied-faces': ((5.25, .25, -.125), (11,))}
    scenarios = [cases[key] for key in (case, *(key for key in cases if key != case))][:nenv]
    for phase in (0, 1):
        frames = [_c_frame(mjm, dtype, (phase + env) % 2, center) for env, (center, _) in enumerate(scenarios)]
        slots = _source_slots(model, fields, layout, frames, dtype)
        for env, (data, (center, prisms)) in enumerate(zip(frames, scenarios, strict=True)):
            first_hits = (phase + env) % 2
            expected = ([1] if first_hits else []) + [2 + prism for prism in prisms]
            source = mjref.contacts(mjm, data)
            got = {name: values[env:env + 1] for name, values in slots.items()}
            candidates = {name: got['contact_' + name][0] for name in ('dist', 'pos', 'frame')}
            candidates['active'] = candidates['dist'] < 0
            np.testing.assert_array_equal(np.flatnonzero(candidates['active']), expected)
            np.testing.assert_array_equal(got['contact_geom'][0, expected], source['geom'])
            np.testing.assert_array_equal(layout.contact_dim[expected], source['dim'])
            assert expected[first_hits] not in (first_hits, first_hits + prisms[0])

            replay = None
            if dtype == np.float32:
                replay = [metrics.replay32_source(mjm, data.geom_xpos, data.geom_xmat, source)]
            reference = source
            if (dtype == np.float32 and center[2] == -.125 and
                    candidates['frame'][expected[-1], 0, 2] * source['frame'][-1, 2] < 0):
                reference = _other_tied_face(source, data.geom_xpos[-1], model.geom_size[-1, 0], -1)
            match = metrics.match_contacts(mjm, [reference], got, 'narrowphase_hfield_sphere', tolerances,
                                           np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
            errors = [result.line() for result in match.results if not result.ok]
            assert not errors, errors
            assert match.slot_to_mj[0] == {slot: row for row, slot in enumerate(expected)}

            for dim in (3, 6):
                to_slot, to_row = multirecord_slot_map(layout, dim, candidates, source)
                rows = np.flatnonzero(source['dim'] == dim)
                expected_slots = np.asarray(expected)[rows]
                reverse = np.full(layout.ncon_max, -1)
                reverse[expected_slots] = rows
                np.testing.assert_array_equal(to_slot, np.where(source['dim'] == dim, expected, -1))
                np.testing.assert_array_equal(to_row, reverse)
