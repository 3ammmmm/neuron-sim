"""Import of packed contact frames into an existing fixed-slot layout, checked field by field against C.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.contact.hfield.test_contact_group_slot_map import _group, _scene
from tests.support.contact.fixed_contact_to_dense_record import _check, fixed_contact_to_dense_record

FIELDS = ('geom', 'dist', 'pos', 'frame', 'friction', 'solref', 'solimp', 'includemargin', 'dim', 'efc_address')


def _model():
    bodies = ''.join(f'<body><joint type="slide" axis="{axis}"/><geom name="ball{index}" size=".25"/></body>'
                     for index, axis in enumerate(('1 0 0', '0 1 0', '0 0 1')))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{index}" condim="{dim}"/>'
                    for index, dim in enumerate((3, 6, 1)))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="base" size="1"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')


def _source(mjm, env, step, missing):
    source = mujoco.MjData(mjm)
    source.qpos[:] = 1 + (np.arange(3) + env) / 32
    source.qpos[list(missing)] = 2
    for pair in range(3):
        tag = 1 + pair + 3 * env + 6 * step
        mjm.pair_friction[pair] = (tag + np.arange(5)) / 16
        mjm.pair_solref[pair] = [tag / 32, 1 + tag / 32]
        mjm.pair_solimp[pair] = [.5 + tag / 128, .75 + tag / 128, tag / 128, .5, 2]
        mjm.pair_margin[pair] = tag / 512
    mujoco.mj_forward(mjm, source)
    return source


def _check_slots(data, address, source, env, template, layout_dim, maps):
    inverse, forward = maps
    by_geom = {tuple(contact.geom): row for row, contact in enumerate(source.contact)}
    assert data.ncon[env] == source.ncon
    for slot, candidate in enumerate((2, 0, 1)):
        geom = (0, candidate + 1)
        row = by_geom.get(geom, -1)
        assert inverse[env, slot] == row
        if row >= 0:
            assert forward[env, row] == slot
            contact = source.contact[row]
            expected = {field: getattr(contact, field) for field in FIELDS}
            expected.update(frame=contact.frame.reshape(3, 3), cand=candidate)
        else:
            expected = {field: getattr(template, 'contact_' + field)[env, slot]
                        for field in ('friction', 'solref', 'solimp', 'geom')}
            expected.update(dist=CONTACT_INACTIVE_DIST, pos=np.zeros(3), frame=np.zeros((3, 3)),
                            includemargin=0., cand=-1, dim=layout_dim[slot], efc_address=-1)
        want = {'contact_' + field: value for field, value in expected.items()}
        actual = {name: getattr(data, name)[env, slot] for name in want if name != 'contact_efc_address'}
        actual['contact_efc_address'] = address[env, slot]
        testing.assert_fields(actual, want, 'contact_assemble', dtype=data.dtype)
    np.testing.assert_array_equal(forward[env, source.ncon:], -1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
def test_import_frames(dtype, nenv):
    mjm = _model()
    model = loader.put_model(mjm)
    layout_dim = make_contact_layout(model).contact_dim
    np.testing.assert_array_equal(layout_dim, [1, 3, 6])
    data = loader.make_data(model, nenv, dtype)
    candidates = np.tile(np.array([2, 0, 1], np.int32), (nenv, 1))
    frames = [(((0,), (1,)), [[1, -1, 0], [1, 0, -1]]),
              (((0, 1), (1,)), [[0, -1, -1], [1, 0, -1]]),
              (((), ()), [[2, 0, 1], [2, 0, 1]]),
              (((0, 1, 2), (0, 1, 2)), [[-1] * 3] * 2)]
    for step, (missing, order) in enumerate(frames):
        sources = [_source(mjm, env, step, missing[env]) for env in range(nenv)]
        counts = [source.ncon for source in sources]
        rows = np.tile(np.arange(max(counts)), (nenv, 1))
        maps = contact_group_slot_map(counts, 3, [(0, np.array(order[:nenv]), rows)])
        contacts = [{field: getattr(source.contact, field) for field in FIELDS} for source in sources]
        template = data.replace(contact_cand=candidates)
        for field in FIELDS[:-1]:
            getattr(template, 'contact_' + field).setflags(write=False)
        data, address = contact_import_frame(template, contacts, *maps, layout_dim)
        for env, source in enumerate(sources):
            _check_slots(data, address, source, env, template, layout_dim, maps)


def test_dropped_record_and_rowless_contact():
    mjm = _model()
    model = loader.put_model(mjm)
    source = _source(mjm, 0, 0, ())
    records = {field: getattr(source.contact, field).copy() for field in FIELDS}
    records['efc_address'][1] = -1
    template = loader.make_data(model, 1).replace(contact_cand=np.array([[1, -1, 0]], np.int32))
    maps = contact_group_slot_map([3], 3, [(0, np.array([[1, -1, 0]]), np.arange(3)[None, :])])
    data, address = contact_import_frame(template, [records], *maps, np.array([1, 3, 6], np.int32))
    np.testing.assert_array_equal(data.ncon, [2])
    np.testing.assert_array_equal(data.contact_cand, [[1, -1, 0]])
    np.testing.assert_array_equal(data.contact_dim, [[6, 3, 3]])
    np.testing.assert_array_equal(address, [[-1, -1, 0]])
    testing.assert_fields({'contact_friction': data.contact_friction[0, [0, 2]]},
                          {'contact_friction': source.contact.friction[[1, 0]]}, 'contact_assemble')


@pytest.fixture(params=[np.float32, np.float64])
def precision(request, monkeypatch):
    from tests.support.mujoco_reference import mjref

    dtype = request.param
    return dtype, mjref.round_model_f32 if dtype == np.float32 else lambda model: model


def _write(data, sources, maps, layout_dim):
    inputs = [{field: getattr(source.contact, field) for field in FIELDS} for source in sources]
    snapshots = [{field: value.copy() for field, value in records.items()} for records in inputs]
    data, address = contact_import_frame(data, inputs, *maps, layout_dim)
    return data, address, snapshots


@pytest.mark.parametrize('nenv', [1, 2])
def test_uncapped_frames(precision, nenv):
    """Uncapped records imported frame after frame read back in C row order, efc_address included."""
    dtype, round_model = precision
    mjm = round_model(_model())
    mjm.pair_dim[:] = 3
    model = loader.put_model(mjm)
    dims = make_contact_layout(model).contact_dim
    candidates = np.tile(np.arange(3, dtype=np.int32), (nenv, 1))
    data = loader.make_data(model, nenv, dtype)
    for step, missing in enumerate((((1,), (0,)), ((0, 1), (1,)), ((), ()), ((0, 1, 2),) * 2)):
        sources = [_source(mjm, env, step, missing[env]) for env in range(nenv)]
        counts = [source.ncon for source in sources]
        order = np.full_like(candidates, -1)
        for env, source in enumerate(sources):
            order[env, source.contact.geom2 - 1] = np.arange(source.ncon)
        if step == 0:
            np.testing.assert_array_equal(order, [[0, -1, 1], [-1, 0, 1]][:nenv])
        maps = contact_group_slot_map(counts, 3, [(0, order, np.tile(np.arange(max(counts)), (nenv, 1)))])
        data, address, saved = _write(data.replace(contact_cand=candidates), sources, maps, dims)
        actual = fixed_contact_to_dense_record(data, address, *maps)
        for records, snapshot in zip(actual, saved, strict=True):
            _check(records, snapshot, slice(None), dtype)
        if step == 0:
            np.testing.assert_array_equal(address[0, [0, 2]], saved[0]['efc_address'])
            assert address[0, 0] != address[0, 2]
            swapped = address.copy()
            swapped[0, [0, 2]] = address[0, [2, 0]]
            wrong = fixed_contact_to_dense_record(data, swapped, *maps)
            with pytest.raises(AssertionError, match='efc_address'):
                _check(wrong[0], saved[0], slice(None), dtype)


@pytest.mark.parametrize(('fixed', 'capped'), [(1, 3), (3, 1)])
def test_capped_records(precision, fixed, capped):
    """A capped group keeps its deepest records (ties follow the selected slot); the rest are absent."""
    dtype, round_model = precision
    layout, poses, data = _scene(fixed, capped, dtype)
    mjm = round_model(poses[0].model)
    sources = []
    for env, pose in enumerate(poses):
        source = mujoco.MjData(mjm)
        source.qpos[:] = pose.qpos.astype(dtype)
        tags = (1 + np.arange(mjm.npair) + env * mjm.npair)[:, None]
        mjm.pair_friction[:] = (tags + np.arange(5)) / 32
        mjm.pair_solref[:, 0] = tags[:, 0] / 32
        mjm.pair_solimp[:, 2] = tags[:, 0] / 128
        mjm.pair_margin[:] = tags[:, 0] / 1024
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
    maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
    selected_geom = data.contact_geom.copy()
    data, address, saved = _write(data, sources, maps, layout.contact_dim)
    actual = fixed_contact_to_dense_record(data, address, *maps)
    for env, (records, snapshot) in enumerate(zip(actual, saved, strict=True)):
        fixed_rows = np.flatnonzero(snapshot['dim'] == fixed)
        capped_rows = np.flatnonzero(snapshot['dim'] == capped)
        ranked = capped_rows[np.argsort(snapshot['dist'][capped_rows], kind='stable')]
        keep = ranked[:2].copy()
        if env == 1 and dtype == np.float32:
            assert snapshot['dist'][ranked[1]] == snapshot['dist'][ranked[2]]
            if np.any(np.all(selected_geom[env, layout.contact_dim == capped] == snapshot['geom'][ranked[2]], axis=1)):
                keep[1] = ranked[2]
        dropped = np.setdiff1d(ranked, keep)
        assert len(dropped) == int(env != 2)
        for row in dropped:
            assert not np.any(np.all(records['contact_geom'] == snapshot['geom'][row], axis=1))
        _check(records, snapshot, np.sort(np.r_[fixed_rows, keep]), dtype)
