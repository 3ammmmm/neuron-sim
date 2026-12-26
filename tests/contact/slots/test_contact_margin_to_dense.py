import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.slots.contact_margin_to_dense.reference import contact_margin_to_dense
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support import fixtures as testing
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_margin_to_slots import scene as scene
from tests.contact.hfield.test_contact_group_slot_map import _group

FIRST = ((.14, .5, .14), (.5, .14, .14))


def _given_records(model, entries):
    data = mujoco.MjData(model)
    fixed = np.full(3, -7.5 if entries else np.nan, np.float32)
    mapping = np.full(5, -1, np.int32)
    for row, slot, value in entries:
        contact = mujoco.MjContact()
        contact.geom[:] = model.geom('floor').id, model.geom(f'ball{slot}').id
        contact.includemargin = value
        assert mujoco.mj_addContact(model, data, contact) == 0
        mapping[row], fixed[slot] = slot, value
    return fixed, mapping, data.contact.includemargin.copy()


@pytest.mark.simulator
@pytest.mark.parametrize('scene', [np.float32], indirect=True, ids=['f32'])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_frame(scene, compiled, nenv, tmp_path, monkeypatch):
    from neuron_sim.contact.slots.contact_margin_to_dense import kernel as device

    from tests.support.mujoco_reference.kernel_compare import metrics

    _, mjm, _, _ = scene
    examples = [_given_records(mjm, entries) for entries in (
        [(0, 2, .125), (3, 0, -.25)], [(1, 1, 0), (4, 2, .375)],
        [(0, 1, .75), (2, 2, .25), (3, 0, 1)], [])]
    group = (nenv + 127) // 128
    kernel = device.build(put_model(mjm), group, nrecord=5)
    lanes = np.full(128 * group, 3)
    lanes[:nenv] = np.arange(nenv) % 4
    fixed, first = (np.stack(items)[lanes] for items in zip(*(entry[:2] for entry in examples), strict=True))
    changed = nenv - 1
    second = first.copy()
    active = np.flatnonzero(first[changed] >= 0)
    second[changed, active] = first[changed, active[::-1]]

    field = 'contact_includemargin'
    tolerance = metrics.Tolerances.load().for_model('*').lookup('contact_assemble', field, 'kernel')
    previous = None
    for frame, mapping in enumerate((first, second)):
        args = (fixed.reshape(kernel.shapes[0]), mapping.reshape(kernel.shapes[1]))
        counts, values = _run(kernel.function, args, compiled, tmp_path / str(frame))
        assert counts.shape == (128, group, 1, 1) and counts.dtype == np.int32
        assert values.shape == (128, group, 3, 1) and values.dtype == np.float32
        reference = contact_margin_to_dense(fixed, mapping)
        expected = np.zeros((len(lanes), 3), np.float32)
        for lane, vector in enumerate(reference):
            expected[lane, :len(vector)] = vector
            if frame == 0:
                np.testing.assert_array_equal(vector, examples[lanes[lane]][2])
        np.testing.assert_array_equal(counts.ravel(), [len(vector) for vector in reference])
        actual = values.reshape(expected.shape)
        result = metrics.check_array(field, actual, expected, *tolerance, np.float32)
        assert result.ok and result.n == expected.size, result.line()
        np.testing.assert_array_equal(actual, expected)
        if previous is not None:
            np.testing.assert_array_equal(np.flatnonzero(np.any(previous != actual, axis=1)), [changed])
            assert not np.array_equal(previous[changed], expected[changed])
        previous = actual.copy()


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('slots,records', [(3, 0), (0, 2)])
def test_empty_port(compiled, slots, records, tmp_path):
    from neuron_sim.contact.slots.contact_margin_to_dense import kernel as device

    kernel = device._build(slots, records, 1)
    args = [np.full(shape, value, dtype) for shape, value, dtype in
            zip(kernel.shapes, (np.nan, -1), kernel.dtypes, strict=True)]
    count, padding = _run(kernel.function, args, compiled, tmp_path)
    np.testing.assert_array_equal(count, 0)
    np.testing.assert_array_equal(padding, 0)


def _frame(scene, poses):
    dtype, mjm, layout, sources = scene
    fields = np.zeros((len(sources), layout.ncon_max), dtype=dtype)
    pair_slots = {(mjm.geom('floor').id, mjm.geom(f'ball{slot}').id): slot for slot in range(layout.ncon_max)}
    for env, (source, pose) in enumerate(zip(sources, poses, strict=True)):
        source.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        for contact in source.contact:
            fields[env, pair_slots[tuple(contact.geom)]] = contact.includemargin
    group = _group(layout, sources, None, 3, 3)
    _, slots = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, [group])
    return fields, slots


def _check(scene, fields, slots):
    result = contact_margin_to_dense(fields, slots)
    for margins, source in zip(result, scene[3], strict=True):
        assert margins.shape == (source.ncon,) and margins.dtype == fields.dtype
        testing.assert_fields({'contact_includemargin': margins},
                              {'contact_includemargin': source.contact.includemargin},
                              'contact_assemble', dtype=fields.dtype)
    return result


def test_nonprefix_slots(scene):
    fields, slots = _frame(scene, FIRST)
    np.testing.assert_array_equal(slots[0], [0, 2])
    assert fields[0, 0] != fields[0, 2]
    _check(scene, fields, slots)
    _check(scene, fields[:, ::-1], fields.shape[1] - 1 - slots)


def test_environment_specific_holes(scene):
    fields, slots = _frame(scene, FIRST)
    np.testing.assert_array_equal(slots, [[0, 2], [1, 2]])
    _check(scene, fields, slots)


def test_frame_loses_contact(scene):
    _check(scene, *_frame(scene, FIRST))
    fields, slots = _frame(scene, ((.5, .5, .14), FIRST[1]))
    np.testing.assert_array_equal(slots[0], [2, -1])
    _check(scene, fields, slots)


def test_empty_slot_values(scene):
    fields, slots = _frame(scene, (FIRST[0], (.5, .5, .5)))
    np.testing.assert_array_equal(slots, [[0, 2], [-1, -1]])
    before = _check(scene, fields, slots)
    fields[0, 1] = np.nan
    fields[1, :] = np.nan
    for clean, poisoned in zip(before, _check(scene, fields, slots), strict=True):
        np.testing.assert_array_equal(clean, poisoned)


def test_full_then_zero_width(scene):
    for height, count in ((.14, 3), (.5, 0)):
        fields, slots = _frame(scene, ((height,) * 3,) * 2)
        assert slots.shape == (2, count)
        _check(scene, fields, slots)
