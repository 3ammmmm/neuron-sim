import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.contact_dim_to_dense.reference import contact_dim_to_dense
from neuron_sim.contact.slots.contact_dim_to_slots import contact_dim_to_slots
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.support.cases.contact_slot_witness import build_witness
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run


@pytest.fixture(params=[False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def check_frame(request, tmp_path_factory, monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics

    def check(kernel, fixed, reverse, expected):
        args = []
        for values, shape in zip((fixed, reverse), kernel.shapes, strict=True):
            padded = np.full(shape, -1, np.int32)
            padded.reshape(-1, shape[-1])[:len(values), :values.shape[1]] = values
            args.append(padded)
        dims, counts = _run(kernel.function, args, request.param, tmp_path_factory.mktemp('contact_dim_to_dense'))
        assert dims.shape == args[1].shape and counts.shape == dims.shape[:-1] + (1,)
        assert dims.dtype == counts.dtype == np.int32
        for reference in (expected, contact_dim_to_dense(fixed, reverse)):
            want = np.full_like(dims.reshape(-1, dims.shape[-1]), -1)
            lengths = np.zeros(counts.size, np.int32)
            for env, row in enumerate(reference):
                lengths[env] = len(row)
                want[env, :len(row)] = row
            outputs = [('ncon', counts.ravel(), lengths), ('contact_dim', dims, want.reshape(dims.shape))]
            for field, actual, target in outputs:
                result = metrics.check_array(field, actual, target, 0, 0, np.float32, exact_int=True)
                assert result.ok, result.line()

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('lifted', [((1,),), ((1,), (0,)), ((0, 1), (0,)), ((0, 1, 2),) * 2],
                         ids=['single', 'different-maps', 'retired', 'empty'])
def test_current_c_frame(check_frame, lifted):
    from neuron_sim.contact.slots.contact_dim_to_dense import kernel as gather

    mjm, _, sources, _ = build_witness()
    mjm.geom_condim[1:] = (6, 4, 3)
    model = loader.put_model(mjm).cast(np.float32)
    layout = make_contact_layout(model)
    sources = sources[:len(lifted)]
    for source, raised in zip(sources, lifted, strict=True):
        source.qpos[:] = np.float32(.03125)
        source.qpos[list(raised)] = np.float32(.5)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == 3 - len(raised)
    counts = [source.ncon for source in sources]
    groups = [_group(layout, sources, None, dim, fixed=dim) for dim in np.unique(layout.contact_dim)]
    forward, reverse = contact_group_slot_map(counts, layout.ncon_max, groups)
    packed = np.zeros_like(reverse)
    for env, source in enumerate(sources):
        packed[env, :source.ncon] = source.contact.dim
    fixed = contact_dim_to_slots(packed, forward, layout.contact_dim)
    check_frame(gather.build(model, nrecord=max(counts)), fixed, reverse, [source.contact.dim for source in sources])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_only_one_slot_changes(check_frame, nenv):
    from neuron_sim.contact.slots.contact_dim_to_dense import kernel as gather

    _, model, _, _ = build_witness()
    kernel = gather.build(model, (nenv + 127) // 128, nrecord=3)
    scene = np.arange(nenv) % 2
    fixed = np.array([[4, 3, 1], [6, 1, 4]], np.int32)[scene]
    reverse = np.array([[2, -1, 0], [2, 0, -1]], np.int32)[scene]
    expected = np.array([[1, 4], [4, 6]], np.int32)[scene]
    check_frame(kernel, fixed, reverse, expected)
    fixed[-1, 0] = 3
    expected[-1, 1] = 3
    check_frame(kernel, fixed, reverse, expected)


@pytest.mark.simulator
def test_zero_slots(check_frame):
    from neuron_sim.contact.slots.contact_dim_to_dense import kernel as gather

    fixed = np.empty((1, 0), np.int32)
    reverse = np.full((1, 3), -1, np.int32)
    check_frame(gather._build(0, 3, 1), fixed, reverse, [()])


@pytest.mark.simulator
def test_full_and_leading_holes(check_frame):
    from neuron_sim.contact.slots.contact_dim_to_dense import kernel as gather

    fixed = np.array([[1, 4, 6], [3, 1, 6]], np.int32)
    reverse = np.array([[1, 0, 2], [-1, -1, 0]], np.int32)
    check_frame(gather._build(3, 3, 1), fixed, reverse, [(4, 1, 6), (3,)])


def test_dropped_record_and_environment_specific_values():
    fixed = np.array([[4, 3, 1], [6, 1, 4]], dtype=np.int32)
    reverse = np.array([[2, -1, 0], [2, 0, -1]])
    first, second = contact_dim_to_dense(fixed, reverse)
    np.testing.assert_array_equal(first, np.array([1, 4], dtype=np.int32), strict=True)
    np.testing.assert_array_equal(second, np.array([4, 6], dtype=np.int32), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('frames', [
    [((1,),)],
    [((1,), (0,))],
    [((1,), (0,)), ((0, 1), (0,))],
    [((0, 1, 2), (0, 1, 2))],
], ids=['single', 'different-slots', 'first-contact-retires', 'empty'])
def test_current_c_dimensions(dtype, frames, monkeypatch):
    from tests.support.mujoco_reference import metrics

    model, _, sources, _ = build_witness()
    model.geom_condim[1:] = (6, 4, 3)
    layout = make_contact_layout(loader.put_model(model).cast(dtype))
    sources = sources[:len(frames[0])]
    for frame in frames:
        for source, lifted in zip(sources, frame, strict=True):
            source.qpos[:] = dtype(.03125)
            source.qpos[list(lifted)] = dtype(.5)
            mujoco.mj_forward(model, source)
            assert source.ncon == 3 - len(lifted)

        counts = [source.ncon for source in sources]
        groups = [_group(layout, sources, None, dim, fixed=dim) for dim in np.unique(layout.contact_dim)]
        forward, reverse = contact_group_slot_map(counts, layout.ncon_max, groups)
        packed = np.zeros((len(sources), max(counts)), dtype=np.int32)
        for env, source in enumerate(sources):
            packed[env, :source.ncon] = source.contact.dim
        fixed = contact_dim_to_slots(packed, forward, layout.contact_dim)
        actual = contact_dim_to_dense(fixed, reverse)

        count = metrics.check_array('ncon', [len(row) for row in actual], counts, 0, 0, dtype)
        assert count.ok, count.line()
        for env, (row, source) in enumerate(zip(actual, sources, strict=True)):
            dims = metrics.check_array('contact_dim', row[None], source.contact.dim[None], 0, 0, dtype)
            assert dims.ok, (env, dims.line())
