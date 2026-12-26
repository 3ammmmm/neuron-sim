import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_contact_import_frame import FIELDS, _model, _source

BASE = ('contact_cand', 'contact_geom', 'contact_friction', 'contact_solref', 'contact_solimp')
OUTPUTS = ('ncon', 'contact_cand', *('contact_' + field for field in FIELDS))


def _probe(group, layout_dim, records):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import scatter_contact_record as scatter

    cx = _conv.Context(group)
    slots = len(layout_dim)
    inputs = [cx.temp(1, slots, nl.int32), cx.temp(1, records, nl.int32), cx.temp(1, slots, nl.int32),
              cx.temp(slots, 2, nl.int32), *(cx.temp(slots, width) for width in (5, 2, 5)),
              cx.temp(records, 2, nl.int32), *(cx.temp(records, width) for width in (1, 3, 9, 5, 2, 5, 1)),
              cx.temp(1, records, nl.int32), cx.temp(1, records, nl.int32)]
    borrowed = cx.live
    results = scatter.emit(cx, *inputs, layout_dim)
    targets = tuple(tile.slot for tile in results)
    for tile in results:
        cx.release(tile)
    assert cx.live == borrowed and all(tile.slot not in cx.free for tile in inputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(inverse, forward, cand, pairs, base_friction, base_ref, base_imp, geom, dist, pos, frame,
               friction, solref, solimp, margin, dim, address):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((inverse, forward, cand, pairs, base_friction, base_ref, base_imp, geom,
                                        dist, pos, frame, friction, solref, solimp, margin, dim, address)):
            nisa.dma_copy(dst=tiles[index], src=source)
        scatter.execute_ops(tiles, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel, shapes[:len(inputs)], cx.peak


def _frame(model, nenv, step, full_to_empty):
    rows, inverse, forward = [], [], []
    for env in range(nenv):
        if full_to_empty:
            if step:
                missing, slots, records = (0, 1, 2), [-1] * 3, [-1] * 3
            else:
                missing = ()
                slots, records = ([1, 2, 0], [2, 0, 1]) if env % 2 else ([2, 0, 1], [1, 2, 0])
        elif env % 2:
            missing, slots, records = (1,), [-1, 1, 0], [2, 1]
        elif step:
            missing, slots, records = (0, 1), [0, -1, -1], [0, -1]
        else:
            missing, slots, records = (0,), [1, -1, 0], [2, 0]
        source = _source(model, env % 5, step, missing)
        fields = {field: getattr(source.contact, field).copy() for field in FIELDS}
        if not step and not full_to_empty:
            for field, values in fields.items():
                assert not np.array_equal(*values), field
        rows.append(fields)
        inverse.append(slots)
        forward.append(records)
    return rows, np.array(inverse, np.int32), np.array(forward, np.int32)


def _packed(rows, field, capacity):
    sample = rows[0][field]
    dtype = np.float32 if sample.dtype.kind == 'f' else np.int32
    packed = np.full((len(rows), capacity, *sample.shape[1:]), -37, dtype)
    for dest, row in zip(packed, rows, strict=True):
        dest[:len(row[field])] = row[field]
    return packed


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('nenv', 'full_to_empty'), [(1, False), (7, False), (129, False), (2, True)],
                         ids=['middle-hole', 'different-maps', 'retirement', 'full-to-empty'])
def test_scatter_record(nenv, full_to_empty, compiled, tmp_path, monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm = _model()
    model = loader.put_model(mjm)
    template = loader.make_data(model, nenv, np.float32)
    candidates = np.tile(np.array([2, 0, 1], np.int32), (nenv, 1))
    candidates[1::2] = [1, 2, 0]
    layout_dim = make_contact_layout(model).contact_dim
    group = (nenv + 127) // 128
    capacity = 3 if full_to_empty else 2
    kernel, shapes, _ = _probe(group, layout_dim, capacity)
    lanes = np.arange(128 * group) % nenv
    tolerance = metrics.Tolerances.load()
    for step in range(2):
        rows, inverse, forward = _frame(mjm, nenv, step, full_to_empty)
        template = template.replace(contact_cand=candidates)
        reference, address = contact_import_frame(template, rows, inverse, forward, layout_dim)
        expected = {name: getattr(reference, name) for name in OUTPUTS[:-1]}
        expected[OUTPUTS[-1]] = address
        args = [inverse, forward, *(getattr(template, name) for name in BASE),
                *(_packed(rows, field, capacity) for field in FIELDS)]
        folder = tmp_path / str(step)
        folder.mkdir()
        outputs = _run(kernel, [arg[lanes].reshape(shape) for arg, shape in zip(args, shapes, strict=True)],
                       compiled, folder)
        got = {}
        for name, out in zip(OUTPUTS, outputs, strict=True):
            want = expected[name][lanes]
            values = out.reshape(want.shape)
            np.testing.assert_array_equal(values, want, strict=True, err_msg=name)
            got[name] = values[:nenv]
        testing.assert_fields(got, expected, 'contact_assemble', dtype=np.float32)
        for field in FIELDS:
            name = 'contact_' + field
            actual, original = [], []
            for env, row in enumerate(rows):
                for index, pair in enumerate(row['geom']):
                    slot, = np.flatnonzero(candidates[env] == pair[1] - 1)
                    actual.append(got[name][env, slot])
                    original.append(row[field][index])
            if not original:
                continue
            actual = np.asarray(actual)
            limits = (0, 0) if actual.dtype.kind == 'i' else tolerance.lookup('contact_assemble', name, 'kernel')
            check = metrics.check_array(name, actual, np.asarray(original).reshape(actual.shape), *limits, np.float32)
            assert check.ok, check.line()
        template = template.replace(**{name: got[name] for name in OUTPUTS[:-1]})
