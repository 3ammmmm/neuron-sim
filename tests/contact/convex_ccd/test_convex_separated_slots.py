from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_narrowphase_convex_convex import _boxes

FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')


def _probe(group, margins):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.convex_ccd import convex_separated_slots as _convex_separated_slots

    cx = _conv.Context(group)
    inputs = [cx.temp(len(margins), width) for width in (1, 3, 9)]
    outputs = []
    for pair, margin in enumerate(margins):
        records = [field.rows(pair, 1) for field in inputs]
        outputs.extend(_convex_separated_slots.emit(cx, *records, margin))
    indices = tuple(field.slot for field in outputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(depth, pos, frame):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((depth, pos, frame)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in indices:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def _case(count):
    mjm = _boxes(extra_geoms='<geom type="mesh" mesh="cube" pos="12 0 0" margin="1.75"/>')
    state = mujoco.MjData(mjm)
    state.qpos[:3] = [.25, 0, 5]
    mujoco.mj_kinematics(mjm, state)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [state] * count, model, np.float32)
    ((first, _second, slots, *_geometry, margins),) = tables(model.cast(np.float32))
    moved = data.geom_xpos.copy()
    moved[-1, first[0]] = [20, 1, 0]
    return model, (data, data.replace(geom_xpos=moved)), slots, margins


def _run(model, data, slots, margins, group, folder):
    import nki
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.candidates(model, data)
    count, pairs = data.nenv, len(slots)
    want = {key: getattr(expected, key)[:, slots.ravel()] for key in FIELDS}
    assert (expected.cand_dist[:, slots[:, 0]] > margins).all()
    lanes = np.arange(128 * group) % count
    args = [getattr(expected, key)[:, slots[:, 0]][lanes].reshape(128, group, pairs, -1) for key in FIELDS]
    kernel, peak = _probe(group, margins)
    if folder is None:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        from tests.support import compiled

        folder.mkdir()
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size
    got = {key: np.concatenate(outputs[index::3], axis=2).reshape(-1, *want[key].shape[1:])[:count]
           for index, key in enumerate(FIELDS)}
    _testing.assert_kernel_fields(numpy_ref.BINDING.segment, 'convex', got, want)
    for key in FIELDS:
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)
    return got


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_separated_slots(count, compiled, tmp_path):
    model, snapshots, slots, margins = _case(count)
    group = (count + 127) // 128
    before, after = [_run(model, data, slots, margins, group, tmp_path / str(index) if compiled else None)
                     for index, data in enumerate(snapshots)]
    for key in FIELDS:
        np.testing.assert_array_equal(before[key][:-1], after[key][:-1])
        assert np.any(before[key][-1] != after[key][-1]), key
        assert np.any(before[key][0, :4] != before[key][0, 4:]), key
