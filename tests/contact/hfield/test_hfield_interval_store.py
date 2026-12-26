from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from tests.contact.hfield.test_hfield_candidate_scatter import buffers
from tests.support import compiled

FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
SEGMENT = 'narrowphase_hfield_box'


def probe(group, capacity, intervals):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.hfield.hfield_interval_store import emit

    cx = _conv.Context(group)
    tables = [cx.temp(capacity, cols) for cols in (1, 3, 9)]
    locals_ = [cx.temp(sum(width for _, width in intervals), cols) for cols in (1, 1, 3, 9)]
    cursor = 0
    for start, width in intervals:
        emit(cx, *tables, (start, width), *(field.rows(cursor, width) for field in locals_))
        cursor += width
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(cand_dist, cand_pos, cand_frame, valid, dist, pos, frame):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for idx, field in enumerate((cand_dist, cand_pos, cand_frame, valid, dist, pos, frame)):
            nisa.dma_copy(dst=slots[idx], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for idx in range(3):
            out = nl.ndarray(shapes[idx], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def compare(source, intervals, valid, local, folder):
    import nki
    from tests.support import kernel_contract_checks as _testing

    count, capacity = source[0].shape
    env, row = np.nonzero(valid)
    ends = np.cumsum([width for _, width in intervals])
    prism = np.searchsorted(ends, row, side='right')
    offset = row - np.r_[0, ends][prism]
    want = scatter(*source, intervals, env, prism, offset, *(field[env, row] for field in local))
    if source[0].dtype == np.float64:
        return want
    group = (count + 127) // 128
    lanes = np.arange(group * 128) % count
    args = [field[lanes].reshape(128, group, field.shape[1], -1) for field in (*source, valid, *local)]
    kernel, peak = probe(group, capacity, intervals)
    if folder is None:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size
    got = {name: out.reshape(-1, *want[name].shape[1:])[:count] for name, out in zip(FIELDS, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, '*', got, want)
    for name in FIELDS:
        np.testing.assert_array_equal(got[name], want[name], strict=True, err_msg=name)
    return got


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('count,intervals', [(1, ((3, 3),)), (7, ((1, 2), (3, 3))), (129, ((1, 2), (3, 3)))])
def test_slots(count, intervals, compiled, tmp_path):
    source = buffers(count, 8, np.float32)
    width = sum(size for _, size in intervals)
    env, row = np.indices((count, width))
    valid = ((env % 5 != 1) & ((row + env) % 3 == 2)).astype(np.float32)
    local = tuple(field + 8192 for field in buffers(count, width, np.float32))
    for field in local:
        field[valid == 0] = np.nan
    compare(source, intervals, valid, local, tmp_path if compiled else None)


@pytest.mark.simulator
@pytest.mark.parametrize('dtype,compiled', [(np.float64, False), pytest.param(np.float32, False, marks=pytest.mark.simulator),
                                            pytest.param(np.float32, True, marks=pytest.mark.compiled)])
def test_c_contacts(dtype, compiled, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><custom><numeric name="max_contact_points" data="1"/></custom>
      <asset><hfield name="flat" nrow="2" ncol="2" size="1 1 1 .125"/></asset>
      <worldbody><geom type="hfield" hfield="flat"/><body><freejoint/>
      <geom type="box" size=".125 .125 .125"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    local = buffers(3, 4, dtype)
    valid = np.zeros((3, 4), dtype)
    references = []
    for env, (xpos, ypos) in enumerate(((.4, -.4), (-.4, .4), (.037, .037))):
        data = mujoco.MjData(mjm)
        data.qpos[:3] = np.asarray((xpos, ypos, .1), dtype=dtype)
        mujoco.mj_forward(mjm, data)
        assert data.ncon == (1, 1, 2)[env]
        records = {}
        for con in data.contact:
            slot = 2 * int(con.pos[0] > con.pos[1])
            assert slot not in records
            records[slot] = dict(contact_dist=con.dist, contact_pos=con.pos.copy(),
                                 contact_frame=con.frame.reshape(3, 3).copy())
            valid[env, slot] = 1
            local[0][env, slot], local[1][env, slot], local[2][env, slot] = records[slot].values()
        references.append(records)
    fields = compare(buffers(3, 4, dtype), ((0, 2), (2, 2)), valid, local, tmp_path if compiled else None)
    np.testing.assert_array_equal(fields['cand_dist'] < 0, [[0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]])
    result = assemble(make_contact_layout(model), make_contact_params(model), pair_hit=np.ones((3, 1), bool), **fields)
    testing.assert_fields(result, dict(ncon=[1, 1, 1], contact_overflow=[0, 0, 1]), 'contact_assemble', dtype=dtype)
    for env, records in enumerate(references):
        if env == 2:
            depths = [dtype(rec['contact_dist']) for rec in records.values()]
            assert depths[0] == depths[1]
        slot = result['contact_cand'][env, 0]
        assert slot in records
        if dtype == np.float64:
            assert slot == next(iter(records))
        want = records[slot]
        testing.assert_fields({key: result[key][env, 0] for key in want}, want, 'contact_assemble', dtype=dtype)
