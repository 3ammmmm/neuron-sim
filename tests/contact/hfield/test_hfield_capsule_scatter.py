from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_capsule_pair import Contacts
from neuron_sim.contact.hfield.hfield_capsule_scatter.reference import scatter
from tests.contact.hfield.test_hfield_candidate_scatter import buffers
from tests.support.fixtures import assert_fields

INTERVALS = ((6, 2), (2, 3), (10, 1), (12, 2))
CAPACITY = 15
FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')


def probe(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.hfield.hfield_capsule_scatter import kernel as _hfield_capsule_scatter

    cx = _conv.Context(group)
    tables = [cx.temp(CAPACITY, cols) for cols in (1, 3, 9)]
    records = [cx.temp(len(INTERVALS), cols) for cols in (1, 1, 3, 9)]
    _hfield_capsule_scatter.emit(cx, *tables, INTERVALS, *records)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(cand_dist, cand_pos, cand_frame, keep, dist, pos, frame):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for idx, field in enumerate((cand_dist, cand_pos, cand_frame, keep, dist, pos, frame)):
            nisa.dma_copy(dst=slots[idx], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for idx in range(3):
            out = nl.ndarray(shapes[idx], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('nenv,patterns', [(1, ((0, 3),)), (1, ((),)), (7, ((2,), (1, 3), ())),
                                          (129, ((1, 3), (0,), (), (2,)))],
                         ids=['first-last', 'zero', 'mixed', 'two-groups'])
def test_source_slots(nenv, patterns, compiled, tmp_path):
    import nki
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    tables = buffers(nenv, CAPACITY, np.float32)
    payload = tuple(field + 8192 for field in buffers(nenv, len(INTERVALS), np.float32))
    keep = np.zeros((nenv, len(INTERVALS)), bool)
    for env in range(nenv):
        keep[env, list(patterns[env % len(patterns)])] = True
    for field in payload:
        field[~keep] = np.nan
    records = Contacts(keep, np.zeros((*keep.shape, 2), np.int32), *payload)
    want = scatter(*tables, INTERVALS, records)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, field.shape[1], -1) for field in (*tables, keep.astype('f4'), *payload)]
    kernel, peak = probe(group)
    assert peak <= _conv.CAPACITY
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    got = {name: out.reshape(-1, *want[name].shape[1:])[:nenv] for name, out in zip(FIELDS, outputs, strict=True)}
    active = np.zeros_like(tables[0], dtype=bool)
    active[:, [6, 2, 10, 12]] = keep
    reserved = [2, 3, 4, 6, 7, 10, 12, 13]
    np.testing.assert_array_equal(got['cand_dist'][:, reserved] != CONTACT_INACTIVE_DIST, active[:, reserved])
    _testing.assert_kernel_fields('narrowphase_hfield_capsule', '*', got, want)
    for name in FIELDS:
        np.testing.assert_array_equal(got[name], want[name], strict=True, err_msg=name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('retained', [
    [[(2, 9)]],
    [[(1, 4), (3, 7)]],
    [[]],
    [[(2, 9)], [(0, 1), (3, 7)]],
], ids=['nonzero-first', 'nonadjacent', 'empty', 'different-envs'])
def test_source_intervals(dtype, retained):
    nenv = len(retained)
    intervals = [(1, 2), (4, 2), (9, 3), (7, 1)]
    tag = np.arange(1, 1 + nenv * 4, dtype=dtype).reshape(nenv, 4)
    before = dict(cand_dist=-tag, cand_pos=tag[..., None] * 4 + np.arange(3, dtype=dtype),
                  cand_frame=tag[..., None, None] * 16 + np.arange(9, dtype=dtype).reshape(3, 3))
    marker = np.arange(100, 100 + nenv * 13, dtype=dtype).reshape(nenv, 13)
    buffers = dict(cand_dist=-marker, cand_pos=np.repeat(marker[..., None], 3, axis=-1),
                   cand_frame=np.tile(marker[..., None, None], (1, 1, 3, 3)))
    valid = np.zeros_like(tag, dtype=bool)
    active = np.zeros_like(marker, dtype=bool)
    reserved = [1, 2, 4, 5, 7, 9, 10, 11]
    want = {name: field.copy() for name, field in buffers.items()}
    for name, field in want.items():
        field[:, reserved] = CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0
    for env, labels in enumerate(retained):
        for prism, slot in labels:
            valid[env, prism] = True
            active[env, slot] = True
            for name in want:
                want[name][env, slot] = before[name][env, prism]

    records = Contacts(valid, np.broadcast_to([0, 1], (*valid.shape, 2)),
                       before['cand_dist'], before['cand_pos'], before['cand_frame'])
    got = scatter(**buffers, intervals=intervals, records=records)
    np.testing.assert_array_equal(got['cand_dist'][:, reserved] != CONTACT_INACTIVE_DIST, active[:, reserved])
    for name in want:
        np.testing.assert_array_equal(got[name][~active], want[name][~active], strict=True)
    if active.any():
        assert_fields({name: got[name][active] for name in want}, {name: field[active] for name, field in want.items()},
                      'narrowphase_hfield_capsule', dtype=dtype)
