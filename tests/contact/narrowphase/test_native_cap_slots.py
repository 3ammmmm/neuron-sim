"""Check the fused cap-to-candidate writer before contact assembly or compaction.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_cylinder_cylinder.reference import candidates
from tests.contact.narrowphase.test_native_cap_manifold import CASES, NAMES, OFFSETS, SEGMENT, fixture
from tests.contact.core.test_native_cap_slots_reference import _scene
from tests.contact.core.test_narrowphase_sdf_reference import _cap_points


def _layout(dtype):
    mjm = _scene(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    geom = mjm.geom('base').id, mjm.geom('tip').id
    (pair, start, width), = layout.candidates[(*sorted(geom), mjm.pair('cap').dim.item())]
    assert width == 4 and 0 < start < start + width < layout.ncand
    return mjm, model, layout, pair, (start, width)


def _probe(group, width, capacity, interval, include):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.narrowphase import native_cap_slots as _native_cap_slots
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    primary = [cx.temp(1, cols, dtype) for cols, dtype in
               ((1, nl.int32), (1, nl.float32), (3, nl.float32), (9, nl.float32))]
    contour, count = cx.temp(3, width), cx.temp(1, 1, nl.int32)
    geometry = [cx.temp(1, cols) for cols in (3, 3, 3, 1)]
    tables = [cx.temp(capacity, cols) for cols in (1, 3, 9)]
    before = cx.live
    _native_cap_slots.emit(cx, *tables, interval, primary, contour, count, *geometry, includemargin=include)
    assert cx.live == before and cx.instructions['DMA'] == 0
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = tuple(table.slot for table in tables)

    @nki.jit
    def kernel(valid, dist, pos, frame, ring, length, origin, plane, direction, margin, cd, cp, cf):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        inputs = (valid, dist, pos, frame, ring, length, origin, plane, direction, margin, cd, cp, cf)
        for idx, arg in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=arg)
        _native_cap_slots.execute_ops(slots, ops)
        outputs = []
        for port in ports:
            result = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[port])
            outputs.append(result)
        return tuple(outputs)

    return kernel, cx


def _compare(mjm, geom, case, actual, records, include, dtype):
    from tests.support.mujoco_reference import metrics

    depth, pos, frame = records
    size = len(depth)
    valid = actual[0] < include
    np.testing.assert_array_equal(valid, np.arange(4) < size)
    order = np.arange(4)
    if size:
        if case == 'coaxial' and dtype == np.float32:
            pos = _cap_points(pos, actual[1][valid], mjm.geom_size[geom[0], 0])
        def contact(distance, points):
            return dict(dist=distance, pos=points, geom=np.tile(geom, (len(points), 1)),
                        includemargin=np.full(len(points), include))
        pairs, excused, problems = metrics.boundary_align(mjm, contact(depth, pos), contact(*actual[:2]),
                                                         np.dtype(dtype).name)
        assert len(pairs) == size and not excused and not problems
        reference, measured = np.array(pairs).T
        order[reference] = measured
    got = {name: field[order] for name, field in zip(NAMES, actual, strict=True)}
    want = {name: np.full_like(field, CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
            for name, field in got.items()}
    for name, field in zip(NAMES, (depth, pos, frame), strict=True):
        want[name][:size] = field
        np.testing.assert_array_equal(got[name][size:], want[name][size:])
    if dtype == np.float64:
        testing.assert_fields(got, want, SEGMENT, dtype=dtype)
    else:
        from tests.support import kernel_contract_checks as _testing

        _testing.assert_kernel_fields(SEGMENT, '*', got, want)
    return [np.abs(got[name]-want[name]).max() for name in NAMES]


@pytest.mark.parametrize('case', ['coaxial', 'tilted', 'short', 'separated'])
def test_double_candidates(case, monkeypatch):
    mjm, model, layout, pair, (start, width) = _layout(np.float64)
    state = mujoco.MjData(mjm)
    state.qpos[:3] = OFFSETS[case]
    if case in ('tilted', 'short'):
        mujoco.mju_euler2Quat(state.qpos[3:], np.deg2rad([3, 1, 23]), 'xyz')
    mujoco.mj_kinematics(mjm, state)
    data = loader.make_data(model, 1, np.float64)
    data.geom_xpos[0] = state.geom_xpos
    data.geom_xmat[0] = state.geom_xmat.reshape(-1, 3, 3)
    data.pair_hit[0, pair] = True
    got = candidates(model, data)
    mujoco.mj_collision(mjm, state)
    geom = layout.pair_geom[pair]
    assert np.all(state.contact.geom == geom)
    _compare(mjm, geom, case, [getattr(got, name)[0, start:start+width] for name in NAMES],
             (state.contact.dist, state.contact.pos, state.contact.frame.reshape(-1, 3, 3)),
             make_contact_params(model).includemargin[start], np.float64)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_native_cap_slots(nenv, compiled, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm, model, layout, pair, interval = _layout(np.float32)
    start, width = interval
    stop = start + width
    params = make_contact_params(model)
    include = params.includemargin[start]
    cases = [fixture(case, np.float32) for case in CASES]
    ring_width = max(len(inputs[1]) for inputs, _ in cases)
    kernel, cx = _probe((nenv+127)//128, ring_width, layout.ncand, interval, include)
    args = [np.zeros(shape, np.int32 if idx in (0, 5) else np.float32) for idx, shape in enumerate(cx.shapes[:13])]
    flat = [arg.reshape(-1, *arg.shape[2:]) for arg in args]
    for table in flat[10:]:
        table[:] = -1 - np.arange(table.size).reshape(table.shape)
    flat[4][:] = 31.
    flat[9][:] = params.margin[start] + params.gap[start]
    for env in range(nenv):
        (primary, ring, geometry), _ = cases[env % len(cases)]
        for arg, value in zip(flat[:4], primary, strict=True):
            arg[env] = value
        flat[4][env, :, :len(ring)] = ring.T
        flat[5][env] = len(ring)
        for arg, value in zip(flat[6:9], geometry, strict=True):
            arg[env] = value
    neighbors = np.r_[0:start, stop:layout.ncand]
    before = [table[:, neighbors].copy() for table in flat[10:]]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    rows = [field.reshape(-1, layout.ncand, *tail) for field, tail in zip(result, [(), (3,), (3, 3)], strict=True)]
    for table, snapshot in zip(rows, before, strict=True):
        np.testing.assert_array_equal(table[:, neighbors].reshape(snapshot.shape), snapshot)
    for table, fill in zip(rows, (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
        np.testing.assert_array_equal(table[nenv:, start:stop], fill)
    errors = np.zeros((2, 3))
    for env in range(nenv):
        which = env % len(cases)
        actual = [table[env, start:stop] for table in rows]
        for idx, (main, cap) in enumerate(cases[which][1]):
            records = main if CASES[which] == 'primary' else cap
            errors[idx] = np.maximum(errors[idx], _compare(mjm, layout.pair_geom[pair], CASES[which], actual,
                                                           records, include, np.float32))
