"""Native cylinder cap model and options; observe the clipped contour before deduplication or hull4.
"""

from functools import lru_cache
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.native_cylinder_pair import reference as numpy_ref
from tests.runtime.test_cylinder_cap_mode_cardinality import XML
from tests.contact.core.test_narrowphase_sdf_reference import _cap_points

SEGMENT = 'narrowphase_cylinder_cylinder'
NAMES = ('cand_dist', 'cand_pos', 'cand_frame')
OFFSETS = {'coaxial': (0, 0, .55), 'tilted': (.15, -.087, .55), 'short': (.15, 0, .606),
           'primary': (0, 0, .55), 'separated': (0, 0, 1.)}
CASES = tuple(OFFSETS)


def contacts(model, state):
    mujoco.mj_collision(model, state)
    assert np.all(state.contact.geom == [0, 1])
    return (state.contact.dist.copy(), state.contact.pos.copy(), state.contact.frame.copy().reshape(-1, 3, 3))


@lru_cache
def fixture(case, dtype):
    model = mujoco.MjModel.from_xml_string(XML)
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.geom_rbound[:] = np.linalg.norm(model.geom_size[:, :2], axis=1)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    state = mujoco.MjData(model)
    state.qpos[:3] = OFFSETS[case]
    if case in ('short', 'tilted'):
        mujoco.mju_euler2Quat(state.qpos[3:], np.deg2rad([3, 1, 23]), 'xyz')
    mujoco.mj_kinematics(model, state)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    cap = contacts(model, state)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    main = contacts(model, state)
    if case == 'coaxial':
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        legacy = contacts(model, state)
        assert len(np.unique(legacy[1], axis=0)) == 5 and len(cap[0]) == 4
    pose = state.geom_xpos.astype(dtype), state.geom_xmat.astype(dtype).reshape(2, 3, 3), model.geom_size.astype(dtype)
    args = [field[geom] for geom in (0, 1) for field in pose]
    options = dict(ccd_tolerance=model.opt.ccd_tolerance, ccd_iterations=model.opt.ccd_iterations)
    primary = numpy_ref.native_cylinder_pair(*args, multiccd=False, **options)
    assert primary[0].sum() == len(main[0])
    inputs = [np.atleast_1d(field[0]).reshape(1, -1) for field in primary]
    inputs[0] = inputs[0].astype(np.int32)
    contour = np.empty((0, 3), dtype)
    origin = plane = direction = np.zeros(3, dtype)
    if case in ('tilted', 'coaxial', 'short'):
        with (patch.object(numpy_ref, '_pack', wraps=numpy_ref._pack) as pack,
              patch.object(numpy_ref, '_clip', wraps=numpy_ref._clip) as clip):
            cap_reference = numpy_ref.native_cylinder_pair(*args, **options)
        face, normals, *_ = clip.call_args.args
        polygon, length = numpy_ref._pack(*pack.call_args_list[16].args)
        contour = polygon[0, :length.item()]
        origin, plane, direction = face[0, 0], normals[0], -pose[1][1, :, 2]
        if case == 'short':
            assert len(contour) == len(cap[0]) == 3
        else:
            assert len(contour) > 4 and len(cap[0]) == 4
        if dtype == np.float64:
            assert_fields({name: field[cap_reference[0]] for name, field in zip(NAMES, cap_reference[1:], strict=True)},
                          dict(zip(NAMES, cap, strict=True)), SEGMENT, dtype=dtype)
            if case == 'coaxial':
                np.testing.assert_array_equal(cap_reference[2], cap[1])
    else:
        cap = tuple(field[:0] for field in cap)
        cap_reference = (primary[0] & False, *primary[1:])
    reference = tuple(tuple(field[result[0]] for field in result[1:]) for result in (primary, cap_reference))
    return (inputs, contour, (origin, plane, direction)), ((main, cap), reference)


def probe(group, width):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.narrowphase import native_cap_manifold as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    primary = [cx.temp(1, size, dtype) for size, dtype in
               ((1, nl.int32), (1, nl.float32), (3, nl.float32), (9, nl.float32))]
    contour, count = cx.temp(3, width), cx.temp(1, 1, nl.int32)
    geometry = [cx.temp(1, size) for size in (3, 3, 3, 1)]
    before = cx.live
    outputs = device.emit(cx, primary, contour, count, *geometry)
    assert cx.live == before + 4*group*(5*14+1) and cx.instructions['DMA'] == 0
    ports = tuple(tile.slot for tile in outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(valid, dist, pos, frame, contour, count, origin, plane, direction, margin):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, arg in enumerate((valid, dist, pos, frame, contour, count, origin, plane, direction, margin)):
            nisa.dma_copy(dst=slots[idx], src=arg)
        device.execute_ops(slots, ops)
        results = []
        for port in ports:
            result = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[port])
            results.append(result)
        return tuple(results)

    return kernel, cx


def compare(case, got, reference):
    from tests.support import kernel_contract_checks as _testing

    main, cap = reference
    valid, count, dist, pos, frame = got
    assert valid.dtype == count.dtype == np.int32
    mask = np.r_[bool(len(main[0])), np.arange(4) < len(cap[0])].astype(np.int32)
    expected = dict(cand_valid=mask, ncon=np.array(mask.sum(), np.int32))
    actual = dict(cand_valid=valid.reshape(5), ncon=count.reshape(()))
    fields = dist.reshape(5), pos.reshape(5, 3), frame.reshape(5, 3, 3)
    for field in fields:
        assert not field[mask == 0].any()
    targets = [np.zeros_like(field) for field in fields]
    if len(main[0]):
        for target, value in zip(targets, main, strict=True):
            target[0] = value[0]
    if len(cap[0]):
        stop = 1 + len(cap[0])
        positions = fields[1][1:stop]
        if case == 'coaxial':
            assert len(np.unique(fields[1], axis=0)) == 5
            cap = cap[0], _cap_points(cap[1], positions, float(np.float32(.2))), cap[2]
        orders = np.array(list(permutations(range(len(cap[0])))))
        order = orders[((cap[1][orders]-positions)**2).sum(axis=(1, 2)).argmin()]
        for target, value in zip(targets, cap, strict=True):
            target[1:stop] = value[order]
    expected.update(zip(NAMES, targets, strict=True))
    actual.update(zip(NAMES, fields, strict=True))
    _testing.assert_kernel_fields(SEGMENT, '*', actual, expected)
    return [np.abs(target-value).max() for target, value in zip(targets, fields, strict=True)]


@pytest.mark.parametrize('case', ['coaxial', 'tilted', 'short'])
def test_double_selection(case):
    fixture(case, np.float64)


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'compiled'), [(1, False), (7, False), (129, False),
                                                pytest.param(7, True, marks=pytest.mark.compiled),
                                                pytest.param(129, True, marks=pytest.mark.compiled)])
def test_local_records(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    group = (nenv+127)//128
    cases = [fixture(case, np.float32) for case in CASES]
    width = max(len(inputs[1]) for inputs, _ in cases)
    kernel, cx = probe(group, width)
    args = [np.zeros(shape, dtype=np.int32 if idx in (0, 5) else np.float32)
            for idx, shape in enumerate(cx.shapes[:10])]
    flat = [arg.reshape(-1, *arg.shape[2:]) for arg in args]
    flat[4][:] = 31.
    for env in range(nenv):
        (primary, contour, geometry), _ = cases[env % len(cases)]
        for arg, value in zip(flat[:4], primary, strict=True):
            arg[env] = value
        if not primary[0].item():
            for arg in flat[1:4]:
                arg[env] = 19.
        flat[4][env, :, :len(contour)] = contour.T
        flat[5][env] = len(contour)
        for arg, value in zip(flat[6:9], geometry, strict=True):
            arg[env] = value
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    rows = [field.reshape(-1, *field.shape[2:]) for field in result]
    errors = np.zeros(3)
    for env in range(nenv):
        which = env % len(cases)
        got = [field[env] for field in rows]
        mujoco_reference, reference = cases[which][1]
        errors = np.maximum(errors, compare(CASES[which], got, mujoco_reference))
        compare(CASES[which], got, reference)
    for field in rows:
        assert not field[nenv:].any()
