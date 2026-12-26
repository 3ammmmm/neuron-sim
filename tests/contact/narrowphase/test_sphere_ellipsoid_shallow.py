"""Native convex sphere–ellipsoid query outside the ellipsoid: the reference, then the kernel simulated and compiled.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.sphere_ellipsoid_contacts import contacts
from neuron_sim.types import DisableBit, Option


def _case(dtype, count, iterations, monkeypatch):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="ellipsoid" type="ellipsoid" size=".5 .3 .2"/>
      <body><freejoint/><geom name="sphere" size=".1"/></body></worldbody>
      <contact><pair geom1="sphere" geom2="ellipsoid"/></contact></mujoco>''')
    model.geom_size[:] = model.geom_size.astype(dtype)
    radius, size = dtype(model.geom_size[1, 0]), model.geom_size[0].astype(dtype)
    model.opt.ccd_iterations = iterations
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    opt = Option(ccd_iterations=iterations, ccd_tolerance=model.opt.ccd_tolerance)
    segment = segments.get('narrowphase_sphere_ellipsoid')
    seg = segments.tolerance_key(segment, mjm=model)
    normal = np.array([.6, 0, .8], dtype)
    grazing = size**2 * normal / np.linalg.norm(size * normal) + dtype(.099) * normal
    offsets = np.array([[.43, .18, .05], [.55, 0, 0], [0, -.34, 0], [0, 0, .23],
                        [.8, 0, 0], [.61, 0, 0], [.11, -.08, .06], [0, 0, 0],
                        [0, 0, size[2] + dtype(.5e-6)], grazing], dtype=dtype)
    rows = np.arange(count) % len(offsets)
    origins = np.array([.125, -.25, .5], dtype) + (rows % 4)[:, None].astype(dtype) * dtype(.125)
    rotations = np.tile(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype), (count, 1, 1))
    rotations[1::2] = [[1, 0, 0], [0, .8, -.6], [0, .6, .8]]
    centers = origins + np.matvec(rotations, offsets[rows])
    margins = np.where(rows == 5, .02, 0).astype(dtype)
    applicable = (rows < 6) | (rows == 9)
    valid = np.zeros(count, np.int32)
    data = mujoco.MjData(model)
    expected = []
    for index in np.flatnonzero(applicable):
        data.qpos[:3] = centers[index]
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[0] = origins[index]
        data.geom_xmat[0] = rotations[index].ravel()
        model.pair_margin[0] = margins[index]
        mujoco.mj_collision(model, data)
        valid[index] = data.ncon
        expected.append({'contact': mjref.contacts(model, data)})
        if data.ncon:
            np.testing.assert_array_equal(data.contact[0].geom, [1, 0])
    np.testing.assert_array_equal(valid[rows != 9], np.isin(rows[rows != 9], [1, 2, 3, 5]
                                                            + ([0] if iterations > 1 else [])))
    if iterations >= 35:
        assert np.all(valid[rows == 9])
    names = ('contact_dist', 'contact_pos', 'contact_frame')
    reference = {name: np.concatenate([env['contact'][name.removeprefix('contact_')] for env in expected])
                 for name in names}
    reference['contact_frame'] = reference['contact_frame'].reshape(-1, 3, 3)
    storage = (np.empty(count, dtype), np.empty((count, 3), dtype), np.empty((count, 3, 3), dtype))
    for margin in np.unique(margins[applicable]):
        select = applicable & (margins == margin)
        numpy_ref = contacts(radius, size, centers[select], origins[select], rotations[select], opt, margin)
        assert_fields({'ncon': numpy_ref[0]}, {'ncon': valid[select]}, seg, dtype=dtype)
        for dest, source in zip(storage, numpy_ref[1:], strict=True):
            dest[select] = source
    numpy_ref = {name: field[valid.astype(bool)] for name, field in zip(names, storage, strict=True)}
    assert_fields(numpy_ref, reference, seg, dtype=dtype)
    inputs = (np.full(count, radius, dtype), np.tile(size, (count, 1)), centers, origins, rotations, margins)
    case = runner.Case(seg=segment, key=seg, model='*', xml='single_pair', variant='', nenv=len(expected),
                       seed=0, group=1, nstep=1, mjm_e=model, mjm_r=model, inputs=[], expected=expected, extras={})
    return inputs, opt, case, applicable, valid, reference, numpy_ref


@pytest.mark.parametrize('iterations', [1, 7, 35])
def test_double_reference(iterations, monkeypatch):
    _case(np.float64, 10, iterations, monkeypatch)


@pytest.mark.simulator
@pytest.mark.parametrize('count,iterations', [(1, 7), (7, 1), (129, 7), (10, 35)])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_shallow(count, iterations, compiled, monkeypatch, tmp_path):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_shallow as shallow
    from tests.support import kernel_contract_checks as _testing

    inputs, opt, case, applicable, valid, reference, numpy_ref = _case(np.float32, count, iterations, monkeypatch)
    from tests.support.mujoco_reference import kernel_compare

    seg = case.key
    group = (count + 127) // 128
    kernel = shallow.build(SimpleNamespace(opt=opt), group)
    lanes = np.arange(128 * group) % count
    args = [value[lanes].reshape(shape) for value, shape in zip(inputs, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    supported, hit, dist, pos, frame = [field.reshape(128 * group, -1)[:count] for field in result]
    _testing.assert_kernel_fields(seg, '*', {'applicable': supported[:, 0], 'ncon': hit[:, 0]},
                                  {'applicable': applicable, 'ncon': valid})
    select = valid.astype(bool)
    got = dict(contact_dist=dist[select, 0], contact_pos=pos[select], contact_frame=frame[select].reshape(-1, 3, 3))
    _testing.assert_kernel_fields(seg, '*', got, numpy_ref)
    assert_fields(got, reference, seg, dtype=np.float32)
    margin = inputs[-1][applicable, None]
    exchange = dict(contact_dist=np.where(hit[applicable] != 0, dist[applicable], margin),
                    contact_pos=pos[applicable], contact_frame=frame[applicable], contact_includemargin=margin,
                    contact_geom=np.tile([1, 0], (case.nenv, 1, 1)))
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    results = kernel_compare.runner.compare(case, exchange, table, 'float32', 'float32')
    assert all(item.ok for item in results), [item.line() for item in results if not item.ok]


@pytest.mark.simulator
def test_no_legacy_fallback():
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_shallow as shallow

    with pytest.raises(NotImplementedError, match='libccd'):
        shallow.build(SimpleNamespace(opt=Option(disableflags=DisableBit.NATIVECCD)))


@pytest.mark.simulator
def test_resident_pair_rows():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_shallow as shallow

    cx = _conv.Context(2)
    inputs = [cx.temp(3, width) for width in (1, 3, 3, 3, 9)]
    baseline = cx.live
    outputs = shallow.emit(cx, *inputs, Option(ccd_iterations=4))
    assert [tile.shape for tile in outputs] == [(3, width) for width in (1, 1, 1, 3, 9)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == baseline and all(tile.slot not in cx.free for tile in inputs)
    assert cx.instructions['DMA'] == 0
