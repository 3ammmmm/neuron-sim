"""Single-slot legacy sphere–ellipsoid kernel against the reference query and MuJoCo C contacts.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.sphere_ellipsoid_libccd import sphere_ellipsoid_libccd

SEGMENT = 'narrowphase_sphere_ellipsoid'
NAMES = ('contact_dist', 'contact_pos', 'contact_frame')


def _case(count):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    margin = float(np.float32(.023)) if count == 7 else 0.
    iterations = 3 if count == 1 else 35
    axes = '.48 .3 .23' if count == 1 else '.5 .32 .2'
    xml = f'''<mujoco><option ccd_iterations="{iterations}"><flag nativeccd="disable"/></option>
      <worldbody><geom name="ball" type="sphere" size=".125"/>
      <body><freejoint/><geom name="oval" type="ellipsoid" size="{axes}"/></body></worldbody>
      <contact><pair geom1="ball" geom2="oval" margin="{margin}"/></contact></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    model.geom_size[:] = model.geom_size.astype(np.float32)
    model.opt.ccd_tolerance = np.float32(model.opt.ccd_tolerance)
    centers = [(.36, .18, .09), (.71, 0, 0), (.64, 0, 0), (0, 0, -.29), (.38, -.19, .13),
               (.55, 0, 0), (.55, 0, 0), (0, 0, 0), (.625, 0, 0),
               (0, 0, .32499998807907104), (0, 0, .32500001788139343)]
    angles = {0: (.1, -.24, .49), 6: (0., 1.4, 0.)}
    rng = np.random.default_rng(103)
    expected = []
    for env in range(count):
        data = mujoco.MjData(model)
        if env < len(centers):
            offset, rotation = centers[env], angles.get(env, (0., 0., 0.))
        else:
            offset = rng.uniform(-.15, .15, 3) if env % 5 else (.8, 0, 0)
            rotation = rng.uniform(-2, 2, 3)
        data.qpos[:3] = offset
        mujoco.mju_euler2Quat(data.qpos[3:], np.array(rotation), 'xyz')
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[:] = (data.geom_xpos + (env // 9 * .015625, 0., 0.)).astype(np.float32)
        data.geom_xmat[:] = data.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, data)
        state = data.geom_xpos.copy(), data.geom_xmat.copy()
        expected.append(dict(contact=mjref.contacts(model, data), xstate=state))
    segment = segments.get(SEGMENT)
    key = segments.tolerance_key(segment, mjm=model)
    case = runner.Case(seg=segment, key=key, model='*', xml=xml, variant='', nenv=count,
                       seed=103, group=1, nstep=1, mjm_e=model, mjm_r=model, inputs=[], expected=expected, extras={})
    columns = zip(*(row['xstate'] for row in expected), strict=True)
    centers, matrices = (np.array(values, np.float32) for values in columns)
    return case, centers, matrices


def _reference(case, centers, matrices, dtype):
    model = case.mjm_r
    pos = centers.astype(dtype)
    mat = matrices.astype(dtype).reshape(-1, 2, 3, 3)
    sizes = model.geom_size.astype(dtype)
    valid, *fields = sphere_ellipsoid_libccd(pos[:, 0], mat[:, 0], sizes[0], pos[:, 1], mat[:, 1], sizes[1],
                                             margin=dtype(model.pair_margin[0]),
                                             ccd_iterations=model.opt.ccd_iterations,
                                             ccd_tolerance=dtype(model.opt.ccd_tolerance))
    np.testing.assert_array_equal(valid, [len(row['contact']['dist']) for row in case.expected])
    return valid, dict(zip(NAMES, fields, strict=True))


def _check(case, valid, fields, level):
    from tests.support.mujoco_reference import kernel_compare

    counts = np.array([len(row['contact']['dist']) for row in case.expected], np.int32)
    assert_fields({'ncon': valid}, {'ncon': counts}, SEGMENT, dtype=np.float32)
    selected = valid.astype(bool)
    for value in fields.values():
        np.testing.assert_array_equal(value[~selected], 0.)
    fields = {name: value.copy() for name, value in fields.items()}
    for index in np.flatnonzero(selected):
        row = case.expected[index]
        centers, matrices = row['xstate']
        if np.array_equal(centers[0], centers[1]) and np.array_equal(matrices[1], np.eye(3).ravel()):
            if fields['contact_frame'][index, 0, 0] * row['contact']['frame'][0, 0] < 0:
                half_turn = np.array([-1., 1., -1.])
                point = fields['contact_pos'][index]
                point[:] = centers[0] + (point - centers[0]) * half_turn
                fields['contact_frame'][index] *= half_turn
    margin = np.full((case.nenv, 1), case.mjm_r.pair_margin[0], np.float32)
    exchange = dict(contact_dist=np.where(selected[:, None], fields['contact_dist'][:, None], margin),
                    contact_pos=fields['contact_pos'][:, None], contact_frame=fields['contact_frame'][:, None],
                    contact_includemargin=margin, contact_geom=np.tile([0, 1], (case.nenv, 1, 1)))
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    results = kernel_compare.runner.compare(case, exchange, table, level, 'float32')
    assert all(item.ok for item in results), [item.line() for item in results if not item.ok]
    want = {name: np.concatenate([row['contact'][name.removeprefix('contact_')] for row in case.expected])
            .reshape(value[selected].shape) for name, value in fields.items()}
    assert_fields({name: value[selected] for name, value in fields.items()}, want, case.key, dtype=np.float32)
    return fields


def _run(case, centers, matrices, compiled, directory):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_legacy as legacy
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from tests.support import compiled as compiler

    kernel = legacy.build(loader.put_model(case.mjm_r).cast(np.float32))
    assert kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for start in range(0, case.nenv, 128):
        lanes = np.arange(start, start + 128)
        lanes[lanes >= case.nenv] = 0
        args = [value[lanes].reshape(shape) for value, shape in zip((centers, matrices), kernel.shapes, strict=True)]
        if compiled:
            art = directory / str(start)
            art.mkdir()
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(art),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        for field, width, dtype in zip(result, (1, 1, 3, 9), (np.int32, *([np.float32] * 3)), strict=True):
            assert field.shape == (128, 1, 1, width) and field.dtype == dtype
        batches.append(result)
    valid, dist, point, frame = [np.concatenate(parts)[:case.nenv] for parts in zip(*batches, strict=True)]
    return valid.ravel(), dict(contact_dist=dist.ravel(), contact_pos=point.reshape(-1, 3),
                               contact_frame=frame.reshape(-1, 3, 3))


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_legacy_pair(count, compiled, monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    case, centers, matrices = _case(count)
    valid64, double = _reference(case, centers, matrices, np.float64)
    for name in NAMES:
        expected = np.concatenate([row['contact'][name.removeprefix('contact_')] for row in case.expected])
        np.testing.assert_array_equal(double[name][valid64], expected.reshape(double[name][valid64].shape))
    mask, numpy_ref = _reference(case, centers, matrices, np.float32)
    numpy_ref = _check(case, mask, numpy_ref, 'float32')
    valid, fields = _run(case, centers, matrices, compiled, tmp_path)
    level = 'kernel' if compiled else 'float32'
    fields = _check(case, valid, fields, level)
    _testing.assert_kernel_fields(case.key, '*', fields, numpy_ref)
    if count >= 7:
        assert valid[5] and not valid[6]
        wrong = valid.copy()
        wrong[6] = valid[5]
        with pytest.raises(AssertionError, match='ncon'):
            _check(case, wrong, fields, level)
    if count > 128:
        np.testing.assert_array_equal(valid[9:11], [1, 0])
        alternate = {name: value.copy() for name, value in fields.items()}
        alternate['contact_frame'][7] *= [-1., 1., -1.]
        with pytest.raises(AssertionError, match='contact_pos'):
            _check(case, valid, alternate, level)
        alternate['contact_pos'][7] *= [-1., 1., -1.]
        _check(case, valid, alternate, level)
        mixed = {name: value.copy() for name, value in fields.items()}
        for value in mixed.values():
            value[128] = value[0]
        with pytest.raises(AssertionError, match='contact_'):
            _check(case, valid, mixed, level)


@pytest.mark.simulator
def test_emit_ownership():
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_legacy as legacy
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(2)
    poses = cx.temp(2, 3), cx.temp(2, 9)
    baseline = cx.live
    outputs = legacy.emit(cx, *poses, ((.125,), (.5, .32, .2)), 1e-6, 35)
    assert [tile.shape for tile in outputs] == [(1, width) for width in (1, 1, 3, 9)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == baseline and all(tile.slot not in cx.free for tile in poses)
    assert not cx.instructions['DMA']
