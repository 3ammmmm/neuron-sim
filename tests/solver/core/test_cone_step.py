"""Closed-form and MuJoCo checks of the cone step reference, then the kernel against the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.cone_step import static as contract
from neuron_sim.solver.core.cone_step import reference as cone_step
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.core.cone_step.static import BINDING
from neuron_sim.solver.core.cone_step import reference as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(scope='module')
def reference():
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    yield metrics, mjref


def _scene(dims, cone='elliptic', solver='Newton', cap=False):
    bodies = ''.join(f'''
      <body pos="{index} 0 .1171875"><freejoint/>
        <geom size=".125" mass="1" condim="{dim}" priority="1" contype="0" conaffinity="1"
              friction="{.5 + index / 8} .25 .125"/>
      </body>''' for index, dim in enumerate(dims))
    limit = '<custom><numeric name="max_contact_points" data="1"/></custom>' if cap else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="{solver}" cone="{cone}" jacobian="dense"><flag island="disable"/></option>
      <worldbody><geom type="plane" size="0 0 .1" conaffinity="0"/>{bodies}</worldbody>{limit}
    </mujoco>''')


def _data(mjm, dtype, count=1):
    ref = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, ref)
    model = loader.put_model(mjm)
    return model, loader.put_data(mjm, [ref] * count, model, dtype)


def _reference_check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (abs(expected) + 1))
    assert np.all(ratio <= 1), (actual, expected)


@pytest.mark.parametrize('dim,residual,friction,force', [
    (1, [-3], [], [6]),
    (1, [2], [], [0]),
    (3, [-4, 1, -2], [1, 1], [8, -2, 4]),
    (3, [7, 3, 4], [1, 1], [0, 0, 0]),
    (3, [-1, 3, 4], [1, 1], [6, -3.6, -4.8]),
    (4, [-1, 0, 0, -8], [1, 1, .5], [5, 0, 0, 2.5]),
    (6, [-1, 0, 0, 9, 6, -16], [1, 1, 0, .5, .25], [6, 0, 0, 0, -1.8, 1.2]),
])
def test_closed_form(dtype, dim, residual, friction, force):
    model, data = _data(_scene([dim]), dtype, 7)
    data.contact_friction[:] = 37
    data.contact_friction[:, 0, :dim - 1] = friction
    data.efc_J[:] = np.eye(dim, 6)
    data.efc_D[:] = 2
    data.efc_aref[:] = -np.array(residual)
    data.efc_force[:] = 81
    data.qfrc_constraint[:] = 92
    data.efc_active[-1] = False
    data.efc_J[-1] = np.nan
    result = cone_step.cone_step(model, data, qacc=np.zeros_like(data.qacc))
    groups = result.groups
    np.testing.assert_array_equal(groups.active[:, 0], [True] * 6 + [False])
    np.testing.assert_array_equal(groups.valid, np.broadcast_to(np.arange(6) < dim, (7, 1, 6)))
    np.testing.assert_array_equal(groups.rows[:, :, dim:], -1)
    np.testing.assert_array_equal(groups.contact_friction[:-1, 0, dim - 1:], 0)
    np.testing.assert_array_equal(groups.contact_friction[-1], 0)
    expected = np.zeros((7, 6))
    expected[:-1, :dim] = force
    for actual, want in ((result.data.efc_force, expected[:, :dim]), (result.contact_force[:, 0], expected),
                         (result.data.qfrc_constraint, expected)):
        assert actual.dtype == dtype
        _reference_check(actual, want)
        np.testing.assert_array_equal(actual[want == 0], 0)
    np.testing.assert_array_equal(data.efc_force, 81)


def test_reference_sliding_equilibrium(dtype):
    """Unit mass: a=(f,-f,0), f=(5-f)-(f-1), hence f=2 in the sliding region."""
    model, data = _data(_scene([3]), dtype)
    data.qfrc_smooth[:] = data.qacc_smooth[:] = data.qacc_warmstart[:] = 0
    data.contact_friction[:] = 1
    data.efc_J[:] = np.eye(3, 6)
    data.efc_D[:] = 2
    data.efc_aref[:] = [1, -5, 0]
    result = cone_step.cone_step(model, data)
    expected = [2, -2, 0, 0, 0, 0]
    _reference_check(result.data.qacc, expected)
    _reference_check(result.data.qfrc_constraint, expected)
    _reference_check(result.contact_force, expected)
    _reference_check(result.data.efc_force, expected[:3])


def _permute(data, index):
    env = np.arange(data.nenv)[:, None]
    return data.replace(**{name: getattr(data, name)[env, index] for name in contract.BINDING.reads
                           if name.startswith('efc_')})


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_assembled_mixed_permutation(dtype, cone):
    dims = [6, 1, 3, 4, 3]
    mjm = _scene(dims, cone)
    ref = mujoco.MjData(mjm)
    ref.qvel[:] = np.tile([2, -3, 0, 4, -5, 6], len(dims))
    mujoco.mj_forward(mjm, ref)
    model = loader.put_model(mjm)
    data = constraint_assemble.run(model, loader.put_data(mjm, [ref] * 2, model, dtype))
    assert data.efc_active.all() and ref.nefc == data.efc_active.shape[1]
    mujoco.mj_constraintUpdate(mjm, ref, -ref.efc_aref, None)
    slots = np.argsort(dims, kind='stable')
    widths = [dim if cone == 'elliptic' or dim == 1 else 2 * (dim - 1) for dim in dims]
    rows = [np.arange(widths[index]) + ref.contact[index].efc_address for index in slots]
    wrench = np.zeros((len(dims), 6))
    for slot, index in enumerate(slots):
        mujoco.mj_contactForce(mjm, ref, index, wrench[slot])
    assert np.all(wrench[-1, 3:] != 0)
    index = np.stack([np.arange(ref.nefc)[::-1], np.random.default_rng(910).permutation(ref.nefc)])
    result = cone_step.cone_step(model, _permute(data, index), row_index=index, qacc=np.zeros_like(data.qacc))
    groups = result.groups
    np.testing.assert_array_equal(groups.contact_dim, [np.sort(dims)] * 2)
    np.testing.assert_array_equal(groups.contact_cand, [slots] * 2)
    np.testing.assert_array_equal(groups.contact_geom, np.stack([ref.contact.geom[slots]] * 2))
    np.testing.assert_array_equal(groups.active, True)
    start = 0
    for slot, owner in enumerate(slots):
        width = widths[owner]
        np.testing.assert_array_equal(groups.rows[:, slot, :width], np.argsort(index)[:, start:start + width])
        np.testing.assert_array_equal(groups.valid[:, slot, :width], True)
        np.testing.assert_array_equal(groups.valid[:, slot, width:], False)
        np.testing.assert_array_equal(groups.contact_friction[:, slot, :dims[owner] - 1],
                                      np.tile(ref.contact[owner].friction[:dims[owner] - 1], (2, 1)))
        start += width
    _reference_check(result.contact_force, wrench)
    _reference_check(result.data.efc_force, ref.efc_force[np.concatenate(rows)[index]])
    _reference_check(result.data.qfrc_constraint, ref.qfrc_constraint)


def test_new_candidate_then_empty(dtype):
    mjm = _scene([3, 3], cap=True)
    model = loader.put_model(mjm)
    old = np.full((1, 3), 77, dtype=dtype)
    for frame in range(3):
        ref = mujoco.MjData(mjm)
        ref.qpos[[2, 9]] = [1 if frame != index else .1171875 for index in range(2)]
        mujoco.mj_forward(mjm, ref)
        data = loader.put_data(mjm, [ref], model, dtype).replace(efc_force=old)
        data.efc_D[:] = 2
        data.efc_aref[:] = [1, -5, 0]
        result = cone_step.cone_step(model, data, qacc=np.zeros_like(data.qacc))
        np.testing.assert_array_equal(result.groups.contact_cand, [[frame if frame < 2 else -1]])
        np.testing.assert_array_equal(result.groups.active, frame < 2)
        if frame < 2:
            mu = .5 + frame / 8
            normal = 2 * (1 + 5 * mu) / (1 + mu**2)
            np.testing.assert_array_equal(result.groups.contact_friction[0, 0], [mu, mu, 0, 0, 0])
            _reference_check(result.contact_force[0, 0], [normal, -mu * normal, 0, 0, 0, 0])
            _reference_check(result.data.efc_force, [normal, -mu * normal, 0])
        else:
            np.testing.assert_array_equal(result.contact_force, 0)
            np.testing.assert_array_equal(result.data.efc_force, 0)
            np.testing.assert_array_equal(result.data.qfrc_constraint, 0)
        old = result.data.efc_force


def test_empty_layout(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/><geom size=".1"/>
                                        </body></worldbody></mujoco>''')
    model, data = _data(mjm, dtype, 129)
    data.qfrc_constraint[:] = 71
    result = cone_step.cone_step(model, data)
    assert result.contact_force.shape == (129, 0, 6)
    assert result.groups.active.shape == result.data.efc_force.shape == (129, 0)
    np.testing.assert_array_equal(result.data.qfrc_constraint, 0)
    np.testing.assert_array_equal(result.data.qacc, data.qacc_smooth)


def test_empty_slot_dimension(dtype):
    model, data = _data(_scene([6]), dtype)
    data.contact_cand[:] = -1
    data.efc_active[:] = False
    data.contact_dim[:] = 4
    with pytest.raises(ValueError, match='dimension'):
        cone_step.cone_step(model, data)


def test_duplicate_identity(dtype):
    model, data = _data(_scene([3, 3]), dtype)
    data.contact_cand[:, 1] = data.contact_cand[:, 0]
    data.contact_geom[:, 1] = data.contact_geom[:, 0]
    with pytest.raises(ValueError, match='duplicate'):
        cone_step.cone_step(model, data)


@pytest.mark.parametrize('field', ['efc_type', 'efc_id', 'contact_dim', 'efc_active', 'contact_cand', 'row_index'])
def test_reject_bad_group(dtype, field):
    model, data = _data(_scene([3, 4]), dtype)
    index = np.arange(7)[None]
    values = index if field == 'row_index' else getattr(data, field)
    values[0, 0] = 1 if field != 'efc_active' else False
    with pytest.raises(ValueError):
        cone_step.cone_step(model, data, row_index=index)


@pytest.mark.parametrize('solver', ['Newton', 'CG'])
def test_solve_and_scatter(dtype, solver, reference):
    metrics, mjref = reference
    mjm = _scene([3, 1], solver=solver)
    ref = mujoco.MjData(mjm)
    for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
        stage(mjm, ref)
    if dtype == np.float32:
        mjref.round_data_f32(ref)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [ref], model, dtype)
    index = np.array([[1, 0, 2, 3]])
    reordered = _permute(data, index)
    solved = cone_step.run(model, reordered)
    assert cone_step.BINDING is contract.BINDING
    assert solved.solver_niter[0] > 0
    assert solved.qacc.dtype == solved.efc_force.dtype == solved.qfrc_constraint.dtype == dtype
    checks = metrics.check_solve(mjm, ref, f'solve_{solver.lower()}@validation', metrics.Tolerances.load(),
                                 dtype.__name__, qacc=solved.qacc[0], efc_force=solved.efc_force[0],
                                 qfrc_constraint=solved.qfrc_constraint[0], rows=[0, 3, 1, 2])
    assert len(checks) == 3 and all(check.ok for check in checks), [check.line() for check in checks]


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


def _execute(level, model, data, root):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.cone_step import kernel as cone_step
    from tests.support import kernel_contract_checks as _testing

    assert cone_step.BINDING is BINDING
    if level == 'nki':
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, BINDING.segment)
        assert info['executed'] == 'simulator'
        assert 0 < info['sbuf_peak'] <= _conv.CAPACITY
        return result

    from tests.support import compiled

    def launch(leaf, *args):
        folder = root / str(len(list(root.iterdir())))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        return outputs

    kernel = cone_step.build(model)
    if isinstance(kernel, _conv.LocalPlan):
        return kernel.run(data, launch)
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    fields = {key: [] for key in kernel.output_names}
    for args in kernel.batches(data):
        for key, value in zip(fields, launch(kernel, *args), strict=True):
            target = getattr(data, key)
            fields[key].append(value.reshape(128, *target.shape[1:]).astype(target.dtype))
    return data.replace(**{key: np.concatenate(parts)[:data.nenv] for key, parts in fields.items()})


def _kernel_check(level, model, data, root, solver='newton'):
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    result = _execute(level, model, data, root)
    mode = 'validation' if model.opt.tolerance else 'training'
    got = {key: getattr(result, key) for key in BINDING.writes}
    want = {key: getattr(expected, key) for key in BINDING.writes}
    segment = f'solve_{solver}@{mode}'
    _testing.assert_kernel_fields(segment, '*', got, want)
    for key in BINDING.reads:
        if key not in BINDING.writes:
            np.testing.assert_array_equal(getattr(result, key), getattr(data, key))
    return result


def _response(dims, count, cone='elliptic', cap=False):
    mjm = _scene(dims, cone, cap=cap)
    mjm.opt.iterations = mjm.opt.tolerance = 0
    mjm.opt.ls_iterations = 2
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    model, data = _data(mjm, np.float32, count)
    data.qacc_smooth[:] = 0
    data.efc_D[:] = 2
    data.contact_friction[:] = 1
    data.efc_force[:] = 81
    data.qfrc_constraint[:] = 92
    data.overflow_count[:] = 11
    data.flags[:] = 1 << 26
    return model, data


_CASES = [
    ([-4, 1, -2], [8, -2, 4]),
    ([7, 3, 4], [0, 0, 0]),
    ([-1, 3, 4], [6, -3.6, -4.8]),
    ([-2, 0, 0], [4, 0, 0]),
    ([0, 0, 0], [0, 0, 0]),
    ([0, -2, 0], [2, 2, 0]),
    ([-1, 3, 4], [0, 0, 0]),
]


@pytest.fixture(scope='module')
def responses(level, tmp_path_factory):
    model, data = _response([3], 129)
    index = np.arange(data.nenv) % len(_CASES)
    data.efc_J[:] = np.eye(3, 6)
    data.efc_aref[:] = -np.array([case[0] for case in _CASES])[index]
    inactive = index == len(_CASES) - 1
    data.efc_active[inactive] = False
    for name in ('efc_J', 'efc_aref', 'efc_D', 'efc_frictionloss', 'contact_friction'):
        getattr(data, name)[inactive] = np.nan
    result = _kernel_check(level, model, data, tmp_path_factory.mktemp('response'))
    return index, result


@pytest.mark.parametrize('case', range(len(_CASES)))
def test_response(responses, case):
    index, result = responses
    expected = np.array(_CASES[case][1])
    for field in (result.efc_force, result.qfrc_constraint[:, :3]):
        actual = field[index == case]
        assert actual.size
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(result.qfrc_constraint[:, 3:], 0)


@pytest.mark.parametrize('dim,residual,friction,force', [
    (1, [-3], [], [6]),
    (4, [-1, 0, 0, -8], [1, 1, .5], [5, 0, 0, 2.5]),
    (6, [-1, 0, 0, 9, 6, -16], [1, 1, 0, .5, .25], [6, 0, 0, 0, -1.8, 1.2]),
])
def test_dimension(level, tmp_path, dim, residual, friction, force):
    model, data = _response([dim], 1)
    data.efc_J[:] = np.eye(dim, 6)
    data.contact_friction[:, 0, :dim - 1] = friction
    data.efc_aref[:] = -np.array(residual)
    result = _kernel_check(level, model, data, tmp_path)
    np.testing.assert_allclose(result.efc_force, [force], rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_shared_dof_and_scatter(level, tmp_path, cone):
    model, data = _response([3, 1], 7, cone)
    count = data.efc_D.shape[1]
    data.efc_J[:] = 0
    data.efc_J[:, :, 0] = np.arange(1, count + 1)
    data.efc_aref[:] = [2, 1, -3, -4] if count == 4 else [2, 1, -3, 4, 5]
    force = np.array([4, 6, -3.6, -4.8] if count == 4 else [4, 2, 0, 8, 10])
    indices = np.stack([np.insert(np.arange(1, count), env % count, 0) for env in range(data.nenv)])
    result = _kernel_check(level, model, _permute(data, indices), tmp_path)
    np.testing.assert_allclose(result.efc_force, force[indices], rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_allclose(result.qfrc_constraint[:, 0], force @ np.arange(1, count + 1),
                               rtol=16 * np.finfo(np.float32).eps)


def test_reassigned_slot(level, tmp_path):
    model, data = _response([3, 3], 7, cap=True)
    owner = np.arange(data.nenv) % 2
    data.contact_cand[:, 0] = owner
    data.contact_geom[:, 0] = np.column_stack((np.zeros_like(owner), owner + 1))
    data.contact_geom[1, 0] = data.contact_geom[1, 0, ::-1]
    mu = .5 + owner / 8
    data.contact_friction[:, 0, :2] = mu[:, None]
    data.efc_aref[:] = [1, -5, 0]
    data.efc_active[-1] = False
    data.contact_cand[-1] = -1
    result = _kernel_check(level, model, data, tmp_path)
    normal = 2 * (1 + 5 * mu) / (1 + mu**2)
    normal[-1] = 0
    np.testing.assert_allclose(result.efc_force[:, 0], normal, rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(result.efc_force[-1], 0)


def test_interleaved_owners(level, tmp_path):
    model, data = _response([3, 3], 2)
    data.efc_J[:] = 0
    data.efc_J[:, :, 0] = [1, 2, 3, 4, 5, 6]
    data.efc_aref[:] = [1, -3, -4, 2, 0, 0]
    indices = np.array([[0, 3, 1, 4, 2, 5], [3, 4, 5, 0, 1, 2]])
    result = _kernel_check(level, model, _permute(data, indices), tmp_path)
    force = np.array([6, -3.6, -4.8, 4, 0, 0])
    np.testing.assert_allclose(result.efc_force, force[indices], rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(result.qfrc_constraint[0], result.qfrc_constraint[1])


def test_kernel_sliding_equilibrium(level, tmp_path):
    mjm = _scene([3])
    mjm.opt.iterations = 2
    mjm.opt.ls_iterations = 3
    model, data = _data(mjm, np.float32)
    data.qacc_smooth[:] = data.qacc_warmstart[:] = data.qfrc_smooth[:] = 0
    data.efc_J[:] = np.eye(3, 6)
    data.efc_D[:] = 2
    data.efc_aref[:] = [1, -5, 0]
    data.contact_friction[:] = 1
    result = _kernel_check(level, model, data, tmp_path)
    for actual in (result.qacc, result.qfrc_constraint, result.efc_force):
        np.testing.assert_allclose(actual[:, :3], [[2, -2, 0]], rtol=16 * np.finfo(np.float32).eps)


def test_no_rows(level, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option iterations="2" ls_iterations="2"/>
        <worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    model, data = _data(mjm, np.float32, 7)
    data.qfrc_constraint[:] = 10
    result = _kernel_check(level, model, data, tmp_path)
    assert result.efc_force.shape == (7, 0)
    np.testing.assert_array_equal(result.qacc, data.qacc_smooth)
    np.testing.assert_array_equal(result.qfrc_constraint, 0)


@pytest.mark.simulator
def test_nki_scatter_mutation(monkeypatch, tmp_path):
    from neuron_sim.solver.core.cone_step import kernel as cone_step

    model, data = _response([3, 1], 1)
    data.efc_aref[:] = [2, 1, -3, -4]
    data = _permute(data, np.array([[1, 2, 3, 0]]))
    monkeypatch.setattr(cone_step, '_scatter', lambda cx, address, force: cx.binary('copy', force))
    with pytest.raises(AssertionError, match='efc_force'):
        _kernel_check('nki', model, data, tmp_path)


@pytest.mark.parametrize('solver', ['Newton', 'CG'])
def test_solve(level, solver, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene([3], solver=solver)
    mjm.opt.iterations = 1
    mjm.opt.ls_iterations = 3
    ref = mujoco.MjData(mjm)
    for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
        stage(mjm, ref)
    mjref.round_data_f32(ref)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [ref], model, np.float32)
    result = _kernel_check(level, model, data, tmp_path, solver.lower())
    assert result.solver_niter[0] == 1
    checks = metrics.check_solve(mjm, ref, f'solve_{solver.lower()}@validation', metrics.Tolerances.load(),
                                 'kernel', qacc=result.qacc[0], efc_force=result.efc_force[0],
                                 qfrc_constraint=result.qfrc_constraint[0], rows=np.arange(ref.nefc))
    assert len(checks) == 3 and all(check.ok for check in checks), [check.line() for check in checks]


@pytest.mark.simulator
def test_cg_empty_batch(monkeypatch):
    """The CG cone step on the simulator passes an empty batch (nenv=0) through as empty fields.

    An empty batch needs no launch (``layout.batch_count(0) == 0``, as ``ops.registry`` and the device runner
    treat it): no kernel runs in the simulator and the reference solve is not called either.
    """
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from neuron_sim.solver.core.cone_step import reference as numpy_ref

    def refuse(*args, **kwargs):
        raise AssertionError('an empty batch reached a launch or the reference')

    mjm = _scene([3], solver='CG')
    model = loader.put_model(mjm)
    assert make_constraint_layout(model).nefc_max
    data = loader.put_data(mjm, [], model, np.float32)
    assert data.nenv == 0
    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', refuse)
    for name in ('run', 'cone_step'):
        monkeypatch.setattr(numpy_ref, name, refuse)
    result, info = _conv.run_segment(model, data, BINDING.segment)
    assert info['steps'] == [] and info['instructions'] == {}
    for key in (*BINDING.reads, *BINDING.writes):
        assert getattr(result, key).shape == getattr(data, key).shape, key
