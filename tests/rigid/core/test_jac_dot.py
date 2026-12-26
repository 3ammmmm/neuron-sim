from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.support import reference as _support
from tests.support import fixtures as testing


def _caller(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core import jac_dot as _jac_dot

    cx = _conv.Context(group)
    for name, rows, width in [('cdof', model.nv, 6), ('cdof_dot', model.nv, 6),
                              ('subtree_com', model.nbody, 3), ('cvel', model.nbody, 6)]:
        cx.fields[name] = cx.temp(rows, width)
    points = cx.temp(1, 3)
    resident = cx.live
    linear, angular = _jac_dot.emit(cx, model, points, (15,))
    assert cx.live == resident + 2 * group * model.nv * 3 * 4
    assert cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    first, second = linear.slot, angular.slot

    @nki.jit
    def wrapper(cdof, cdof_dot, com, cvel, point):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, argument in enumerate((cdof, cdof_dot, com, cvel, point)):
            nisa.dma_copy(dst=slots[index], src=argument)
        _conv.execute_ops(slots, ops)
        lin = nl.ndarray(shapes[first], dtype=nl.float32, buffer=nl.shared_hbm)
        ang = nl.ndarray(shapes[second], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=lin, src=slots[first])
        nisa.dma_copy(dst=ang, src=slots[second])
        return lin, ang

    return wrapper


def _inputs(count):
    scene = testing.model('humanoid')
    states = []
    for base in testing.states(scene, (count + 2) // 3, seed=114):
        for sign in (1, -1, 0):
            state = mujoco.MjData(scene)
            state.qpos[:] = base.qpos
            state.qvel[:] = sign * base.qvel
            mujoco.mj_fwdPosition(scene, state)
            mujoco.mj_comVel(scene, state)
            states.append(state)
    states = states[:count]
    model = loader.put_model(scene).cast(np.float32)
    data = loader.put_data(scene, states, model, np.float32)
    points = np.stack([state.xpos[15] + state.xmat[15].reshape(3, 3) @ [0.1, 0.2, 0.3] for state in states])
    matrices = np.empty((2, count, 3, scene.nv))
    for env, (point, state) in enumerate(zip(points, states, strict=True)):
        mujoco.mj_jacDot(scene, state, *matrices[:, env], point, 15)
    points = points.astype(np.float32)[:, None]
    numpy_ref = _support.jac_dot(model, data, points, [15])
    return (model, (data.cdof, data.cdof_dot, data.subtree_com, data.cvel, points),
            matrices.swapaxes(-2, -1), tuple(array[:, 0] for array in numpy_ref))


@pytest.fixture(scope='module', params=[('L1', 1, 1), ('L1', 129, 2),
                                        pytest.param(('L2', 7, 1), marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    import nki

    from tests.support import kernel_contract_checks as _testing

    level, count, group = request.param
    model, inputs, reference, numpy_ref = _inputs(count)
    lanes = np.zeros(128 * group, dtype=np.intp)
    lanes[:count] = np.arange(count)
    args = [array[lanes].reshape(128, group, *array.shape[1:]) for array in inputs]
    kernel = _caller(model, group)
    if level == 'L1':
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    else:
        from tests.support.compiled import compile_trn2
        folder = tmp_path_factory.mktemp('jac_dot')
        neff, output = compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size
    valid = []
    for actual in output:
        assert actual.dtype == np.float32 and actual.shape == (128, group, model.nv, 3)
        flat = actual.reshape(-1, model.nv, 3)
        np.testing.assert_array_equal(flat[count:], np.broadcast_to(flat[0], flat[count:].shape))
        valid.append(flat[:count])
    return model, reference, numpy_ref, tuple(valid)


@pytest.mark.simulator
@pytest.mark.parametrize('part', [0, 1], ids=['linear', 'angular'])
def test_motion(run, part):
    model, reference, numpy_ref, output = run
    actual, replay, standard = output[part], numpy_ref[part], reference[part]
    index = np.unravel_index(np.abs(standard[0]).argmax(), standard[0].shape)
    for matrix in (standard, replay, actual):
        assert np.isfinite(matrix).all() and matrix[0][index] != 0
        assert not matrix[:, ~body_dof_mask(model)[15]].any()
        assert not matrix[2::3].any()
        pairs = len(matrix[1::3])
        np.testing.assert_array_equal(matrix[1::3], -matrix[::3][:pairs])


@pytest.mark.simulator
@pytest.mark.parametrize('part,field', [(0, 'jacp_dot'), (1, 'jacr_dot')])
def test_tolerance_bounds(run, part, field, monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics

    _, reference, numpy_ref, output = run
    table = metrics.Tolerances.load().for_model('humanoid')
    for actual, expected, level in ((numpy_ref, reference, 'float32'), (output, reference, 'float32'),
                                    (output, numpy_ref, 'kernel')):
        bounds = table.lookup('jac_dot', field, level)
        result = metrics.check_array(field, actual[part], expected[part].astype(np.float64), *bounds, np.float32)
        assert result.ok, result.line()
