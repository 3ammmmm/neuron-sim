from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

FIRST = ((2, 1), (-2, -1))
SECOND = ((3.5, 1), (2.5, -2))
CASES = {
    'cancel_x': (FIRST, (1, 1)),
    'cancel_y': (SECOND, (1, 1)),
    'cancel_both': (((2, 1), (-2, 1)), (1, 1)),
    'drop_first': (FIRST, (0, 1)),
    'drop_second': (FIRST, (1, 0)),
    'swap_x': (FIRST[::-1], (1, 1)),
    'swap_y': (SECOND[::-1], (1, 1)),
    'empty': (FIRST, (0, 0)),
}
TABLE = metrics.Tolerances.load()


def snapshot(rows, enabled):
    rules = ''.join(f'<joint joint1="a" joint2="b" polycoef="{offset} {slope} 0 0 0" '
                    'solref="-1 -1" solimp=".5 .5 .01"/>' for offset, slope in rows)
    source = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option gravity="0 0 0" jacobian="dense" solver="CG" tolerance="0" iterations="8">
          <flag island="disable"/></option><worldbody><body>
          <joint type="slide" name="a" axis="1 0 0"/><joint type="slide" name="b" axis="0 1 0"/>
          <geom size=".1" mass="1"/></body></worldbody><equality>{rules}</equality></mujoco>''')
    state = mujoco.MjData(source)
    state.eq_active[:] = enabled
    mujoco.mj_forward(source, state)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, [state], model, np.float32)
    np.testing.assert_array_equal(data.efc_active[0], enabled)
    return model, data


def launch(probe, state, events, stage):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    outputs = kernel.output_names or kernel.writes
    for name, shape in zip(outputs, probe.shapes, strict=True):
        dtype = np.int32 if name == 'active' else np.float32
        state.fields[name] = (shape[1:], np.dtype(dtype))
        state.tensors[name] = [None] * len(state.tensors['efc_J'])
    calls = []
    _device._launch(probe, state, kernel, calls)
    assert [call['nenv'] for call in calls] == [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    for call in calls:
        assert call['executed'] == 'chip' and call['kernel'] == kernel.segment and call['seconds'] > 0
        events.append(dict(stage=stage, **call))


def build():
    from neuron_sim.solver.cg import cg_commit_row_force as _cg_commit_row_force
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.core import solver_final_constraint_force as _solver_final_constraint_force

    assert Path('/dev/neuron0').is_char_device()
    _device._runtime()
    models, samples = zip(*(snapshot(*case) for case in CASES.values()), strict=True)
    model = models[0]
    modules = (_solver, _cg_commit_row_force, _solver_final_constraint_force)
    return samples, [Probe(module.build(model, G=1)) for module in modules]


def upload(state, name, values):
    from neuron_sim.runtime import device as _device

    state.fields[name] = (values.shape[1:], values.dtype)
    state.tensors[name] = []
    for start in range(0, state.nenv, 128):
        tile = values[np.minimum(start + np.arange(128), state.nenv - 1)]
        state.tensors[name].append(_device._upload_batch(tile, name, None))


def execute(samples, probes, count):
    from neuron_sim.runtime import device as _device

    update, commit, project = probes
    lane = np.arange(count)
    index = (lane + lane // 128) % len(samples)
    names = (*update.kernel.input_names, 'efc_force', 'qfrc_constraint')
    batch = SimpleNamespace(**{name: np.concatenate([getattr(data, name) for data in samples])[index]
                               for name in names})
    alpha = ((lane // len(samples)) % 2).astype(np.float32)[:, None]
    other = batch.qacc + np.array([4, 1], np.float32)
    state = _device.DeviceData(count, np.float32, {}, {}, {})
    events = []
    kernel = update.kernel
    for name, shape, dtype in zip(kernel.input_names, kernel.shapes, kernel.dtypes, strict=True):
        if name != 'qacc':
            upload(state, name, getattr(batch, name).astype(dtype).reshape(count, *shape[1:]))
    for point, step in [('current_force', 0), ('candidate_force', 1)]:
        acceleration = np.where(alpha == step, batch.qacc, other)
        upload(state, 'qacc', acceleration.reshape(count, 1, 2, 1))
        launch(update, state, events, point)
        state.fields[point] = state.fields['efc_force']
        state.tensors[point] = state.tensors.pop('efc_force')
    upload(state, 'alpha', alpha.reshape(count, 1, 1, 1))
    launch(commit, state, events, 'commit')
    launch(project, state, events, 'project')
    force, generalized = (_device.read_field(state, name).reshape(count, 2)
                          for name in ('efc_force', 'qfrc_constraint'))
    assert force.dtype == generalized.dtype == np.float32
    assert np.isfinite(force).all() and np.isfinite(generalized).all()
    withdrawn = batch.efc_active.copy()
    withdrawn[lane, alpha.ravel().astype(int)] = False
    upload(state, 'efc_active', withdrawn.astype(np.int32).reshape(count, 1, 2, 1))
    launch(project, state, events, 'withdraw_after_commit')
    remaining = _device.read_field(state, 'qfrc_constraint').reshape(count, 2)
    return SimpleNamespace(batch=batch, index=index, alpha=alpha, force=force, generalized=generalized,
                           events=events, withdrawn=withdrawn, remaining=remaining)


def check(run, case, force):
    lanes = run.index == list(CASES).index(case)
    data = run.batch
    jac = data.efc_J[lanes].astype(np.float64)
    mask = data.efc_active[lanes]
    residual = np.einsum('bij,bj->bi', jac, data.qacc[lanes]) - data.efc_aref[lanes]
    expected = np.where(mask, -data.efc_D[lanes] * residual, 0.)
    actual = force[lanes]
    net = run.generalized[lanes]
    terms = jac * np.where(mask, actual, 0.)[:, :, None]
    errors = {}
    for name, got, want in [('efc_force', actual, expected), ('qfrc_constraint', net, terms.sum(axis=1))]:
        result = metrics.check_array(name, got, want, *TABLE.lookup('solve_cg@training', name, 'chip'), np.float32)
        assert result.ok, result.line()
        np.testing.assert_array_equal(got, want, err_msg=name)
        np.testing.assert_array_equal(got, getattr(data, name)[lanes], err_msg=name)
        errors[name] = result.err
    np.testing.assert_array_equal(actual != 0, mask)
    if mask.all():
        assert np.all(terms != 0)
        cancelled = [case.endswith('_x') or case == 'cancel_both', case.endswith('_y') or case == 'cancel_both']
        np.testing.assert_array_equal(net == 0, np.broadcast_to(cancelled, net.shape))
    elif mask.any():
        assert np.all(net != 0)
    if case.startswith('swap'):
        original = list(CASES).index('cancel_' + case[-1])
        np.testing.assert_array_equal(actual[0], force[original, ::-1])
        np.testing.assert_array_equal(net[0], run.generalized[original])
    return dict(lanes=int(lanes.sum()), J=jac[0].tolist(), qacc=data.qacc[lanes][0].tolist(),
                active=mask[0].tolist(), efc_force=actual[0].tolist(), contributions=terms[0].tolist(),
                qfrc_constraint=net[0].tolist(), errors=errors)


@pytest.fixture(scope='module')
def prepared():
    return build()


@pytest.fixture(scope='module', params=[16, 129])
def run(prepared, request):
    return execute(*prepared, request.param)


@pytest.mark.parametrize('case', CASES)
def test_exit(run, case):
    assert set(run.alpha[run.index == list(CASES).index(case)].ravel()) == {0, 1}
    check(run, case, run.force)


def test_withdraw_after_commit(run):
    retained = np.where(run.withdrawn, run.force, 0.)
    expected = np.einsum('bij,bi->bj', run.batch.efc_J.astype(np.float64), retained)
    np.testing.assert_array_equal(run.remaining, expected)
    both = run.index == list(CASES).index('cancel_both')
    assert np.all(run.remaining[both] != 0)


def test_reject_net_zero_clear(run):
    case = 'cancel_both'
    check(run, case, run.force)
    corrupt = run.force.copy()
    corrupt[~run.generalized.any(axis=1)] = 0
    np.testing.assert_array_equal(np.einsum('bij,bi->bj', run.batch.efc_J, corrupt), run.generalized)
    with pytest.raises(AssertionError, match='efc_force'):
        check(run, case, corrupt)
