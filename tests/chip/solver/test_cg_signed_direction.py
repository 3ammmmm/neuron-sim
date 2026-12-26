import hashlib
import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_matvec import compare
from tests.support import machine
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

SIZES = (7, 129)
CG_PRECONDITION_DIRECTION_CHAIN_MASSES = ((2, 1), (1, 4))
ALPHA = 0.5


def make_model(masses):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0" solver="CG"/>
      <worldbody>
        <body>
          <joint armature="0.5"/>
          <geom pos="0.5 0 0" size="0.1" mass="{masses[0]}"/>
          <body pos="1 0 0">
            <joint armature="0.25"/>
            <geom pos="0.5 0 0" size="0.1" mass="{masses[1]}"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")


def inputs(mjm, size, seed):
    """Start at zero; even lanes take history from beyond the endpoint to force negative curvature."""
    rng = np.random.default_rng(seed)
    sources = []
    dense = np.empty((size, mjm.nv, mjm.nv))
    search = rng.uniform(-1, 1, (size, mjm.nv)).astype(np.float32)
    grad = np.empty_like(search)
    gradold = np.empty_like(search)
    mgold = np.empty_like(search)
    for env, direction in enumerate(search):
        source = mujoco.MjData(mjm)
        source.qpos[1] = rng.uniform(0.25, 1.5)
        source.qfrc_applied[:] = rng.uniform(-2, 2, mjm.nv).astype(np.float32)
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 0
        mujoco.mj_fullM(mjm, source, dense[env])
        product = np.empty(mjm.nv)
        mujoco.mj_mulM(mjm, source, product, direction.astype(np.float64))
        grad[env] = ALPHA * product - source.qfrc_smooth
        gradold[env] = (product if env % 2 == 0 else 0) - source.qfrc_smooth
        previous = np.empty((1, mjm.nv))
        mujoco.mj_solveM(mjm, source, previous, gradold[env, None].astype(np.float64))
        mgold[env] = previous[0]
        sources.append(source)
    assert np.all(dense[:, 0, 1] != 0)
    packed = np.stack([source.M for source in sources]).astype(np.float32)
    return sources, dense, dict(M=packed, grad=grad, gradold=gradold, Mgradold=mgold, search=search)


def upload(fields):
    from neuron_sim.runtime import device as _device

    size, width = fields['grad'].shape
    indices = np.arange((size + 127) // 128 * 128).reshape(-1, 128)
    indices[indices >= size] = 0
    state = _device.DeviceData(size, np.float32, {}, {}, {})
    for name, values in fields.items():
        state.tensors[name] = [_device._upload_batch(values[batch], name, None) for batch in indices]
    for name in ('qLD', 'qLDiagInv', 'Mgrad', 'next_search'):
        columns = fields['M'].shape[1] if name == 'qLD' else width
        state.fields[name] = ((columns,), np.dtype(np.float32))
        state.tensors[name] = [None] * len(indices)
    return state


def read(state, name):
    values = np.concatenate([tensor.numpy() for tensor in state.tensors[name]])[:state.nenv]
    assert values.dtype == np.float32 and np.isfinite(values).all()
    return values


def launch(model, state, kernel):
    from neuron_sim.runtime import device as _device

    records = []
    _device._launch(model, state, kernel, records)
    assert [row['nenv'] for row in records] == [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert all(row['executed'] == 'chip' and row['seconds'] > 0 for row in records)
    return [row['seconds'] for row in records]


def residual(dense, solution, grad, table):
    error = metrics.backward_error(dense, solution, grad)
    limits = table.lookup('solve_m', 'solve_m_residual', 'kernel')
    return metrics.check_array('solve_m_residual', error, np.zeros_like(error), *limits, np.float64)


def directions(mjm, sources, fields, table, search, mg=None):
    results = []
    for env, source in enumerate(sources):
        checks = metrics.check_cg_direction(
            mjm, source, np.zeros(mjm.nv), fields['search'][env], fields['gradold'][env], fields['Mgradold'][env],
            ALPHA, 'solve_cg@training', table, 'kernel', search=search[env], grad=fields['grad'][env],
            Mgrad=None if mg is None else mg[env])
        results.append({check.field: check for check in checks})
    return results


def counterexamples(model, state, previous, solve, direction, mjm, sources, dense, fields, table):
    raw = replace(state, tensors={**state.tensors, 'Mgrad': state.tensors['grad']})
    raw_time = launch(model, raw, direction)
    checks = directions(mjm, sources, fields, table, read(raw, 'next_search'))
    stale = replace(state, tensors={**state.tensors, 'qLD': previous.tensors['qLD'],
                                    'qLDiagInv': previous.tensors['qLDiagInv']})
    stale_time = launch(model, stale, solve)
    wrong = residual(dense, read(stale, 'Mgrad'), fields['grad'], table)
    return dict(stale_residual=float(wrong.err), stale_rejected=not wrong.ok,
                raw_rejected=sum(not row['cg:search'].ok for row in checks),
                raw_max_error=max(row['cg:search'].err for row in checks),
                seconds=dict(raw_gradient_direction=raw_time, stale_factor_solve=stale_time))


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


@harness_path()
def measure(size):
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction

    table = metrics.Tolerances.load()
    model = loader.put_model(make_model(CG_PRECONDITION_DIRECTION_CHAIN_MASSES[0]))
    factor = factor_m.build(model)
    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    direction = _cg_signed_direction.build(model)
    runs = []
    previous = None
    for index, masses in enumerate(CG_PRECONDITION_DIRECTION_CHAIN_MASSES):
        mjm = make_model(masses)
        for name in ('M_rowadr', 'M_rownnz', 'M_colind'):
            np.testing.assert_array_equal(getattr(mjm, name), getattr(model, name))
        seed = 1332 + index
        sources, dense, fields = inputs(mjm, size, seed)
        state = upload(fields)
        times = {kernel.segment: launch(model, state, kernel) for kernel in (factor, solve, direction)}
        mg = read(state, 'Mgrad')
        search = read(state, 'next_search')
        solved = residual(dense, mg, fields['grad'], table)
        checks = directions(mjm, sources, fields, table, search, mg)
        restart = np.sum(fields['search'] * (fields['grad'] - fields['gradold']), axis=1) < 0
        np.testing.assert_array_equal(restart, np.arange(size) % 2 == 0)
        assert np.all(search[restart] == -mg[restart])
        assert np.all(np.any(search[~restart] != -mg[~restart], axis=1))
        names = ('cg:grad', 'cg:Mgrad', 'cg:search')
        errors = {name: max(row[name].err for row in checks) for name in names}
        errors[solved.field] = float(solved.err)
        failures = [check.line() for row in checks for check in row.values() if not check.ok]
        runs.append(dict(masses=list(masses), seed=seed, alpha=ALPHA, restart=int(restart.sum()),
                         ordinary=int((~restart).sum()), input_sha256={key: digest(val) for key, val in fields.items()},
                         max_error=errors, seconds=times, solve_failure=None if solved.ok else solved.line(),
                         direction_failures=failures))
        if previous is not None:
            faults = counterexamples(model, state, previous, solve, direction, mjm, sources, dense, fields, table)
        previous = state
    return dict(device='trn2', dtype='float32', nenv=size, runs=runs, counterexamples=faults)


@pytest.fixture(scope='module', params=SIZES)
def record(request):
    return measure(request.param)


def test_mass_solve(record):
    first, second = record['runs']
    for name in ('M', 'grad'):
        assert first['input_sha256'][name] != second['input_sha256'][name]
    for run in record['runs']:
        assert run['solve_failure'] is None, run['solve_failure']


def test_mixed_direction(record):
    for run in record['runs']:
        assert run['restart'] and run['ordinary']
        assert not run['direction_failures'], '\n'.join(run['direction_failures'])


def test_stale_factor(record):
    assert record['counterexamples']['stale_rejected']


def test_raw_gradient(record):
    assert record['counterexamples']['raw_rejected'] == record['nenv']


SIZE = 129
MASSES = (2, 1)


def problem(mjm):
    sources = []
    dense = np.empty((SIZE, 2, 2))
    for env, angle in enumerate(np.linspace(0.25, 1.5, SIZE)):
        source = mujoco.MjData(mjm)
        source.qpos[1] = angle
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 0 and not source.qfrc_smooth.any()
        mujoco.mj_fullM(mjm, source, dense[env])
        sources.append(source)
    assert np.all(dense[:, 0, 1] > 0)
    scale = np.linspace(1, 2, SIZE, dtype=np.float32)[:, None]
    qacc = scale * np.array([-0.5, 1.0], np.float32)
    search = scale * np.array([1.0, 0.0], np.float32)
    return sources, dense, qacc, search


def gradient(dense, qacc):
    return np.einsum('nij,nj->ni', dense, qacc).astype(np.float32)


def advance(state, grad, search):
    from neuron_sim.runtime import device as _device

    batches = len(state.tensors['grad'])
    indices = np.arange(batches * 128).reshape(batches, 128)
    indices[indices >= state.nenv] = 0
    uploaded = [_device._upload_batch(grad[batch], 'grad', None) for batch in indices]
    return replace(state, tensors={**state.tensors, 'gradold': state.tensors['grad'],
                                   'Mgradold': state.tensors['Mgrad'], 'search': search,
                                   'grad': uploaded, 'Mgrad': [None] * batches,
                                   'next_search': [None] * batches})


@harness_path()
def cg_history_measure():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction

    table = metrics.Tolerances.load()
    mjm = make_model(MASSES)
    model = loader.put_model(mjm)
    sources, dense, qacc, initial = problem(mjm)
    factor = factor_m.build(model)
    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    direction = _cg_signed_direction.build(model)
    packed = np.stack([source.M for source in sources]).astype(np.float32)
    grad = gradient(dense, qacc)
    state = upload(dict(M=packed, grad=grad, search=initial))
    initial_search = state.tensors['search']
    times = {'factor_m': launch(model, state, factor), 'solve_m': launch(model, state, solve)}
    mgrad = read(state, 'Mgrad')
    solved = residual(dense, mgrad, grad, table)
    assert solved.ok, solved.line()
    start = dict(seconds=times, solve_m_residual=float(solved.err), M=digest(packed), grad=digest(grad),
                 Mgrad=digest(mgrad), search=digest(initial))
    rounds = []
    search = initial
    for step, alpha in enumerate((np.full(SIZE, 0.5), np.where(np.arange(SIZE) % 2, -0.25, 0.25)), 1):
        history = initial_search if step == 1 else state.tensors['next_search']
        endpoint = qacc + alpha[:, None] * search
        new_grad = gradient(dense, endpoint)
        state = advance(state, new_grad, history)
        times = {'solve_m': launch(model, state, solve), 'direction': launch(model, state, direction)}
        new_mgrad = read(state, 'Mgrad')
        next_search = read(state, 'next_search')
        solved = residual(dense, new_mgrad, new_grad, table)
        assert solved.ok, solved.line()
        curvature = np.sum(search * (new_grad - grad), axis=1)
        restart = curvature < 0
        np.testing.assert_array_equal(restart, alpha < 0)
        assert np.all(curvature[~restart] > 0)
        assert np.all(grad[:, 0] * new_grad[:, 1] != grad[:, 1] * new_grad[:, 0])
        assert np.all(np.linalg.norm(new_mgrad, axis=1) > 0)
        restarted = np.all(next_search == -new_mgrad, axis=1)
        np.testing.assert_array_equal(restarted, restart)
        if step == 2:
            stale = replace(state, tensors={**state.tensors, 'search': initial_search,
                                            'next_search': [None] * len(history)})
            times['stale_direction'] = launch(model, stale, direction)
            wrong = read(stale, 'next_search')
        errors = {'solve_m_residual': float(solved.err)}
        rejected = []
        for env, source in enumerate(sources):
            args = (mjm, source, qacc[env], search[env], grad[env], mgrad[env], alpha[env],
                    'solve_cg@training', table, 'kernel')
            checks = metrics.check_cg_direction(*args, search=next_search[env], grad=new_grad[env],
                                                Mgrad=new_mgrad[env])
            assert {row.field for row in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
            for row in checks:
                assert row.ok, (step, env, row.line())
                errors[row.field] = max(errors.get(row.field, 0.), row.err)
            if step == 2:
                bad, = metrics.check_cg_direction(*args, search=wrong[env])
                rejected.append(not bad.ok and np.isfinite(bad.err))
        rounds.append(dict(step=step, seconds=times, max_error=errors, keep=int((~restarted).sum()),
                           restart=int(restarted.sum()), alpha=np.unique(alpha).tolist(),
                           input_search=digest(search), gradold=digest(grad), Mgradold=digest(mgrad),
                           grad=digest(new_grad), Mgrad=digest(new_mgrad), search=digest(next_search)))
        qacc, grad, mgrad, search = endpoint, new_grad, new_mgrad, next_search
    faults = {key: int(np.count_nonzero(np.asarray(rejected)[mask]))
              for key, mask in [('keep', ~restart), ('restart', restart)]}
    return dict(device='trn2', dtype='float32', nenv=SIZE, masses=list(MASSES), initial=start, rounds=rounds,
                stale_search_rejected=faults)


@pytest.fixture(scope='module')
def cg_history_record():
    return cg_history_measure()


@pytest.mark.parametrize('step', [0, 1])
def test_history(cg_history_record, step):
    previous = cg_history_record['initial'] if not step else cg_history_record['rounds'][0]
    current = cg_history_record['rounds'][step]
    for old, new in [('grad', 'gradold'), ('Mgrad', 'Mgradold'), ('search', 'input_search')]:
        assert previous[old] == current[new] != current[old]


@pytest.mark.parametrize('branch, counts', [('keep', [SIZE, (SIZE + 1) // 2]), ('restart', [0, SIZE // 2])])
def test_direction_branch(cg_history_record, branch, counts):
    assert [step[branch] for step in cg_history_record['rounds']] == counts


@pytest.mark.parametrize('branch', ['keep', 'restart'])
def test_stale_search(cg_history_record, branch):
    assert cg_history_record['stale_search_rejected'][branch] == cg_history_record['rounds'][1][branch] > 0


ORDERS = {'original': [0, 1, 2], 'permuted': [2, 0, 1]}
CG_PERMUTED_DOFS_SIZE = 7
CG_PERMUTED_DOFS_ALPHA = 0.5


def cg_permuted_dofs_problem():
    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option gravity="0 0 0" solver="CG" jacobian="dense"><flag contact="disable"/></option>
      <worldbody>
        <body>
          <joint name="base" armature="1"/>
          <geom pos="0.5 0 0" size="0.1" mass="3"/>
          <body pos="1 0 0">
            <joint name="middle" armature="0.5"/>
            <geom pos="0.4 0 0" size="0.1" mass="2"/>
            <body pos="0.8 0 0">
              <joint name="tip" armature="0.25"/>
              <geom pos="0.3 0 0" size="0.1" mass="1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <equality>
        <joint joint1="base" joint2="middle" polycoef="0 0.5 0 0 0"/>
        <joint joint1="middle" joint2="tip" polycoef="0 -0.75 0 0 0"/>
      </equality>
    </mujoco>''')
    rng = np.random.default_rng(1487)
    sources = []
    dense = np.empty((CG_PERMUTED_DOFS_SIZE, mjm.nv, mjm.nv))
    search = rng.uniform(-1, 1, (CG_PERMUTED_DOFS_SIZE, mjm.nv)).astype(np.float32)
    grad, old, pre = (np.empty_like(search) for _ in range(3))
    for env, previous in enumerate(search):
        source = mujoco.MjData(mjm)
        source.qfrc_applied[:] = rng.uniform(-2, 2, mjm.nv).astype(np.float32)
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 2
        mujoco.mj_fullM(mjm, source, dense[env])
        jac = source.efc_J.reshape(source.nefc, mjm.nv)
        for step, target in ((env % 2, old), (CG_PERMUTED_DOFS_ALPHA, grad)):
            qacc = step * previous.astype(np.float64)
            mujoco.mj_constraintUpdate(mjm, source, jac @ qacc - source.efc_aref, None)
            target[env] = dense[env] @ qacc - source.qfrc_smooth - source.qfrc_constraint
        solved = np.empty((1, mjm.nv))
        mujoco.mj_solveM(mjm, source, solved, old[env, None].astype(np.float64))
        pre[env] = solved[0]
        sources.append(source)
    assert np.all(np.linalg.eigvalsh(dense) > 0) and np.all(dense != 0)
    assert np.all(np.diff(dense.diagonal(axis1=1, axis2=2)) < 0)
    jacobian = np.stack([source.efc_J.reshape(2, mjm.nv) for source in sources]).astype(np.float32)
    return mjm, sources, dense, dict(grad=grad, gradold=old, Mgradold=pre, search=search, efc_J=jacobian)


def execute(model, kernels, dense, fields, order, original):
    mass = dense[:, order][:, :, order]
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    assert len(rows) == model.nv * (model.nv + 1) // 2
    inputs = {key: values[..., order] for key, values in fields.items()}
    inputs['M'] = mass[:, rows, model.M_colind].astype(np.float32)
    inputs['efc_active'] = np.ones(inputs['efc_J'].shape[:2], np.int32)
    state = upload(inputs)
    state.fields['Jv'] = ((inputs['efc_J'].shape[1],), np.dtype(np.float32))
    state.tensors['Jv'] = [None] * len(state.tensors['grad'])
    seconds = {kernel.segment: launch(model, state, kernel) for kernel in kernels}
    inverse = np.argsort(order)
    output = dict(grad=inputs['grad'][:, inverse], Mgrad=read(state, 'Mgrad')[:, inverse],
                  search=read(state, 'next_search')[:, inverse], Jv=read(state, 'Jv'))
    wrong = None
    if original is not None:
        state.tensors['search'] = original.tensors['search']
        seconds['wrong_history'] = launch(model, state, kernels[2])
        wrong = read(state, 'next_search')[:, inverse]
    record = dict(order=order, seconds=seconds, inputs={key: digest(val) for key, val in inputs.items()},
                  mapped={key: val.tolist() for key, val in output.items() if key != 'grad'})
    return state, output, record, wrong


@harness_path()
def cg_permuted_dofs_measure():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate

    mjm, sources, dense, fields = cg_permuted_dofs_problem()
    model = loader.put_model(mjm)
    assert make_constraint_layout(model).nefc_max == sources[0].nefc
    table = metrics.Tolerances.load()
    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    rate = replace(_linesearch_row_rate.build(model), input_names=('efc_J', 'efc_active', 'next_search'))
    kernels = (factor_m.build(model), solve, _cg_signed_direction.build(model), rate)
    curvature = np.sum(fields['search'] * (fields['grad'] - fields['gradold']), axis=1)
    restart = np.arange(CG_PERMUTED_DOFS_SIZE) % 2 == 1
    assert np.all(curvature[restart] < 0) and np.all(curvature[~restart] > 0)
    runs = {}
    original, baseline, delta = None, {}, {}
    for label, order in ORDERS.items():
        state, output, record, wrong = execute(model, kernels, dense, fields, order, original)
        solved = residual(dense, output['Mgrad'], fields['grad'], table)
        assert solved.ok, solved.line()
        errors = {'solve_m_residual': float(solved.err)}
        rejected = []
        for env, source in enumerate(sources):
            args = (mjm, source, np.zeros(mjm.nv), fields['search'][env], fields['gradold'][env],
                    fields['Mgradold'][env], CG_PERMUTED_DOFS_ALPHA, 'solve_cg@training', table, 'kernel')
            checks = metrics.check_cg_direction(*args, **{key: val[env] for key, val in output.items()})
            assert {row.field for row in checks} == {f'cg:{key}' for key in output}
            for row in checks:
                assert row.ok, (label, env, row.line())
                errors[row.field] = max(errors.get(row.field, 0.), row.err)
                if original is not None:
                    key = row.field.removeprefix('cg:')
                    pair = metrics.check_array(key, output[key][env:env+1], baseline[key][env:env+1].astype(np.float64),
                                               row.floor, row.tol, np.float32)
                    assert pair.ok, (env, pair.line())
                    delta[key] = max(delta.get(key, 0.), float(pair.err))
            if wrong is not None:
                bad, = metrics.check_cg_direction(*args, search=wrong[env])
                if not bad.ok and np.isfinite(bad.err):
                    rejected.append(env)
        if original is None:
            original, baseline = state, output
        record.update(max_error=errors, restarted=np.all(output['search'] == -output['Mgrad'], axis=1).tolist())
        runs[label] = record
    image = machine.image()
    versions = {key: image['versions'][key] for key in ('python', 'numpy', 'mujoco', 'nki', 'neuronx-cc', 'nrtpy',
                                                       'aws-neuronx-runtime-lib')}
    return dict(target=image['target'], core=_device._CORE, versions=versions, dtype='float32',
                nenv=CG_PERMUTED_DOFS_SIZE, alpha=CG_PERMUTED_DOFS_ALPHA, curvature=curvature.tolist(), runs=runs,
                pair_max_error=delta, wrong_history_rejected=rejected,
                sbuf_peak={kernel.segment: kernel.sbuf_peak for kernel in kernels})


@pytest.fixture(scope='module')
def cg_permuted_dofs_record():
    return cg_permuted_dofs_measure()


@pytest.mark.parametrize('label', ORDERS)
@pytest.mark.parametrize('restart', [False, True])
def test_direction_branch_cg_permuted_dofs(cg_permuted_dofs_record, label, restart):
    run = cg_permuted_dofs_record['runs'][label]
    lanes = np.asarray(cg_permuted_dofs_record['curvature']) < 0
    assert np.any(lanes == restart)
    assert np.all(np.asarray(run['restarted'])[lanes == restart] == restart)
    assert np.all(np.any(np.asarray(run['mapped']['Jv'])[lanes == restart] != 0, axis=1))


def test_permutation(cg_permuted_dofs_record):
    original, permuted = cg_permuted_dofs_record['runs'].values()
    for key in ('M', 'grad', 'gradold', 'Mgradold', 'search', 'efc_J'):
        assert original['inputs'][key] != permuted['inputs'][key]
    assert set(cg_permuted_dofs_record['pair_max_error']) == {'grad', 'Mgrad', 'search', 'Jv'}


def test_unpermuted_search(cg_permuted_dofs_record):
    assert cg_permuted_dofs_record['wrong_history_rejected'] == list(range(CG_PERMUTED_DOFS_SIZE))


STEPS = {'ordinary': (0.5, 0.25, 0.25), 'repeat': (0.5, -0.25, -0.25), 'recover': (0.5, -0.25, 0.25)}
GROUPS = {name: np.arange(SIZE) % len(STEPS) == index for index, name in enumerate(STEPS)}


def wrong_directions(model, state, direction, first, seconds):
    faults = {'pre_restart_search': ('search', first['next_search']),
              'forced_restart': ('gradold', state.tensors['grad']),
              'pre_restart_Mgrad': ('Mgradold', first['Mgrad'])}
    outputs = {}
    for name, (field, tensors) in faults.items():
        wrong = replace(state, tensors={**state.tensors, field: tensors, 'next_search': [None] * len(tensors)})
        seconds[name] = launch(model, wrong, direction)
        outputs[name] = read(wrong, 'next_search')
    np.testing.assert_array_equal(outputs['forced_restart'], -read(state, 'Mgrad'))
    return outputs


@harness_path()
def cg_restart_history_measure():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction

    table = metrics.Tolerances.load()
    mjm = make_model(MASSES)
    model = loader.put_model(mjm)
    sources, dense, qacc, search = problem(mjm)
    packed = np.stack([source.M for source in sources]).astype(np.float32)
    grad = gradient(dense, qacc)
    state = upload(dict(M=packed, grad=grad, search=search))
    factor = factor_m.build(model)
    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    direction = _cg_signed_direction.build(model)
    seconds = {'factor_m': launch(model, state, factor), 'solve_m': launch(model, state, solve)}
    mgrad = read(state, 'Mgrad')
    solved = residual(dense, mgrad, grad, table)
    assert solved.ok, solved.line()
    initial = dict(M=digest(packed), grad=digest(grad), Mgrad=digest(mgrad), search=digest(search),
                   solve_m_residual=float(solved.err))
    history = state.tensors['search']
    rounds = []
    rejected = {}
    schedule = np.array(list(STEPS.values()))[np.arange(SIZE) % len(STEPS)]
    for step, alpha in enumerate(schedule.T, 1):
        endpoint = qacc + alpha[:, None] * search
        new_grad = gradient(dense, endpoint)
        state = advance(state, new_grad, history)
        seconds[f'solve_m_{step}'] = launch(model, state, solve)
        seconds[f'direction_{step}'] = launch(model, state, direction)
        new_mgrad = read(state, 'Mgrad')
        next_search = read(state, 'next_search')
        solved = residual(dense, new_mgrad, new_grad, table)
        assert solved.ok, solved.line()
        curvature = np.sum(search * (new_grad - grad), axis=1)
        assert np.all(curvature * alpha > 0)
        restart = np.all(next_search == -new_mgrad, axis=1)
        np.testing.assert_array_equal(restart, alpha < 0)
        assert np.all(np.linalg.norm(new_mgrad, axis=1) > 0)
        if step == 1:
            first = state.tensors
        wrong = wrong_directions(model, state, direction, first, seconds) if step == 3 else {}
        errors = {'solve_m_residual': float(solved.err)}
        for env, source in enumerate(sources):
            args = (mjm, source, qacc[env], search[env], grad[env], mgrad[env], alpha[env],
                    'solve_cg@training', table, 'kernel')
            checks = metrics.check_cg_direction(*args, search=next_search[env], grad=new_grad[env],
                                                Mgrad=new_mgrad[env])
            assert {row.field for row in checks} == {'cg:search', 'cg:grad', 'cg:Mgrad'}
            for row in checks:
                assert row.ok, (step, env, row.line())
                errors[row.field] = max(errors.get(row.field, 0.), row.err)
            if GROUPS['recover'][env]:
                for name, output in wrong.items():
                    bad, = metrics.check_cg_direction(*args, search=output[env])
                    assert bad.field == 'cg:search' and np.isfinite(bad.err)
                    rejected[name] = rejected.get(name, 0) + int(not bad.ok)
        counts = {name: int(restart[mask].sum()) for name, mask in GROUPS.items()}
        rounds.append(dict(step=step, max_error=errors, restart=counts,
                           input_search=digest(read(state, 'search')), gradold=digest(read(state, 'gradold')),
                           Mgradold=digest(read(state, 'Mgradold')), grad=digest(new_grad), Mgrad=digest(new_mgrad),
                           search=digest(next_search)))
        history = state.tensors['next_search']
        qacc, grad, mgrad, search = endpoint, new_grad, new_mgrad, next_search
    return dict(device='trn2', dtype='float32', nenv=SIZE, masses=list(MASSES), batches=[128, SIZE - 128],
                alpha_by_env_mod_3=[dict(group=name, alpha=list(steps)) for name, steps in STEPS.items()],
                initial=initial, rounds=rounds, recovery_rejections=rejected, seconds=seconds)


@pytest.fixture(scope='module')
def cg_restart_history_record():
    return cg_restart_history_measure()


@pytest.mark.parametrize('group', STEPS)
def test_restart_sequence(cg_restart_history_record, group):
    count = int(GROUPS[group].sum())
    assert count > 0
    assert [row['restart'][group] for row in cg_restart_history_record['rounds']] == \
        [count if step < 0 else 0 for step in STEPS[group]]


@pytest.mark.parametrize('step', range(3))
def test_device_history(cg_restart_history_record, step):
    previous = cg_restart_history_record['rounds'][step - 1] if step else cg_restart_history_record['initial']
    current = cg_restart_history_record['rounds'][step]
    for field, history in [('grad', 'gradold'), ('Mgrad', 'Mgradold'), ('search', 'input_search')]:
        assert previous[field] == current[history] != current[field]


@pytest.mark.parametrize('fault', ['pre_restart_search', 'forced_restart', 'pre_restart_Mgrad'])
def test_recovery_rejects(cg_restart_history_record, fault):
    assert cg_restart_history_record['recovery_rejections'][fault] == GROUPS['recover'].sum()


CG_ROW_PERMUTATION_SIZE = 129
CG_ROW_PERMUTATION_ORDERS = np.array([[1, 2, 0, 3, 4], [3, 0, 2, 1, 4], [2, 3, 1, 0, 4]])


def gradient_kernel(model):
    import nki.language as nl

    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.cg import cg_precondition_gradient as _cg_precondition_gradient
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    cx = _conv.Context(1)
    cx.model = model
    fields = dict(efc_J=cx.temp(5, 2), efc_force=cx.temp(5, 1), efc_D=cx.temp(5, 1), efc_aref=cx.temp(5, 1),
                  efc_active=cx.temp(5, 1, nl.int32), equality=cx.temp(5, 1, nl.int32), qacc=cx.temp(2, 1),
                  M=cx.temp(model.nC, 1), qLD=cx.temp(model.nC, 1), qLDiagInv=cx.temp(2, 1))
    jac = fields['efc_J']
    rate = _matvec.emit_jv(cx, jac, fields['qacc'])
    raw = cx.binary('mul', fields['efc_D'], cx.binary('sub', fields['efc_aref'], rate))
    positive = cx.select(cx.binary('lt', raw, 0.), cx.binary('fill', raw, 0.), raw)
    reconstructed = cx.select(fields['efc_active'], cx.select(fields['equality'], raw, positive), 0.)
    force = cx.select(fields['efc_active'], fields['efc_force'], 0.)
    jtf = _matvec.emit_jtf(cx, jac, force)
    grad = cx.binary('sub', _matvec.emit_mp(cx, model, fields['M'], fields['qacc']), jtf)
    mgrad = _cg_precondition_gradient.emit(cx, fields['qLD'], fields['qLDiagInv'], grad)
    return solve_cg._leaf('cg_row_permutation_gradient', cx, fields,
                          dict(row_force=reconstructed, jtf=jtf, grad=grad, Mgrad=mgrad))


def cg_row_permutation_problem():
    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option gravity="0 0 0" solver="CG" jacobian="dense"/>
      <default><joint type="slide" axis="1 0 0" range="0 1"/></default>
      <worldbody><body><joint name="first"/><geom size=".1" mass="2" contype="0" conaffinity="0"/>
        <body><joint name="second"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
      </body></worldbody>
      <equality><joint joint1="first" joint2="second" polycoef="0 1 0 0 0"/></equality>
    </mujoco>''')
    sources = []
    dense = np.empty((CG_ROW_PERMUTATION_SIZE, 2, 2))
    for env in range(CG_ROW_PERMUTATION_SIZE):
        source = mujoco.MjData(mjm)
        source.qpos[:] = [-.1, -.2]
        mujoco.mj_forward(mjm, source)
        mujoco.mj_fullM(mjm, source, dense[env])
        assert (source.ne, source.nf, source.nefc) == (1, 0, 3) and not source.qfrc_smooth.any()
        source.efc_D[:] = [.5, .25, .125]
        source.efc_R[:] = 1 / source.efc_D
        source.efc_aref[:] = np.array([-1, 2, 1] if env % 2 else [-1, -16, -20]) * (1 + env / 256)
        sources.append(source)
    assert np.all(dense[:, 0, 1] != 0)
    return mjm, sources, dense


def rows_at(sources, qacc):
    jac = np.stack([source.efc_J.reshape(3, 2) for source in sources])
    diagonal = np.stack([source.efc_D for source in sources])
    aref = np.stack([source.efc_aref for source in sources])
    force = diagonal * (aref - np.einsum('erv,ev->er', jac, qacc))
    force[:, 1:] = np.maximum(0, force[:, 1:])
    supplied = force.astype(np.float32).astype(np.float64)
    product = np.einsum('erv,er->ev', jac, supplied)
    scale = np.einsum('erv,er->ev', abs(jac), abs(supplied))
    fields = dict(efc_J=jac, efc_D=diagonal, efc_aref=aref, efc_force=force)
    padded = {name: np.pad(value.astype(np.float32), [(0, 0), (0, 2)] + [(0, 0)] * (value.ndim - 2),
                           constant_values=11) for name, value in fields.items()}
    padded['efc_active'] = np.tile(np.array([1, 1, 1, 0, 0], np.int32), (CG_ROW_PERMUTATION_SIZE, 1))
    padded['equality'] = np.tile(np.array([1, 0, 0, 0, 0], np.int32), (CG_ROW_PERMUTATION_SIZE, 1))
    return padded, (product[..., None], scale[..., None])


def run(model, kernels, fields):
    state = upload(fields)
    batches = len(state.tensors['M'])
    for name, width in [('row_force', 5), ('jtf', 2), ('grad', 2)]:
        state.fields[name] = ((width,), np.dtype(np.float32))
        state.tensors[name] = [None] * batches
    times = {kernel.segment: launch(model, state, kernel) for kernel in kernels}
    outputs = {name: read(state, name) for name in ('row_force', 'jtf', 'grad', 'Mgrad', 'next_search')}
    return outputs, times


def check(mjm, sources, dense, table, history, alpha, outputs, expected):
    errors = {'jtf': float(compare((outputs['jtf'][..., None],), (expected,)))}
    reference = np.linalg.solve(dense, outputs['grad'][..., None])[..., 0]
    limits = table.lookup('solve_m', 'qacc_smooth', 'kernel')
    direct = metrics.check_array('qacc_smooth', outputs['Mgrad'], reference, *limits, np.float32)
    assert direct.ok, direct.line()
    solved = residual(dense, outputs['Mgrad'], outputs['grad'], table)
    assert solved.ok, solved.line()
    errors['solve_m_residual'] = float(solved.err)
    for env, source in enumerate(sources):
        checks = metrics.check_cg_direction(
            mjm, source, *(value[env] for value in history), alpha, 'solve_cg@training', table, 'kernel',
            grad=outputs['grad'][env], Mgrad=outputs['Mgrad'][env], search=outputs['next_search'][env])
        assert {row.field for row in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
        for row in checks:
            assert row.ok, (env, row.line())
            errors[row.field] = max(errors.get(row.field, 0.), float(row.err))
    return errors


@harness_path()
def cg_row_permutation_measure():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction

    mjm, sources, dense = cg_row_permutation_problem()
    model = loader.put_model(mjm)
    kernels = factor_m.build(model), gradient_kernel(model), _cg_signed_direction.build(model)
    table = metrics.Tolerances.load()
    packed = np.stack([source.M for source in sources]).astype(np.float32)
    qacc = np.zeros((CG_ROW_PERMUTATION_SIZE, 2), np.float32)
    search = np.tile(np.array([1, .5], np.float32), (CG_ROW_PERMUTATION_SIZE, 1))
    grad = -rows_at(sources, qacc)[1][0][..., 0].astype(np.float32)
    mgrad = np.linalg.solve(dense, grad[..., None])[..., 0].astype(np.float32)
    env = np.arange(CG_ROW_PERMUTATION_SIZE)[:, None]
    rounds = []
    for step, alpha in enumerate((.5, .125)):
        history = qacc, search, grad, mgrad
        endpoint = qacc + alpha * search
        rows, expected = rows_at(sources, endpoint)
        common = dict(M=packed, qacc=endpoint, gradold=grad, Mgradold=mgrad, search=search, grad=grad)
        order = CG_ROW_PERMUTATION_ORDERS[(np.arange(CG_ROW_PERMUTATION_SIZE) + step) % len(CG_ROW_PERMUTATION_ORDERS)]
        shuffled = {key: value[env, order] for key, value in rows.items()}
        inverse = order.argsort(axis=1)
        for key, value in shuffled.items():
            np.testing.assert_array_equal(value[env, inverse], rows[key])
        record = dict(alpha=alpha, order=digest(order), history=[digest(value) for value in history])
        baseline, times = run(model, kernels, common | rows)
        actual, perm_times = run(model, kernels, common | shuffled)
        actual['row_force'] = actual['row_force'][env, inverse]
        wanted = np.where(rows['efc_active'], rows['efc_force'], 0.)
        np.testing.assert_array_equal(baseline['row_force'], wanted)
        for name in baseline:
            np.testing.assert_array_equal(actual[name], baseline[name])
        for label, outputs, seconds in [('original', baseline, times), ('permuted', actual, perm_times)]:
            errors = check(mjm, sources, dense, table, history, alpha, outputs, expected)
            record[label] = dict(seconds=seconds, errors=errors)
        wrong, fault_times = run(model, kernels, common | rows | {'efc_J': shuffled['efc_J']})
        rejected = []
        for index, source in enumerate(sources):
            with pytest.raises(AssertionError):
                compare((wrong['jtf'][index, :, None],), (tuple(value[index] for value in expected),))
            bad, = metrics.check_cg_direction(
                mjm, source, *(value[index] for value in history), alpha, 'solve_cg@training', table, 'kernel',
                search=wrong['next_search'][index])
            rejected.append(not bad.ok and np.isfinite(bad.err))
        record['fault'] = dict(seconds=fault_times, product_rejected=len(rejected),
                               search_rejected=int(np.count_nonzero(rejected)))
        record['outputs'] = {name: digest(value) for name, value in actual.items()}
        record['nonzero_histogram'] = np.bincount(np.count_nonzero(wanted, axis=1)).tolist()
        record['kept'] = int(np.any(actual['next_search'] != -actual['Mgrad'], axis=1).sum())
        rounds.append(record)
        qacc, search, grad, mgrad = endpoint, actual['next_search'], actual['grad'], actual['Mgrad']
    return dict(device='trn2', dtype='float32', batches=[128, 1], orders=CG_ROW_PERMUTATION_ORDERS.tolist(),
                rounds=rounds, kernels={kernel.segment: dict(sbuf=kernel.sbuf_peak, instructions=kernel.instructions)
                                        for kernel in kernels})


@pytest.fixture(scope='module')
def trace():
    return cg_row_permutation_measure()


@pytest.mark.parametrize('step', [0, 1])
def test_row_identity(trace, step):
    current = trace['rounds'][step]
    assert current['nonzero_histogram'] == [0, 65, 0, 64]
    assert current['original']['errors'] == current['permuted']['errors']


@pytest.mark.parametrize('step', [0, 1])
def test_jacobian_only(trace, step):
    fault = trace['rounds'][step]['fault']
    assert fault['product_rejected'] == fault['search_rejected'] == CG_ROW_PERMUTATION_SIZE


def test_history_cg_row_permutation(trace):
    first, second = trace['rounds']
    assert second['history'][1:] == [first['outputs'][key] for key in ('next_search', 'grad', 'Mgrad')]
    assert first['order'] != second['order'] and first['kept'] > 0 and second['kept'] > 0


CASES = {'ordinary': 1, 'restart': 1, 'mixed': 129}
CG_PRECONDITIONER_REFRESH_MASSES = {'A': (2, 1), 'B': (1, 4)}


def cg_preconditioner_refresh_make_model(masses):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option solver="CG" gravity="0 0 0" jacobian="dense"/>
      <default>
        <joint type="slide"/>
        <geom size=".1" contype="0" conaffinity="0"/>
        <equality solimp=".5 .5 .01"/>
      </default>
      <worldbody>
        <body>
          <joint name="a" armature=".5"/>
          <geom mass="{masses[0]}"/>
          <body>
            <joint name="b" armature=".25"/>
            <geom mass="{masses[1]}"/>
          </body>
        </body>
      </worldbody>
      <equality>
        <joint joint1="a" joint2="b" polycoef="0 2 0 0 0"/>
        <joint joint1="b"/>
      </equality>
    </mujoco>""")


def cg_preconditioner_refresh_problem(mjm, case):
    size = CASES[case]
    scale = 1 + np.arange(size, dtype=np.float32)[:, None] / 128
    search = scale * np.array([1, .25], np.float32)
    restart = np.arange(size) % 2 == 0 if case == 'mixed' else np.full(size, case == 'restart')
    alpha = np.where(restart, -.25, .25)
    start = -alpha[:, None] * search
    sources = []
    dense = np.empty((size, 2, 2))
    grad = np.empty_like(search)
    gradold = np.empty_like(search)
    old = np.empty_like(search)
    for env, qacc in enumerate(start):
        data = mujoco.MjData(mjm)
        data.qfrc_applied[:] = scale[env] * np.array([-2., 1.])
        mujoco.mj_forward(mjm, data)
        assert data.nefc == 2 and not data.efc_aref.any()
        mujoco.mj_fullM(mjm, data, dense[env])
        jac = data.efc_J.reshape(2, 2)
        mujoco.mj_constraintUpdate(mjm, data, jac @ qacc, None)
        gradold[env] = dense[env] @ qacc - data.qfrc_smooth - data.qfrc_constraint
        solution = np.empty((1, 2))
        mujoco.mj_solveM(mjm, data, solution, gradold[env, None].astype(float))
        old[env] = solution[0]
        mujoco.mj_constraintUpdate(mjm, data, np.zeros(2), None)
        grad[env] = -data.qfrc_smooth - data.qfrc_constraint
        sources.append(data)
    assert np.all(np.linalg.eigvalsh(dense) > 0) and np.all(dense[:, 0, 1] != 0)
    jacobian = np.stack([data.efc_J for data in sources]).reshape(size, 2, 2).astype('f')
    assert np.all(grad != 0) and np.all(jacobian @ search[..., None] != 0)
    curvature = np.sum(search * (grad - gradold), axis=1)
    np.testing.assert_array_equal(np.sign(curvature), np.sign(alpha))
    fields = dict(M=np.stack([data.M for data in sources]).astype('f'), efc_J=jacobian,
                  grad=grad, gradold=gradold, Mgradold=old, search=search)
    return sources, dense, fields, start, alpha


def leaves(model):
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    context = _conv.Context(1)
    jacobian = context.temp(2, model.nv)
    search = context.temp(model.nv, 1)
    product = solve_cg._leaf('cg_preconditioner_refresh_jv', context, dict(efc_J=jacobian, next_search=search),
                             dict(Jv=_matvec.emit_jv(context, jacobian, search)))
    return factor_m.build(model), solve, _cg_signed_direction.build(model), product


def cg_preconditioner_refresh_execute(model, state, kernels):
    from neuron_sim.runtime import device as _device

    launches = []
    outputs = {}
    for kernel in kernels:
        records = []
        _device._launch(model, state, kernel, records)
        assert [row['nenv'] for row in records] == ([128, 1] if state.nenv == 129 else [1])
        assert all(row['executed'] == 'chip' and row['seconds'] > 0 for row in records)
        launches.extend(records)
    for kernel in kernels:
        for field in kernel.output_names or kernel.writes:
            outputs[field] = read(state, field)
    return launches, outputs


def cg_preconditioner_refresh_counterexamples(model, state, previous, kernels):
    _, solve, direction, product = kernels
    faults = {}
    for name, kernel, bindings in (
        ('swapped', solve, {key: previous.tensors[key] for key in ('qLD', 'qLDiagInv')}),
        ('stale', direction, {'Mgrad': previous.tensors['Mgrad']}),
        ('raw', product, {'next_search': state.tensors['grad']}),
    ):
        targets = {key: [None] * len(state.tensors[key]) for key in kernel.output_names or kernel.writes}
        wrong = replace(state, tensors={**state.tensors, **bindings, **targets})
        launches, outputs = cg_preconditioner_refresh_execute(model, wrong, [kernel])
        faults[name] = dict(launches=launches, outputs=outputs)
    return faults


def score(mjm, sources, dense, fields, start, alpha, outputs, faults, table):
    solved = residual(dense, outputs['Mgrad'], fields['grad'], table)
    assert solved.ok, solved.line()
    jacobian = fields['efc_J'].astype(float)
    direction = outputs['next_search'][..., None]
    product_error = compare([outputs['Jv'][..., None]], [(jacobian @ direction, abs(jacobian) @ abs(direction))])
    errors = dict(solve_m_residual=float(solved.err), matvec=float(product_error))
    for fault in faults.values():
        fault['rejected'] = 0
    for env, source in enumerate(sources):
        args = (mjm, source, start[env], fields['search'][env], fields['gradold'][env],
                fields['Mgradold'][env], alpha[env], 'solve_cg@training', table, 'kernel')
        checks = metrics.check_cg_direction(*args, grad=fields['grad'][env], Mgrad=outputs['Mgrad'][env],
                                            search=outputs['next_search'][env], Jv=outputs['Jv'][env])
        assert {row.field for row in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search', 'cg:Jv'}
        for row in checks:
            assert row.ok, (env, row.line())
            errors[row.field] = max(errors.get(row.field, 0.), float(row.err))
        if faults:
            lane = slice(env, env + 1)
            swapped = residual(dense[lane], faults['swapped']['outputs']['Mgrad'][lane], fields['grad'][lane], table)
            stale, = metrics.check_cg_direction(*args, search=faults['stale']['outputs']['next_search'][env])
            raw, = metrics.check_cg_direction(*args, Jv=faults['raw']['outputs']['Jv'][env])
            for name, result in (('swapped', swapped), ('stale', stale), ('raw', raw)):
                faults[name]['rejected'] += int(not result.ok and np.isfinite(result.err))
    return errors


@harness_path()
def cg_preconditioner_refresh_measure(case):
    table = metrics.Tolerances.load()
    models = {key: cg_preconditioner_refresh_make_model(masses)
              for key, masses in CG_PRECONDITIONER_REFRESH_MASSES.items()}
    model = loader.put_model(models['A'])
    kernels = leaves(model)
    runs = []
    previous = None
    for key in 'ABA':
        mjm = models[key]
        for name in ('M_rowadr', 'M_rownnz', 'M_colind'):
            np.testing.assert_array_equal(getattr(mjm, name), getattr(model, name))
        sources, dense, fields, start, alpha = cg_preconditioner_refresh_problem(mjm, case)
        state = upload(fields)
        state.fields['Jv'] = ((2,), np.dtype(np.float32))
        state.tensors['Jv'] = [None] * len(state.tensors['grad'])
        launches, outputs = cg_preconditioner_refresh_execute(model, state, kernels)
        faults = cg_preconditioner_refresh_counterexamples(model, state, previous, kernels) \
            if previous is not None else {}
        errors = score(mjm, sources, dense, fields, start, alpha, outputs, faults, table)
        runs.append(dict(matrix=key, inputs=fields, alpha=alpha, launches=launches, outputs=outputs,
                         max_error=errors, faults=faults))
        previous = state
    return json.loads(json.dumps(runs, default=lambda array: array.tolist(), allow_nan=False))


@pytest.fixture(scope='module', params=CASES)
def cg_preconditioner_refresh_record(request):
    return request.param, cg_preconditioner_refresh_measure(request.param)


def test_refresh_and_restore(cg_preconditioner_refresh_record):
    _, (first, changed, restored) = cg_preconditioner_refresh_record
    assert first['inputs'] == restored['inputs'] and first['outputs'] == restored['outputs']
    assert first['inputs']['M'] != changed['inputs']['M']
    for field in ('grad', 'search', 'efc_J'):
        assert first['inputs'][field] == changed['inputs'][field]
    for field in ('Mgrad', 'next_search', 'Jv'):
        before, after = (np.asarray(run['outputs'][field]) for run in (first, changed))
        assert np.all(before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0])


def test_direction_and_projection(cg_preconditioner_refresh_record):
    _, runs = cg_preconditioner_refresh_record
    for run in runs:
        outputs = run['outputs']
        restarted = np.all(np.asarray(outputs['next_search']) == -np.asarray(outputs['Mgrad']), axis=1)
        np.testing.assert_array_equal(restarted, np.asarray(run['alpha']) < 0)
        assert np.all(np.asarray(outputs['Jv']) != 0)


@pytest.mark.parametrize('fault', ['swapped', 'stale', 'raw'])
def test_reject_miswiring(cg_preconditioner_refresh_record, fault):
    case, runs = cg_preconditioner_refresh_record
    for run in runs[1:]:
        assert run['faults'][fault]['rejected'] == CASES[case]
        if fault == 'raw':
            jacobian = np.asarray(run['inputs']['efc_J'])
            grad = np.asarray(run['inputs']['grad'])
            np.testing.assert_array_equal(run['faults'][fault]['outputs']['Jv'], (jacobian @ grad[..., None])[..., 0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_projection_simulators(tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm = cg_preconditioner_refresh_make_model(CG_PRECONDITIONER_REFRESH_MASSES['A'])
    product = leaves(loader.put_model(mjm))[-1]
    fields = cg_preconditioner_refresh_problem(mjm, 'mixed')[2]
    args = tuple(fields[name][:128].reshape(shape) for name, shape in zip(('efc_J', 'search'), product.shapes,
                                                                         strict=True))
    jacobian, direction = (array.astype(float) for array in args)
    expected = [(jacobian @ direction, abs(jacobian) @ abs(direction))]
    with _testing.simulator_only():
        simulated = product.simulate_batch(*args)
    compiled, _, counts = compile_program(product, args, tmp_path)
    compare(simulated, expected)
    compare(compiled, expected)


CG_EQUAL_NORM_ALPHA = 0.5
CG_EQUAL_NORM_SIZE = 129


def cg_equal_norm_problem():
    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option solver="CG" gravity="0 0 0" jacobian="dense"/>
      <worldbody>
        <body><joint name="parent" type="slide"/><geom size=".1" mass="1"/>
          <body pos="1 0 0"><joint name="child" type="slide"/><geom size=".1" mass="1"/></body>
        </body>
      </worldbody>
      <equality>
        <joint joint1="parent" solimp=".5 .5 .01"/>
        <joint joint1="parent" joint2="child" solimp=".75 .75 .01"/>
      </equality>
    </mujoco>''')
    circle = [(left, right) for left in range(-25, 26) for right in range(-25, 26)
              if left**2 + right**2 == 25**2]
    chords = [(start, end) for start in circle for end in circle if start[0] < end[0]
              and start[0] * end[1] != start[1] * end[0]]
    sources = []
    dense = np.empty((CG_EQUAL_NORM_SIZE, 2, 2))
    search = np.empty((CG_EQUAL_NORM_SIZE, 2), np.float32)
    gradold = np.empty_like(search)
    grad = np.empty_like(search)
    for env in range(CG_EQUAL_NORM_SIZE):
        start, end = np.array(chords[env // 2]) * (3 / 16)
        if env % 2:
            start, end = -end, -start
        data = mujoco.MjData(mjm)
        data.qfrc_applied[:] = -start
        mujoco.mj_forward(mjm, data)
        mujoco.mj_fullM(mjm, data, dense[env])
        jac = data.efc_J.reshape(2, 2)
        assert jac[:, 0].all() and not data.efc_aref.any() and dense[env, 0, 1] != 0
        hessian = dense[env] + jac.T @ (data.efc_D[:, None] * jac)
        search[env] = np.linalg.solve(hessian, end - start) / CG_EQUAL_NORM_ALPHA
        for target, step in ((gradold, 0.), (grad, CG_EQUAL_NORM_ALPHA)):
            qacc = step * search[env].astype(float)
            mujoco.mj_constraintUpdate(mjm, data, jac @ qacc - data.efc_aref, None)
            target[env] = dense[env] @ qacc - data.qfrc_smooth - data.qfrc_constraint
        np.testing.assert_array_equal([gradold[env], grad[env]], [start, end])
        sources.append(data)
    packed = np.stack([data.M for data in sources]).astype(np.float32)
    return mjm, sources, dense, dict(M=packed, grad=gradold, search=search), grad


@harness_path()
def cg_equal_norm_measure():
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction

    mjm, sources, dense, initial, grad = cg_equal_norm_problem()
    table = metrics.Tolerances.load()
    model = loader.put_model(mjm)
    factor = factor_m.build(model)
    solve = replace(solve_m.build(model), input_names=('qLD', 'qLDiagInv', 'grad'), output_names=('Mgrad',))
    direction = _cg_signed_direction.build(model)
    runs = []
    for order in (np.arange(CG_EQUAL_NORM_SIZE), np.roll(np.arange(CG_EQUAL_NORM_SIZE), 1), np.arange(1),
                  np.arange(7)):
        state = upload({name: values[order] for name, values in initial.items()})
        times = {'factor_m': launch(model, state, factor), 'old_solve': launch(model, state, solve)}
        state = advance(state, grad[order], state.tensors['search'])
        times['solve_m'] = launch(model, state, solve)
        times['direction'] = launch(model, state, direction)
        actual = {name: read(state, name) for name in (*direction.reads, 'next_search')}
        np.testing.assert_array_equal(actual['gradold'], initial['grad'][order])
        np.testing.assert_array_equal(actual['grad'], grad[order])
        np.testing.assert_array_equal(actual['search'], initial['search'][order])
        errors = {}
        for suffix in ('old', ''):
            solved = residual(dense[order], actual['Mgrad' + suffix], actual['grad' + suffix], table)
            assert solved.ok, solved.line()
            errors[('old_' if suffix else '') + solved.field] = float(solved.err)
        faults = {}
        for port in ('grad', 'Mgrad'):
            bad = replace(state, tensors={**state.tensors, port: state.tensors[port + 'old'],
                                          'next_search': [None] * len(state.tensors['search'])})
            times[port + '_stale'] = launch(model, bad, direction)
            faults[port + '_stale'] = read(bad, 'next_search')
        if len(order) > 1:
            faults['swapped'] = np.roll(actual['next_search'], 1, axis=0)
        rejected = {name: [] for name in faults}
        for lane, env in enumerate(order):
            args = (mjm, sources[env], np.zeros(2), actual['search'][lane], actual['gradold'][lane],
                    actual['Mgradold'][lane], CG_EQUAL_NORM_ALPHA, 'solve_cg@training', table, 'kernel')
            checks = metrics.check_cg_direction(*args, grad=actual['grad'][lane], Mgrad=actual['Mgrad'][lane],
                                                search=actual['next_search'][lane])
            assert {row.field for row in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
            for row in checks:
                assert row.ok, (env, row.line())
                errors[row.field] = max(errors.get(row.field, 0.), row.err)
            for name, values in faults.items():
                bad, = metrics.check_cg_direction(*args, search=values[lane])
                if not bad.ok and np.isfinite(bad.err):
                    rejected[name].append(int(env))
        runs.append(dict(order=order.tolist(), seconds=times, max_error=errors, rejected=rejected,
                         fields={name: values.tolist() for name, values in actual.items()}))
    return dict(device='trn2', dtype='float32', alpha=CG_EQUAL_NORM_ALPHA, qacc0=[0, 0], mass=dense[0].tolist(),
                runs=runs)


@pytest.fixture(scope='module')
def cg_equal_norm_record():
    return cg_equal_norm_measure()


def test_equal_norm_turns(cg_equal_norm_record):
    fields = cg_equal_norm_record['runs'][0]['fields']
    old, new, search = (np.asarray(fields[key]) for key in ('gradold', 'grad', 'search'))
    for values in (old, new):
        np.testing.assert_array_equal(np.sum(values**2, axis=1), (75 / 16)**2)
    assert np.unique(np.sum(old * new, axis=1)).size > 1
    assert np.all(np.sum(search * (new - old), axis=1) > 0)
    assert np.all(old[:, 0] * new[:, 1] != old[:, 1] * new[:, 0])


def test_same_search_distinct_conjugate_terms(cg_equal_norm_record):
    fields = cg_equal_norm_record['runs'][0]['fields']
    search, grad, pre, result = (np.asarray(fields[key]) for key in ('search', 'grad', 'Mgrad', 'next_search'))
    np.testing.assert_array_equal(search[:-1:2], search[1::2])
    projection = np.sum(search * grad, axis=1)
    term = result + pre
    distinct = np.any(term[:-1:2] != term[1::2], axis=1)
    assert distinct.all()
    assert np.any(projection[:-1:2] != projection[1::2])
    assert np.all(np.any(term != 0, axis=1))


@pytest.mark.parametrize('field', [*(name for name, _, _ in ops.get('cg_signed_direction').inputs), 'next_search'])
def test_permutation_cg_equal_norm(cg_equal_norm_record, field):
    first, second = cg_equal_norm_record['runs'][:2]
    assert second['order'][-1] != CG_EQUAL_NORM_SIZE - 1 and second['order'][0] == CG_EQUAL_NORM_SIZE - 1
    restored = np.asarray(second['fields'][field])[np.argsort(second['order'])]
    np.testing.assert_array_equal(restored, first['fields'][field])


@pytest.mark.parametrize('size', [1, 7])
def test_partial_batch(cg_equal_norm_record, size):
    full = cg_equal_norm_record['runs'][0]['fields']
    small, = [run for run in cg_equal_norm_record['runs'] if len(run['order']) == size]
    for name, values in full.items():
        np.testing.assert_array_equal(small['fields'][name], values[:size])


@pytest.mark.parametrize('fault', ['grad_stale', 'Mgrad_stale', 'swapped'])
def test_reject_wrong_direction(cg_equal_norm_record, fault):
    for run in cg_equal_norm_record['runs']:
        if fault != 'swapped' or len(run['order']) > 1:
            assert sorted(run['rejected'][fault]) == sorted(run['order'])


CG_DIRECTION_HISTORY_SIZES = (1, 7, 129)
CG_DIRECTION_HISTORY_ALPHA = 0.125


def cg_direction_history_problem():
    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option gravity="0 0 0" solver="CG"/>
      <worldbody>
        <body><joint name="a" type="slide" range="-1 1"/>
          <geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
        <body><joint name="b" type="slide"/>
          <geom size=".1" mass="2" contype="0" conaffinity="0"/></body>
      </worldbody>
      <equality><joint joint1="a" joint2="b" polycoef="0 .5 0 0 0" solimp=".5 .5 .01"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = (1, -.5)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, np.float32)
    assert source.nefc == 1 and data.efc_active[0, 0] and not data.efc_active[0, 1:].any()
    np.testing.assert_array_equal(data.efc_J[0, 0], source.efc_J)
    return mjm, source, model, data


def gradients(mjm, source, points):
    grad = np.empty_like(points)
    pre = np.empty_like(points)
    product = np.empty(mjm.nv)
    rate = np.empty(source.nefc)
    solution = np.empty((1, mjm.nv))
    for index, point in enumerate(points.astype(np.float64)):
        mujoco.mj_mulM(mjm, source, product, point)
        mujoco.mj_mulJacVec(mjm, source, rate, point)
        mujoco.mj_constraintUpdate(mjm, source, rate - source.efc_aref, None)
        grad[index] = product - source.qfrc_smooth - source.qfrc_constraint
        mujoco.mj_solveM(mjm, source, solution, grad[index, None].astype(np.float64))
        pre[index] = solution[0]
    return grad, pre


def first_inputs(mjm, source, size):
    """Paired histories differ only in sign. Adjust the start to reach the same endpoint."""
    pairs = np.arange(size) // 2
    forward = np.column_stack((1 + pairs % 5 / 8, (pairs % 7 - 3) / 8)).astype(np.float32)
    gradold, preold = gradients(mjm, source, -CG_DIRECTION_HISTORY_ALPHA * forward)
    grad, pre = gradients(mjm, source, np.zeros_like(forward))
    forward[1::2] *= -1
    return dict(search=forward, grad=grad, Mgrad=pre, gradold=gradold, Mgradold=preold)


def cg_direction_history_execute(model, data, kernels, fields, resident=None, *, reuse=False):
    from neuron_sim.runtime import device as _device

    size = len(fields['search'])
    indices = np.arange((size + 127) // 128 * 128).reshape(-1, 128)
    indices[indices >= size] = 0
    state = _device.DeviceData(size, np.float32, {}, {}, {})
    jac = data.efc_J.copy()
    jac[~data.efc_active] = (2, 3)
    for name, values in dict(fields, efc_J=jac, efc_active=data.efc_active.astype(np.int32)).items():
        if name == 'search' and resident is not None:
            state.tensors[name] = resident
        else:
            batch = np.broadcast_to(values, (size, *values.shape[1:]))
            state.tensors[name] = [_device._upload_batch(batch[rows], name, None) for rows in indices]
    for name, width in (('next_search', model.nv), ('Jv', jac.shape[1])):
        state.fields[name] = ((width,), np.dtype(np.float32))
        state.tensors[name] = [None] * len(indices)
    if reuse:
        state.tensors['next_search'] = state.tensors['search']
        kernels = kernels[1:]
    times = {kernel.segment: launch(model, state, kernel) for kernel in kernels}
    search, rate = read(state, 'next_search'), read(state, 'Jv')
    np.testing.assert_array_equal(rate[:, 1:], 0)
    return search, rate[:, :1], state.tensors['next_search'], times


def cg_direction_history_score(mjm, source, table, start, fields, search, rate):
    checks = []
    for index, previous in enumerate(fields['search']):
        results = metrics.check_cg_direction(
            mjm, source, start[index], previous, fields['gradold'][index], fields['Mgradold'][index],
            CG_DIRECTION_HISTORY_ALPHA, 'solve_cg@training', table, 'kernel', search=search[index], Jv=rate[index],
            grad=fields['grad'][index], Mgrad=fields['Mgrad'][index])
        row = {result.field: result for result in results}
        assert row.keys() == {'cg:search', 'cg:Jv', 'cg:grad', 'cg:Mgrad'}
        checks.append(row)
    return checks


@harness_path()
def cg_direction_history_measure(size):
    from neuron_sim.solver.cg import cg_signed_direction as _cg_signed_direction
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate

    mjm, source, model, data = cg_direction_history_problem()
    table = metrics.Tolerances.load()
    direction = _cg_signed_direction.build(model)
    projection = replace(_linesearch_row_rate.build(model), input_names=('efc_J', 'efc_active', 'next_search'))
    kernels = direction, projection
    fields = first_inputs(mjm, source, size)
    start = -CG_DIRECTION_HISTORY_ALPHA * fields['search']
    resident = None
    runs = []
    for phase in ('switch', 'recovery'):
        search, rate, resident, times = cg_direction_history_execute(model, data, kernels, fields, resident)
        checks = cg_direction_history_score(mjm, source, table, start, fields, search, rate)
        failures = [item.line() for row in checks for item in row.values() if not item.ok]
        assert not failures, '\n'.join(failures[:3])
        dy = np.sum(fields['search'] * (fields['grad'] - fields['gradold']), axis=1)
        restart = dy < mujoco.mjMINVAL
        np.testing.assert_array_equal(restart, (np.arange(size) % 2 == 1) & (phase == 'switch'))
        np.testing.assert_array_equal(np.all(search == -fields['Mgrad'], axis=1), restart)
        slope = np.sum(fields['grad'].astype(np.float64) * search, axis=1)
        assert np.all(slope < 0)
        faults = {}
        timings = {'correct': times}
        for fault in ('reuse', 'negate'):
            inputs = fields if fault == 'reuse' else dict(fields, search=-fields['search'])
            wrong, product, _, timings[fault] = cg_direction_history_execute(model, data, kernels, inputs,
                                                                             reuse=fault == 'reuse')
            bad = cg_direction_history_score(mjm, source, table, start, fields, wrong, product)
            faults[fault] = {name: sum(not row[name].ok for row in bad) for name in ('cg:search', 'cg:Jv')}
        runs.append(dict(phase=phase, restart=int(restart.sum()), max_slope=float(slope.max()),
                         max_error={name: max(row[name].err for row in checks) for name in checks[0]},
                         max_error_ratio=max(item.err / item.tol for row in checks for item in row.values()),
                         inputs={key: digest(value) for key, value in fields.items()}, search=digest(search),
                         Jv=digest(rate), rejected=faults, seconds=timings))
        if phase == 'switch':
            start = np.zeros_like(search)
            grad, pre = gradients(mjm, source, CG_DIRECTION_HISTORY_ALPHA * search)
            fields = dict(search=search, grad=grad, Mgrad=pre, gradold=fields['grad'], Mgradold=fields['Mgrad'])
    return dict(device='trn2', dtype='float32', nenv=size, alpha=CG_DIRECTION_HISTORY_ALPHA, runs=runs,
                sbuf_bytes={kernel.segment: kernel.sbuf_peak for kernel in kernels})


@pytest.fixture(scope='module', params=CG_DIRECTION_HISTORY_SIZES)
def cg_direction_history_record(request):
    return cg_direction_history_measure(request.param)


def test_paired_history(cg_direction_history_record):
    mjm, source, _, _ = cg_direction_history_problem()
    fields = first_inputs(mjm, source, cg_direction_history_record['nenv'])
    for name, values in fields.items():
        np.testing.assert_array_equal(values[:-1:2], -values[1::2] if name == 'search' else values[1::2])
    assert cg_direction_history_record['runs'][0]['restart'] == cg_direction_history_record['nenv'] // 2


def test_descent_and_recovery(cg_direction_history_record):
    first, second = cg_direction_history_record['runs']
    assert first['max_slope'] < 0 and second['max_slope'] < 0
    assert second['inputs']['search'] == first['search'] and not second['restart']
    assert second['search'] != first['search'] and second['Jv'] != first['Jv']


@pytest.mark.parametrize('fault', ('reuse', 'negate'))
def test_reject_history(cg_direction_history_record, fault):
    for run in cg_direction_history_record['runs']:
        assert run['rejected'][fault] == {'cg:search': cg_direction_history_record['nenv'],
                                          'cg:Jv': cg_direction_history_record['nenv']}
