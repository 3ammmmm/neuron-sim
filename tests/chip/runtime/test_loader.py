"""Real Trainium probes and committed constraint state on both sides of friction loss.

Opposing torques on separate branches of a floating tree, on trn2.
"""

from collections import Counter
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.chip_probe import Probe
from tests.solver.linesearch import test_friction_search_chain as chain
from tests.solver.newton_directions import test_cone_newton_direction as cone
from tests.chip.solver.test_post_body_net_force import POST, READS, WRITES, _build
from tests.chip.rigid.test_tendon import TABLE
from tests.chip.actuation.test_transmission import overwrite
from tests.rigid.tendons.test_shared_tendon_power import _reference as _shared_tendon_power_reference
from tests.support.segment_chip_measure import kernel_compare, runner, segments
from tests.chip.solver.test_cg_next_direction import ALPHA, batch, build, score, point
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

LANES = {
    'rise': (-.5, -.5, 1., 1.),
    'fall': (.5, .5, -1., 2.),
    'forward': (-1., 3., .5, 2.),
    'reverse': (1., -3., -2., .5),
    'inside': (.125, .75, .5, 1.5),
    'zero': (-.5, 3., 0., 2.),
    'out': (.125, 3., 1., 1.),
}


def problem(kind, count):
    friction = 'frictionloss="1" solimpfriction=".8 .8 .01" solreffriction="0 -1"'
    fixed = f'<tendon><fixed {friction}><joint joint="slide" coef="1"/></fixed></tendon>'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" solver="Newton" tolerance="1e-5" ls_tolerance="1" ls_iterations="4">
        <flag island="disable"/></option><worldbody><body>
        <joint name="slide" type="slide" {friction if kind == 'dof' else ''}/>
        <geom size=".1" mass="1"/></body></worldbody>{fixed if kind == 'tendon' else ''}</mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    lanes = np.resize(list(LANES), count)
    losses = mjm.dof_frictionloss if kind == 'dof' else mjm.tendon_frictionloss
    row_type = getattr(mujoco.mjtConstraint, 'mjCNSTR_FRICTION_' + kind.upper())
    sources, starts, directions = [], [], []
    for lane in lanes:
        residual, drive, direction, loss = LANES[lane]
        losses[0] = loss
        source = mujoco.MjData(mjm)
        source.qvel[0] = -.2
        source.qfrc_applied[0] = .25 + drive * loss
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 1 and source.efc_type.item() == row_type
        assert source.M.item() == source.efc_J.item() == 1 and source.efc_frictionloss.item() == loss
        sources.append(source)
        starts.append(source.efc_aref.item() + residual * loss)
        directions.append(direction * loss)
    data = loader.put_data(mjm, sources, model, np.float32)
    np.testing.assert_array_equal(data.efc_frictionloss[:, 0], [LANES[name][3] for name in lanes])
    cases = np.where(np.isin(lanes, ['rise', 'fall']), 'bracket', lanes)
    return SimpleNamespace(model=model, mjm=mjm, sources=sources, data=data, budget=4, lanes=lanes, cases=cases,
                           start=np.array(starts, np.float32), direction=np.array(directions, np.float32))


def launch(batch, probe):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    count = batch.data.nenv
    inputs = {key: getattr(batch.data, key) for key in kernel.reads if key not in ('qacc', 'search')}
    inputs.update(qacc=batch.start, search=batch.direction)
    state = _device.DeviceData(count, np.float32, {}, {}, {})
    for name in set(kernel.reads + kernel.writes):
        dtype = np.int32 if 'active' in name else np.float32
        state.fields[name] = ((), np.dtype(dtype))
        state.tensors[name] = []
    for arrays in kernel.batches(SimpleNamespace(nenv=count, **inputs)):
        for name, array in zip(kernel.reads, arrays, strict=True):
            state.tensors[name].append(_device._upload_batch(array.reshape(128), name, None))
        for name in set(kernel.writes) - inputs.keys():
            state.tensors[name].append(None)
    calls = []
    _device._launch(probe, state, kernel, calls)
    assert [call['nenv'] for call in calls] == [min(128, count - start) for start in range(0, count, 128)]
    assert all(call['executed'] == 'chip' and call['seconds'] > 0 for call in calls)
    assert state.written == set(kernel.writes)
    batch.result = _testing.resident_view(batch.model, state).read(*kernel.writes)
    assert all(np.isfinite(array).all() for array in batch.result.values())
    return calls


@pytest.fixture(scope='module', params=['dof', 'tendon'])
def run(request):
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        model = problem(request.param, 1).model
        probe = Probe(chain.build(model, 1, None))

        def execute(count):
            batch = problem(request.param, count)
            batch.metrics, batch.tols, batch.level = metrics, metrics.Tolerances.load(), 'kernel'
            batch.calls = launch(batch, probe)
            report(batch)
            return batch

        yield execute


@pytest.fixture(scope='module')
def mixed(run):
    return run(129)


def region(force, active):
    return 'inside' if active else ('positive' if force < 0 else 'negative')


@pytest.mark.parametrize('lane', LANES)
def test_reversal(mixed, lane):
    errors = []
    for env in np.flatnonzero(mixed.lanes == lane):
        actual = chain.row(mixed, env)
        errors.append(chain.check(mixed, env, actual))
        if lane in ('rise', 'fall', 'forward', 'reverse'):
            sign = np.sign(mixed.direction[env])
            assert actual['force0'] * sign > 0 > actual['force1'] * sign
            assert not actual['active0'] and not actual['active1']
            assert actual['source_index'] > 1 and actual['alpha'] != actual['step1']
            if lane in ('rise', 'fall'):
                assert actual['active'] and actual['source_index'] < actual['neval'] - 1


@pytest.mark.parametrize('count', [1, 7])
def test_short_batch(run, count):
    batch = run(count)
    for env in range(count):
        chain.check(batch, env, chain.row(batch, env))


def report(batch):
    trials, commits = Counter(), Counter()
    for env in range(batch.data.nenv):
        actual = chain.row(batch, env)
        for index in range(int(actual['neval'])):
            trials[region(actual[f'force{index}'], actual[f'active{index}'])] += 1
        commits[region(actual['efc_force'], actual['active'])] += 1
    if batch.data.nenv >= len(LANES):
        assert trials.keys() == commits.keys() == {'negative', 'inside', 'positive'}


def test_committed_update_against_c(mixed):
    actual = mixed.result
    expected = {key: [] for key in ('efc_force', 'qfrc_constraint', 'cost', 'gauss')}
    for env, source in enumerate(mixed.sources):
        replay = copy(source)
        position = float(actual['qacc'][env])
        residual = replay.efc_J * position - replay.efc_aref
        penalty = np.empty(1)
        mujoco.mj_constraintUpdate(mixed.mjm, replay, residual, penalty)
        assert actual['active'][env] == (replay.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
        gauss = .5 * (position - replay.qacc_smooth.item())**2
        expected['gauss'].append(gauss)
        expected['cost'].append(gauss + penalty.item())
        expected['efc_force'].append(replay.efc_force.item())
        expected['qfrc_constraint'].append(replay.qfrc_constraint.item())
    for name, values in expected.items():
        field = 'solver_cost' if name in ('cost', 'gauss') else name
        floor, tol = mixed.tols.lookup(chain.KEY, field, 'chip')
        result = mixed.metrics.check_array(field, actual[name], np.array(values), floor, tol, np.float32)
        assert result.ok, result.line()


def test_witnesses(mixed):
    for env in (0, 1):
        actual = chain.row(mixed, env)
        assert actual['neval'] == 4 and actual['source_index'] == 2
        assert actual['delta2'] < actual['delta1'] and actual['delta2'] < actual['delta3']


@pytest.mark.parametrize('lane', ['rise', 'fall'])
def test_reject_first_crossing(mixed, lane):
    env = list(LANES).index(lane)
    actual = chain.row(mixed, env)
    chain.check(mixed, env, actual)
    actual.update(source_index=1, alpha=actual['step1'], improvement=-actual['delta1'], efc_force=actual['force1'])
    with pytest.raises(AssertionError, match='adoption'):
        chain.check(mixed, env, actual)


@pytest.mark.parametrize('lane', ['rise', 'fall'])
def test_reject_stale_response(mixed, lane):
    env = list(LANES).index(lane)
    actual = chain.row(mixed, env)
    chain.check(mixed, env, actual)
    for key, stale in [('force1', actual['force0']), ('delta1', actual['delta0']),
                       ('efc_force', actual['force1']), ('cost', actual['start_cost'])]:
        with pytest.raises(AssertionError, match=key):
            chain.check(mixed, env, actual | {key: stale})


ANGLES = (0, 23, -47, 71)
FAULTS = ('swap_rows', 'old_residual', 'old_force', 'old_curvature')
STATE = mujoco.mjtConstraintState
REGIONS = (STATE.mjCNSTRSTATE_CONE, STATE.mjCNSTRSTATE_SATISFIED, STATE.mjCNSTRSTATE_QUADRATIC)


def _rotation(degrees):
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., cosine, -sine], [0., sine, cosine]])


def _case(mjm, lane, angle):
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    assert data.nefc == 6 and list(data.contact.efc_address) == [0, 3]
    fri = np.column_stack((data.contact.mu, data.contact.friction[:, :2]))
    np.testing.assert_array_equal(fri[:, 1], fri[:, 2])
    point = np.array([.25, -.5, .125, .375])
    data.qfrc_smooth[:] = [.5, -.25, .375, -.125]
    rows = np.array([[[1., .25, 0., .5], [.5, -1., .25, 0.], [0., .75, -.5, .25]],
                     [[-.25, 1., .5, 0.], [.75, .25, 0., -.5], [-.5, .5, .25, 1.]]])
    rows[0, 1, 2] += (lane // 3) / 256
    region = lane % 3
    residual = np.array([[.25, 1. + (lane // 3) / 512, -.75], [-.125, .75, 1.]])
    if region:
        residual[:, 0] = 4. if region == 1 else -4.
    rotation = np.stack((_rotation(angle), _rotation(-angle)))
    jac = (rotation @ rows).reshape(6, 4)
    jar = (rotation @ residual[..., None])[..., 0]
    data.efc_J[:] = jac.ravel()
    data.efc_D[:] = np.repeat([2., 1.5], 3)
    data.efc_R[:] = 1 / data.efc_D
    data.efc_aref[:] = jac @ point - jar.ravel()
    mujoco.mj_constraintUpdate(mjm, data, jar.ravel(), None)
    np.testing.assert_array_equal(data.efc_state, int(REGIONS[region]))
    return SimpleNamespace(data=data, M=data.M, qacc=point, smooth=data.qfrc_smooth, jac=jac, jar=jar,
                           force=data.efc_force, active=np.ones(6, np.int32), diag=data.efc_D, fri=fri)


def _launch(model, program, cases, fault=None, base=None):
    from neuron_sim.runtime import device as _device

    count = len(cases)
    fields = {name: np.stack([getattr(case, name) for case in cases]) for name in program.reads}
    if fault == 'swap_rows':
        fields['jac'][:, [1, 2]] = fields['jac'][:, [2, 1]]
    elif fault == 'old_residual':
        fields['jar'] = np.stack([case.jar for case in base])
    elif fault == 'old_force':
        fields['force'] = np.stack([case.force for case in base])
    elif fault == 'old_curvature':
        np.testing.assert_array_equal(fields['jac'][0], fields['jac'][2])
        fields['jar'][0] = fields['jar'][2]
    batches = list(program.batches(SimpleNamespace(nenv=count, **fields)))
    packed = _device.DeviceData(count, np.float32, {}, {}, {})
    for index, name in enumerate(program.reads):
        packed.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name in program.writes:
        packed.fields[name] = ((1, model.nv, model.nv if name in ('H', 'lower') else 1), np.dtype(np.float32))
        packed.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(model, packed, program, launches)
    assert [item['nenv'] for item in launches] == ([7] if count == 7 else [128, 1])
    assert all(item['executed'] == 'chip' for item in launches)
    outputs = [_device.read_field(packed, name)[:, 0] for name in program.writes]
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in outputs)
    matrix, lower, grad, search = outputs
    return list(zip(matrix, lower, grad[..., 0], search[..., 0], strict=True)), [item['seconds'] for item in launches]


def _rules(metrics, table, mjm, case, grad, search):
    checks = metrics.check_newton_direction(mjm, case.data, case.qacc, cone.KEY, table, 'kernel',
                                            search=search, grad=grad)
    return {check.field: check for check in checks}


def _measure(context, cases, base, angle):
    model, program, mjm, metrics, table = context
    outputs, seconds = _launch(model, program, cases)
    peaks = {}
    rotation = np.stack((_rotation(angle), _rotation(-angle)))
    for lane, (case, original, output) in enumerate(zip(cases, base, outputs, strict=True)):
        expected, gradient, direction = cone._dense(mjm, case)
        for value, reference in zip((expected, gradient, direction), cone._dense(mjm, original), strict=True):
            assert cone._ratio(value, reference, tol=16 * np.finfo(float).eps) <= 1
        force = rotation @ original.force.reshape(2, 3, 1)
        assert cone._ratio(case.force, force.ravel(), tol=16 * np.finfo(float).eps) <= 1
        matrix, lower, grad, search = output
        np.testing.assert_array_equal(np.triu(lower, 1), 0)
        ratios = dict(H=cone._ratio(matrix, expected), L=cone._ratio(lower, np.linalg.cholesky(expected)))
        rules = _rules(metrics, table, mjm, case, grad, search)
        for name, actual, target in [('grad', grad, gradient), ('search', search, direction)]:
            rule = rules['newton:' + name]
            assert rule.ok, (angle, lane, rule.line())
            ratios[name] = max(rule.err / rule.tol, cone._ratio(actual, target, rule.floor, rule.tol))
        matrix, grad, search = (value.astype(float) for value in (matrix, grad, search))
        scale = abs(matrix) @ abs(search) + abs(grad) + 1
        ratios['residual'] = np.max(abs(matrix @ search + grad) / (cone.BOUND * scale))
        condition = np.linalg.cond(expected, np.inf)
        ratios['forward'] = cone._ratio(search, direction, tol=cone.BOUND * condition)
        assert all(value <= 1 for value in ratios.values()), (angle, lane, ratios)
        for name, value in dict(ratios, cond_inf=condition).items():
            peaks[name] = max(peaks.get(name, 0.), value)
    witnesses = [dict(lane=index, region=REGIONS[index].name, H01=float(matrix[0, 1]),
                      grad=grad.tolist(), search=search.tolist())
                 for index, (matrix, _, grad, search) in enumerate(outputs[:3])]
    return dict(degrees=[angle, -angle], seconds=seconds, checked=len(cases), maxima=peaks, samples=witnesses)


def _reject(context, cases, base, fault):
    model, program, mjm, metrics, table = context
    outputs, seconds = _launch(model, program, cases, fault, base)
    matrix, lower, grad, search = outputs[0]
    if fault == 'old_curvature':
        np.testing.assert_array_equal(matrix, outputs[2][0])
        np.testing.assert_array_equal(lower, outputs[2][1])
        assert cone._ratio(matrix, cone._dense(mjm, cases[2])[0]) <= 1
    expected, _, _ = cone._dense(mjm, cases[0])
    rules = _rules(metrics, table, mjm, cases[0], grad, search)
    ratios = dict(H=cone._ratio(matrix, expected), L=cone._ratio(lower, np.linalg.cholesky(expected)),
                  **{name: rule.err / rule.tol for name, rule in rules.items()})
    assert (ratios['H'] > 1) == (fault != 'old_force')
    assert (ratios['L'] > 1) == (fault != 'old_force')
    assert rules['newton:grad'].ok == (fault in ('old_residual', 'old_curvature'))
    assert not rules['newton:search'].ok
    return dict(fault=fault, degrees=[23, -23], seconds=seconds, lane=0, ratios=ratios)


def _context():
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string(cone.XML)
    mjm.pair_friction[:, 1] = mjm.pair_friction[:, 0]
    model = loader.put_model(mjm).cast(np.float32)
    return model, cone._build(model), mjm, metrics, metrics.Tolerances.load()


def _samples(context, count, angle):
    return [_case(context[2], lane, angle) for lane in range(count)]


@pytest.fixture(scope='module')
def context():
    with pytest.MonkeyPatch.context():
        yield _context()


@pytest.mark.parametrize('count', [7, 129])
@pytest.mark.parametrize('angle', ANGLES)
def test_basis(context, count, angle):
    _measure(context, _samples(context, count, angle), _samples(context, count, 0), angle)


@pytest.mark.parametrize('count', [7, 129])
@pytest.mark.parametrize('fault', FAULTS)
def test_rejected(context, count, fault):
    _reject(context, _samples(context, count, 23), _samples(context, count, 0), fault)


LOADS = {'off': (0, 0), 'balanced': (1, -1), 'remove_tip': (0, -1), 'remove_right': (1, 0),
         'partial': (1, -.5), 'swap': (-1, 1)}
SIZES = (1, 7, 129)


def _device():
    scene = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body name="base"><freejoint/>
        <inertial pos=".25 0 0" mass="4" diaginertia="2 2 1"/>
        <body name="left" pos="1 .5 0"><joint type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 .5" mass="2" diaginertia="1 .75 .5"/>
          <body name="tip" pos=".5 0 1">
            <inertial pos="0 .5 0" mass="1" diaginertia=".5 .5 .25"/>
          </body>
        </body>
        <body name="right" pos="-1 -.5 .5"><joint type="slide" axis="1 0 0"/>
          <inertial pos="0 0 -.5" mass="1" diaginertia=".25 .5 .5"/>
        </body>
      </body></worldbody></mujoco>''')
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 2, 1])
    np.testing.assert_array_equal(scene.body_dofnum, [0, 6, 1, 0, 1])
    return scene, Probe(replace(_build(loader.put_model(scene)), segment='floating_couples'))


def _frames(scene, size, factors):
    rows = []
    for lane in range(size):
        data = mujoco.MjData(scene)
        data.qpos[:3] = (lane / 8, -1, 2)
        if lane % 2:
            data.qpos[3:7] = (.5, .5, .5, .5)
        data.qpos[-1] = (lane % 5 - 2) / 2
        if lane:
            data.qvel[:] = (1, -2, .5, 1, -1, .5, 2, -1)
        mujoco.mj_forward(scene, data)
        assert data.nefc == data.ncon == 0
        if lane:
            data.qacc[:] = (lane / 16, 1, -1, 2, .5, -1, -2, 1)
        data.xfrc_applied[3:, 3:] = np.outer(factors, [4 + lane / 8, -3, 2 + lane % 7])
        mujoco.mj_rnePostConstraint(scene, data)
        rows.append(data)
    return {name: np.stack([getattr(row, name) for row in rows]) for name in (*READS, 'cfrc_ext', 'cfrc_int')}


def _reference(frames):
    inertia = frames['cinert']
    tensor = inertia[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    moment = inertia[..., 6:9]

    def multiply(motion):
        angular, linear = np.split(motion, 2, axis=-1)
        return (np.matvec(tensor, angular) + np.cross(moment, linear),
                inertia[..., 9:] * linear - np.cross(moment, angular))

    torque, force = multiply(frames['cacc'])
    spin, momentum = multiply(frames['cvel'])
    omega, velocity = np.split(frames['cvel'], 2, axis=-1)
    torque += np.cross(omega, spin) + np.cross(velocity, momentum)
    force += np.cross(omega, momentum)
    applied = frames['xfrc_applied']
    np.testing.assert_array_equal(applied[..., :3], 0)
    external = np.roll(applied, 3, axis=-1)
    local = np.concatenate((torque, force), axis=-1) - external
    total = local.copy()
    total[:, 2] = local[:, 2] + local[:, 3]
    total[:, 0] = total[:, 1] = local[:, 1:].sum(axis=1)
    return external, local, total


def _check(frames, outputs):
    from tests.support import kernel_contract_checks as _testing

    internal = frames['cfrc_int']
    local = internal.copy()
    local[:, 0] -= internal[:, 1]
    local[:, 1] -= internal[:, 2] + internal[:, 4]
    local[:, 2] -= internal[:, 3]
    mujoco_reference = (frames['cfrc_ext'], local, internal)
    errors = {}
    for name, result, reference, target in zip(WRITES, outputs, _reference(frames), mujoco_reference, strict=True):
        field = 'cfrc_int' if name == 'net_force' else name
        testing.assert_fields({field: result}, {field: target}, POST, dtype=np.float32)
        _testing.assert_kernel_fields(POST, '*', {field: result}, {field: reference.astype(np.float32)})
        np.testing.assert_array_equal(result, reference, err_msg=name)
        np.testing.assert_array_equal(result, target, err_msg=name)
        errors[name] = np.abs(result - target).max(axis=(0, 2)).tolist()
    return errors


def _run(device, size, case):
    scene, probe = device
    frames = _frames(scene, size, LOADS[case])
    lanes = np.arange(128 * ((size + 127) // 128))
    lanes[size:] = 0
    probe.bind(*(frames[name][lanes, None].astype(np.float32) for name in READS))
    elapsed = probe.launch()
    assert len(elapsed) == len(lanes) // 128
    fields = probe.read()
    for field in fields:
        np.testing.assert_array_equal(field[size:], field[lanes[size:]])
    outputs = tuple(field[:size, 0] for field in fields)
    return outputs, elapsed, _check(frames, outputs)


@pytest.fixture(scope='module')
def device():
    return _device()


@pytest.fixture(scope='module', params=SIZES)
def replay(device, request):
    return {case: _run(device, request.param, case)[0] for case in LOADS}


@pytest.mark.parametrize('case', list(LOADS)[1:])
def test_branch_transmission(replay, case):
    external, local, total = replay[case]
    _, unloaded, baseline = replay['off']
    delta = total - baseline
    np.testing.assert_array_equal(local - unloaded, -external)
    np.testing.assert_array_equal(delta[:, 3:], -external[:, 3:])
    np.testing.assert_array_equal(delta[:, 2], delta[:, 3])
    np.testing.assert_array_equal(delta[:, 1], delta[:, 2] + delta[:, 4])
    np.testing.assert_array_equal(delta[:, 0], delta[:, 1])
    np.testing.assert_array_equal(delta[..., 3:], 0)
    if case in ('balanced', 'swap'):
        assert np.all(np.any(total[0, 2:, :3] != 0, axis=-1))
        np.testing.assert_array_equal(total[0, :2], 0)
        np.testing.assert_array_equal(delta[:, :2], 0)
        np.testing.assert_array_equal(replay['balanced'][2] + replay['swap'][2], 2 * baseline)
    else:
        assert np.all(np.any(delta[:, 1, :3] != 0, axis=-1))
        if case == 'partial':
            np.testing.assert_array_equal(2 * delta[:, 1], delta[:, 2])
        else:
            np.testing.assert_array_equal(delta[:, 2 if case == 'remove_tip' else 4], 0)


SCALES = {'base': (1, 1), 'positive': (.5, 2), 'negative': (-2, -.5), 'mixed': (-.5, 4)}
INVARIANT = ('actuator_length', 'actuator_moment', 'actuator_velocity', 'actuator_force', 'qfrc_actuator')
TENDON_SCALE_FAULTS = {
    'length_only': {'ten_J', 'actuator_moment', 'ten_velocity', 'actuator_velocity',
                    'actuator_force', 'qfrc_actuator'},
    'unsigned_velocity': {'actuator_velocity', 'actuator_force', 'qfrc_actuator'},
}


def _tendon_scale_build(scales):
    from tests.chip.rigid.test_tendon import CHAIN

    left, right = scales
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <worldbody><body><joint name="x" type="slide" axis="1 0 0"/>
        <joint name="y" type="slide" axis="0 1 0"/><geom size=".1"/></body></worldbody>
      <tendon>
        <fixed name="a"><joint joint="x" coef="{1.5 * left}"/><joint joint="y" coef="{-left}"/></fixed>
        <fixed name="b"><joint joint="x" coef="{.5 * right}"/><joint joint="y" coef="{right}"/></fixed>
      </tendon><actuator>
        <general tendon="a" gear="{-2 / left}" gainprm="2" biastype="affine" biasprm=".25 -.5 -.75"/>
        <general tendon="b" gear="{1 / right}" gainprm="1.5" biastype="affine" biasprm="-.125 .25 -1"/>
      </actuator></mujoco>''')
    model = loader.put_model(source).cast(np.float32)
    assert tuple(CHAIN) == ('tendon', 'transmission', 'velocity', 'actuation')
    probes = {name: Probe(stage.build(model)) for name, (stage, _) in CHAIN.items()}
    return source, model, probes


def _inputs(model, size):
    data = loader.make_data(model, size, np.float32)
    rows = np.arange(size)
    data.qpos[:, 0] = .25 + (rows // 3) / 512
    data.qpos[:, 1] = -.125 + (rows // 3 % 5) / 32
    directions = np.array([[1, -2], [-1, 2], [0, 0], [2, 3], [2, -1], [1, 0], [0, 1]])
    data.qvel[:] = directions[rows % len(directions)] * (.25 + (rows // 7)[:, None] / 64)
    data.ctrl[:] = (.375, -.25)
    return data


def _tendon_scale_launch(model, probes, data, fault=None, base=None):
    from tests.support import kernel_contract_checks as _testing

    fields = [field for probe in probes.values() for field in probe.kernel.writes]
    poisoned = {field: np.full_like(getattr(data, field), 17) for field in fields}
    view = _testing.resident_view(model, data.replace(**poisoned))
    for name, probe in probes.items():
        probe.view = view
        assert len(probe.launch()) == (data.nenv + 127) // 128
        if name == 'tendon' and fault == 'length_only':
            overwrite(view, 'ten_J', base.ten_J)
        if name == 'velocity' and fault == 'unsigned_velocity':
            overwrite(view, 'actuator_velocity', -view.read('actuator_velocity')['actuator_velocity'])
    return data.replace(**view.read(*fields))


def _compare(source, model, data, actual, fault=None):
    from tests.chip.rigid.test_tendon import CHAIN

    states = _shared_tendon_power_reference(source, data)
    ratios, rejected = {}, {}
    for name, (_, numpy_ref) in CHAIN.items():
        spec = segments.get(name)
        snapshots = [runner.snapshot(spec, source, state, {}) for state in states]
        case = runner.Case(spec, name, '*', 'inline', None, data.nenv, 1790, 0, 1,
                           source, source, states, snapshots, {})
        got = {field: getattr(actual, field) for field in spec.writes}
        assert all(value.dtype == np.float32 for value in got.values() if value.dtype.kind == 'f')
        checks = runner.compare(case, got, TABLE, 'float32', np.float32)
        assert {item.field for item in checks} == set(spec.writes)
        for item in checks:
            if not item.ok:
                assert fault and item.kind == 'value' and np.isfinite(item.err) and item.err > item.tol, item.line()
                rejected[item.field] = float(item.err / item.tol)
        if not fault:
            reference = numpy_ref.run(model, data)
            want = {field: getattr(reference, field) for field in spec.writes}
            local = kernel_compare.kernel_vs_reference(case, got, want, TABLE, 'chip')
            assert local and all(item.ok for item in local), [item.line() for item in local if not item.ok]
            ratios[name] = [max(float(item.err / item.tol) for item in group if item.tol)
                            for group in (checks, local)]
            data = data.replace(**got)
    if fault:
        assert rejected.keys() == TENDON_SCALE_FAULTS[fault]
        return rejected
    return ratios


def _power(data, actual):
    moment = np.array([-2., 1.])[:, None] * np.array([[1.5, -1.], [.5, 1.]])
    length = data.qpos @ moment.T
    velocity = data.qvel @ moment.T
    force = data.ctrl * np.array([2., 1.5]) + [.25, -.125] + length * [-.5, .25] + velocity * [-.75, -1.]
    expected = (force * velocity).sum(axis=1)
    joint = (actual.qfrc_actuator.astype(np.float64) * data.qvel).sum(axis=1)
    motor = (actual.actuator_force.astype(np.float64) * actual.actuator_velocity).sum(axis=1)
    return dict(joint=float(np.max(abs(joint - expected))), motor=float(np.max(abs(motor - expected))))


def _tendon_scale_run(bundle, key, size, base=None, fault=None):
    source, model, probes = bundle
    data = _inputs(model, size)
    actual = _tendon_scale_launch(model, probes, data, fault, base)
    errors = _compare(source, model, data, actual, fault)
    residual = _power(data, actual)
    if fault:
        assert all(np.isfinite(value) and value > 0 for value in residual.values())
        return dict(rejected=errors, power_abs=residual)
    assert residual == {'joint': 0, 'motor': 0}
    if size >= 3:
        bias = actual.actuator_velocity[:2] * [-.75, -1.]
        assert np.all(bias[0] != 0)
        np.testing.assert_array_equal(bias[0], -bias[1])
        np.testing.assert_array_equal(actual.actuator_force[:2] - actual.actuator_force[2], bias)
    if base is not None:
        scale = np.array(SCALES[key])
        np.testing.assert_array_equal(actual.ten_length, base.ten_length * scale)
        np.testing.assert_array_equal(actual.ten_J, base.ten_J * scale[:, None])
        np.testing.assert_array_equal(actual.ten_velocity, base.ten_velocity * scale)
        for name in INVARIANT:
            np.testing.assert_array_equal(getattr(actual, name), getattr(base, name), err_msg=name)
    return actual, dict(errors=errors, power_abs=residual)


@pytest.fixture(scope='module')
def devices():
    return {key: _tendon_scale_build(scales) for key, scales in SCALES.items()}


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('key', ['positive', 'negative', 'mixed'])
def test_scale(devices, key, size):
    base, _ = _tendon_scale_run(devices['base'], 'base', size)
    _tendon_scale_run(devices[key], key, size, base)


@pytest.mark.parametrize('fault', TENDON_SCALE_FAULTS)
def test_reject(devices, fault):
    base, _ = _tendon_scale_run(devices['base'], 'base', 129)
    _tendon_scale_run(devices['negative'], 'negative', 129, base, fault)


def _resources(bundle):
    from neuron_sim.runtime import conv as _conv

    result = {}
    for name, probe in bundle[2].items():
        stats = probe.stats
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        result[name] = {key: stats[key] for key in ('instructions', 'sbuf_bytes_per_partition',
                                                    'build_sbuf_bytes_per_partition')}
    return result


def _report(devices):
    base, record = _tendon_scale_run(devices['base'], 'base', 129)
    runs = {'base': record}
    for key, bundle in devices.items():
        if key != 'base':
            runs[key] = _tendon_scale_run(bundle, key, 129, base)[1]
    faults = {fault: _tendon_scale_run(devices['negative'], 'negative', 129, base, fault)
              for fault in TENDON_SCALE_FAULTS}
    return dict(target='trn2', dtype='float32', G=1, nenv=129, launches_per_stage=2,
                execution='four separate resident kernels', scales=SCALES,
                metric='stage max error/tolerance [C float32, reference chip]; power_abs vs unscaled analytic map',
                resources={key: _resources(bundle) for key, bundle in devices.items()}, runs=runs, faults=faults)


SIGNS = np.array([-1, 1, 1, -1, 1], dtype=np.float32)
ORDER = 'ABAB'


def cg_row_rate_refresh_problem(label, mapping):
    case = copy(point(label))
    case.data = copy(case.data)
    jac = case.data.efc_J.reshape(5, 3)
    if mapping == 'B':
        jac *= SIGNS[:, None]
    case.inputs = dict(case.inputs, efc_J=jac.copy())
    return case


def validate(kernel, outputs, labels, mapping, table):
    values = dict(zip(kernel.writes, outputs, strict=True))
    for array in values.values():
        assert array.dtype == np.float32 and np.isfinite(array).all()
    records = {}
    for label in np.unique(labels):
        lanes = np.flatnonzero(labels == label)
        case = cg_row_rate_refresh_problem(int(label), mapping)
        actual = {}
        for name, array in values.items():
            column = array[lanes, 0, :, 0]
            np.testing.assert_array_equal(column, np.broadcast_to(column[0], column.shape))
            actual[name] = column[0]
        first, = metrics.check_cg_direction(case.model, case.data, np.zeros(3), None, None, None, 0.,
                                            'solve_cg@training', table, 'kernel', Mgrad=actual['Mgradold'])
        assert first.ok, first.line()
        checks = score(case, actual, 'Jv', table)
        assert all(row.ok for row in checks.values()), [row.line() for row in checks.values()]
        jac = case.inputs['efc_J'].astype(np.float32)
        np.testing.assert_array_equal(actual['Jv'], jac @ actual['search'])
        np.testing.assert_array_equal(actual['stale_Jv'], jac @ -actual['Mgradold'])
        wrong = score(case, actual, 'stale_Jv', table)
        assert {key for key, row in wrong.items() if not row.ok} == {'cg:Jv'}
        records[str(label)] = dict(search=actual['search'].tolist(), Jv=actual['Jv'].tolist(),
                                   Mgrad=actual['Mgrad'].tolist(), Mgradold=actual['Mgradold'].tolist(),
                                   beta=actual['beta'].item(), history_Jv=actual['stale_Jv'].tolist(),
                                   history_ratio=wrong['cg:Jv'].err / wrong['cg:Jv'].tol,
                                   ratios={key: row.err / row.tol for key, row in checks.items()})
    return records


def compare_maps(label, current, previous, mapping, table):
    for key in ('search', 'Mgrad', 'Mgradold', 'beta'):
        assert current[key] == previous[key]
    rate = np.asarray(current['Jv'])
    np.testing.assert_array_equal(rate, SIGNS * previous['Jv'])
    assert np.all(rate[[0, 2, 3, 4]] != 0)
    actual = {key: np.asarray(current[key], np.float32) for key in ('search', 'Mgrad', 'Mgradold')}
    actual['old_Jv'] = np.asarray(previous['Jv'], np.float32)
    wrong = score(cg_row_rate_refresh_problem(label, mapping), actual, 'old_Jv', table)
    assert {key for key, row in wrong.items() if not row.ok} == {'cg:Jv'}
    return wrong['cg:Jv'].err / wrong['cg:Jv'].tol


@harness_path()
def measure():
    from neuron_sim.runtime import device as _device

    table = metrics.Tolerances.load()
    kernel = build(loader.put_model(point(0).model))
    probe = Probe(kernel)
    runs, cases = [], {}
    for size in (1, 7, 129):
        labels = np.arange(size) % 6
        args = batch(kernel, labels)
        probe.bind(*args)
        original = args[kernel.reads.index('efc_J')]
        previous = None
        for mapping in ORDER:
            if previous is not None:
                jac = original if mapping == 'A' else original * SIGNS[:, None]
                _device.write(probe.view._data, 'efc_J', np.arange(len(jac)), jac, probe.view._recorder)
            times = probe.launch()
            assert len(times) == (size + 127) // 128 and np.isfinite(times).all() and min(times) > 0
            records = validate(kernel, probe.read(), labels, mapping, table)
            rejected = {}
            for key, record in records.items():
                label = int(key)
                inputs = {name: value.tolist() for name, value in point(label).inputs.items()}
                case = cases.setdefault(key, dict(inputs_A=inputs))
                assert case.setdefault(mapping, record) == record
                if previous is not None:
                    rejected[key] = compare_maps(label, record, previous[key], mapping, table)
            runs.append(dict(nenv=size, mapping=mapping, execute_us=times, old_J_ratio=rejected))
            previous = records
    return dict(device='trn2', dtype='float32', kernel=kernel.segment, alpha=ALPHA,
                source='point(env % 6): MuJoCo M, gradients and equality J; search0 = -Mgradold',
                B_row_signs=SIGNS.tolist(), cases=cases, runs=runs, resources=probe.stats)


@pytest.fixture(scope='module')
def measured():
    return measure()


@pytest.mark.parametrize('label', range(6))
def test_row_refresh(measured, label):
    case = measured['cases'][str(label)]
    for mapping in 'AB':
        record = case[mapping]
        assert record['beta'] != 0 and record['history_ratio'] > 1
        assert max(record['ratios'].values()) <= 1
    transitions = [run['old_J_ratio'][str(label)] for run in measured['runs'] if str(label) in run['old_J_ratio']]
    assert len(transitions) == (9 if label == 0 else 6) and min(transitions) > 1


@pytest.mark.simulator
@pytest.mark.compiled
@harness_path()
def test_simulation_levels(tmp_path):
    from tests.support import kernel_contract_checks as _testing

    kernel = build(loader.put_model(point(0).model))
    labels = np.arange(6)
    args = batch(kernel, labels)
    args[kernel.reads.index('efc_J')][:] *= SIGNS[:, None]
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    compiled, _, _ = compile_program(kernel, args, tmp_path)
    for outputs in (simulated, compiled):
        validate(kernel, outputs, labels, 'B', metrics.Tolerances.load())
