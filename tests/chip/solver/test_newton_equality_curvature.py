"""Rebuild a Newton direction across compensating and isolated rank-one changes.

Replay successive equality sets through three standalone trn2 programs.
"""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_direction_witness import MODEL_XML
from tests.chip.solver.test_newton_mass_base import KEY, _launch
from tests.support import machine
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import harness_path, metrics
from tests.chip.primitives.test_chol import (
    _digest,
    _load,
    _validate,
    _workspace as _newton_curvature_withdrawal_workspace,
)

pytestmark = pytest.mark.chip

SIZES = (1, 7, 129)
EPS = 16 * float(np.finfo(np.float32).eps)
PHASES = ('A', 'B', 'A_return')


@dataclass
class Experiment:
    base: np.ndarray
    jac: np.ndarray
    grad: np.ndarray
    groups: list
    changed: np.ndarray
    runs: list
    equal_split: tuple


def _systems(nenv):
    xml = MODEL_XML.replace('<joint joint1="y"', '<joint joint1="x" joint2="y" polycoef="0 -.5 0 0 0"')
    models = [mujoco.MjModel.from_xml_string(xml) for _ in range(2)]
    models[1].eq_solimp[:] = models[0].eq_solimp[::-1]
    env = np.arange(nenv)
    grad = np.stack((-4 - env / 64, 2 - env / 128), axis=1).astype(np.float32)
    mass = np.empty((2, 2))
    groups = []
    for swapped in (False, True):
        pairs = []
        for index, reverse in enumerate((env % 2 == 1) ^ (swapped & (env % 3 != 1))):
            model = models[int(reverse)]
            state = mujoco.MjData(model)
            state.qfrc_applied[:] = -grad[index]
            mujoco.mj_forward(model, state)
            assert state.ne == state.nefc == 2 and not state.efc_aref.any()
            np.testing.assert_array_equal(-state.qfrc_smooth, grad[index])
            mujoco.mj_fullM(model, state, mass)
            if not groups and not pairs:
                base = mass.copy()
                raw = state.M.copy()
                jac = state.efc_J.reshape(2, 2).copy()
                assert jac.all() and jac[0] @ jac[1] != 0 and np.linalg.det(jac) != 0
            np.testing.assert_array_equal(mass, base)
            np.testing.assert_array_equal(state.M, raw)
            np.testing.assert_array_equal(state.efc_J, jac.ravel())
            pairs.append((model, state))
        weights = np.stack([state.efc_D for _, state in pairs]).astype(np.float32)
        assert (weights > 0).all()
        groups.append((weights, pairs))
    first, second = (group[0] for group in groups)
    np.testing.assert_array_equal(first.sum(axis=1), second.sum(axis=1))
    changed = env % 3 != 1
    np.testing.assert_array_equal(first != second, np.broadcast_to(changed[:, None], first.shape))
    return loader.put_model(models[0]), raw, base, jac, grad, groups, changed


def _upload(data, name, values):
    from neuron_sim.runtime import device as _device

    rows = np.arange(128 * ((data.nenv + 127) // 128))
    rows[rows >= data.nenv] = 0
    data.tensors[name] = [_device._upload_batch(values[batch, None], name, None) for batch in rows.reshape(-1, 128)]


def _workspace(raw, jac, grad):
    from neuron_sim.runtime import device as _device

    nenv = len(grad)
    data = _device.DeviceData(nenv, np.float32, {}, {}, {})
    _upload(data, 'M', np.tile(raw.astype(np.float32), (nenv, 1)))
    _upload(data, 'efc_J', np.tile(jac.astype(np.float32), (nenv, 1, 1)))
    _upload(data, 'efc_active', np.ones((nenv, 2, 1), np.int32))
    _upload(data, 'grad', grad)
    data.tensors['rhs'] = data.tensors['grad']
    for name, shape in dict(mass=(2, 2), lower=(2, 2), failed=(1, 1), solution=(2, 1), direction=(2,)).items():
        data.fields[name] = ((1, *shape), np.dtype(np.int32 if name == 'failed' else np.float32))
        data.tensors[name] = [None] * len(data.tensors['M'])
    return data


def _consume(model, data, weights):
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    launches = []
    _upload(data, 'efc_D', weights[..., None])
    programs = [_newton_mass_base.build(model), _newton_equality_curvature.build(model),
                _chol.build(model), _newton_direction.build(model)]
    for program in programs:
        _device._launch(model, data, program, launches)
        if program.segment == '_newton_equality_curvature':
            data.tensors['matrix'] = data.tensors['h'] = data.tensors['mass']
    expected = [(program.segment, 'chip', min(128, data.nenv - start))
                for program in programs for start in range(0, data.nenv, 128)]
    assert [(item['kernel'], item['executed'], item['nenv']) for item in launches] == expected
    outputs = {name: _device.read_field(data, name)[:, 0] for name in data.fields}
    assert all(np.isfinite(value).all() for value in outputs.values())
    assert not outputs['failed'].any()
    return outputs, launches


def _curvature(base, jac, weights, actual):
    terms = weights[:, :, None, None] * jac[None, :, :, None] * jac[None, :, None, :]
    reference = base + terms.sum(axis=1)
    bound = EPS * (1 + abs(base) + abs(terms).sum(axis=1))
    ratio = float((abs(actual - reference) / bound).max())
    assert ratio <= 1, f'curvature mismatch: {ratio}'
    numpy_ref = equality_curvature(np.tile(base.astype('f'), (len(weights), 1, 1)),
                                   np.tile(jac.astype('f'), (len(weights), 1, 1)), weights, np.ones_like(weights, bool))
    np.testing.assert_array_equal(actual, numpy_ref, strict=True)
    assert np.all(actual[:, 0, 1] != 0)
    return reference, ratio


def _factor(reference, lower):
    expected = np.linalg.cholesky(reference)
    ratio = float((abs(lower - expected) / (EPS * (1 + abs(expected)))).max())
    assert ratio <= 1, f'factor mismatch: {ratio}'
    return ratio


def _score(metrics, table, pair, direction, grad):
    search, gradient = metrics.check_newton_direction(
        *pair, np.zeros(2), 'solve_newton@training', table, 'kernel', search=direction, grad=grad)
    assert gradient.ok, gradient.line()
    assert search.ok, search.line()
    return search.err / search.tol, gradient.err / gradient.tol


def _check(metrics, table, base, jac, grad, group, outputs):
    weights, pairs = group
    reference, curvature = _curvature(base, jac, weights, outputs['mass'])
    factor = _factor(reference, outputs['lower'])
    direction = outputs['direction']
    scores = [_score(metrics, table, pair, value, force)
              for pair, value, force in zip(pairs, direction, grad, strict=True)]
    dot = (direction.astype(float) * grad).sum(axis=1)
    assert np.all(dot < 0)
    check_residual(outputs['mass'], outputs['solution'], grad[..., None], 'kernel')
    condition = np.linalg.cond(reference, np.inf)
    expected = np.linalg.solve(reference, -grad[..., None])[..., 0]
    ratios = dict(curvature=curvature, factor=factor, search=max(row[0] for row in scores),
                  grad=max(row[1] for row in scores))
    for name, result in [('direction', direction), ('negative_solution', -outputs['solution'][..., 0])]:
        terms = reference * result[:, None, :]
        residual = abs(terms.sum(axis=2) + grad) / (EPS * (1 + abs(terms).sum(axis=2) + abs(grad)))
        forward = abs(result - expected) / (EPS * condition[:, None] * (1 + abs(expected)))
        assert forward.max() <= 1 and residual.max() <= 1
        ratios[name] = dict(forward=forward.max(), residual=residual.max())
    return dict(max_ratios=ratios, max_cond_inf=condition.max(), max_dot=dot.max(), checked=len(pairs))


def _experiment(nenv):
    model, raw, base, jac, grad, groups, changed = _systems(nenv)
    data = _workspace(raw, jac, grad)
    runs = [_consume(model, data, groups[index][0]) for index in (0, 1, 0)]
    averaged = np.repeat(groups[1][0].mean(axis=1, keepdims=True), 2, axis=1)
    return Experiment(base, jac, grad, groups, changed, runs, _consume(model, data, averaged))


@pytest.fixture(scope='module', params=SIZES)
def experiment(request):
    return _experiment(request.param)


def test_isolation_and_return(experiment):
    changed = experiment.changed
    first, second, restored = (run[0] for run in experiment.runs)
    for name in first:
        assert first[name].tobytes() == restored[name].tobytes()
        assert first[name][~changed].tobytes() == second[name][~changed].tobytes()
    for name in ('mass', 'lower', 'solution', 'direction'):
        np.testing.assert_array_equal((first[name] != second[name]).reshape(len(changed), -1).any(axis=1), changed)
    assert np.all(first['mass'][changed, 0, 1] != second['mass'][changed, 0, 1])
    assert first['mass'][0, 0, 1] * second['mass'][0, 0, 1] < 0
    assert np.linalg.matrix_rank([first['direction'][0], second['direction'][0]]) == 2


def _measure(experiment, index):
    from tests.support.mujoco_reference import metrics

    outputs, launches = experiment.runs[index]
    group = experiment.groups[index % 2]
    stats = _check(metrics, metrics.Tolerances.load(), experiment.base, experiment.jac, experiment.grad,
                   group, outputs)
    arrays = dict(efc_D=group[0], **outputs)
    return dict(phase=PHASES[index], launches=launches, **stats,
                row0={name: value[0].tolist() for name, value in arrays.items()},
                sha256={name: sha256(value.tobytes()).hexdigest() for name, value in arrays.items()})


@pytest.mark.parametrize('index', range(3), ids=PHASES)
def test_refresh(experiment, index):
    assert _measure(experiment, index)['checked'] == len(experiment.grad)


@pytest.mark.parametrize('fault', ['previous', 'equal_split'])
def test_rejects_wrong_weights(experiment, fault):
    wrong, _ = experiment.runs[0] if fault == 'previous' else experiment.equal_split
    with pytest.raises(AssertionError, match='curvature mismatch'):
        _curvature(experiment.base, experiment.jac, experiment.groups[1][0], wrong['mass'])


def test_rejects_stale_factor(experiment):
    first, second, _ = (run[0] for run in experiment.runs)
    reference, _ = _curvature(experiment.base, experiment.jac, experiment.groups[1][0], second['mass'])
    with pytest.raises(AssertionError, match='factor mismatch'):
        _factor(reference, first['lower'])


def test_rejects_stale_direction(experiment):
    from tests.support.mujoco_reference import metrics

    first = experiment.runs[0][0]
    table = metrics.Tolerances.load()
    with pytest.raises(AssertionError, match='newton:search'):
        _score(metrics, table, experiment.groups[1][1][0], first['direction'][0], experiment.grad[0])


def _report(nenv):
    experiment = _experiment(nenv)
    test_isolation_and_return(experiment)
    records = [_measure(experiment, index) for index in range(3)]
    wrong, launches = experiment.equal_split
    return dict(nenv=nenv, mass=experiment.base.tolist(), jac=experiment.jac.tolist(),
                grad0=experiment.grad[0].tolist(), changed=int(experiment.changed.sum()), runs=records,
                equal_split_fault=dict(launches=launches, row0=wrong['mass'][0].tolist()))


CASES = tuple(product((-1, 1), (False, True), (0, 1)))
BRANCHES = ('base', 'exchange', 'mass_only', 'weight_only')
XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <worldbody><body>
    <joint name="first" type="slide" axis="0 0 1" armature="2"/>
    <joint name="second" type="slide" axis="0 0 {sign}" armature="3"/>
    <geom size=".1" mass="{mass}" contype="0" conaffinity="0"/>
  </body></worldbody>
  <equality>
    <joint joint1="first" joint2="second" polycoef="0 {coefficient} 0 0 0"/>
    <joint joint1="second"/>
  </equality>
</mujoco>'''


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    cx = _conv.Context(1)
    sizes = dict(M=(model.nC, 1), efc_J=(2, 2), efc_D=(2, 1), efc_active=(2, 1), efc_aref=(2, 1),
                 qfrc_smooth=(2, 1), qacc_smooth=(2, 1), qacc=(2, 1))
    fields = {key: cx.temp(*size, nl.int32 if key == 'efc_active' else nl.float32) for key, size in sizes.items()}
    state = _solver.emit_init_context(cx, model, fields)
    grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, state['qfrc_constraint'])
    mass = _newton_mass_base.emit_mass_base(cx, model, fields['M'])
    hessian = _newton_equality_curvature.emit_equality_curvature(
        cx, cx.binary('copy', mass), fields['efc_J'], fields['efc_D'], state['active'])
    curvature = cx.binary('sub', hessian, mass)
    lower = cx.binary('copy', hessian)
    inverse, failed = _chol.emit_factor(cx, lower)
    search = cx.binary('neg', grad)
    _chol.emit_solve(cx, lower, inverse, search)
    outputs = dict(mass=mass, curvature=curvature, H=hessian, L=lower, failed=failed, grad=grad, search=search)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def kernel(raw, jac, weights, mask, aref, force, smooth, point):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, arg in enumerate((raw, jac, weights, mask, aref, force, smooth, point)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _newton_equality_curvature.execute_ops(slots, ops, _solve_newton_iter.execute_ops)
        arrays = []
        for index in targets:
            array = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=array, src=slots[index])
            arrays.append(array)
        return tuple(arrays)

    dtypes = tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields)
    program = _conv.Kernel('base_curvature', tuple(fields), tuple(outputs), 1, cx.instructions, cx.slot_bytes, kernel,
                           shapes[:len(fields)], dtypes)
    return program, {key: tile.shape for key, tile in outputs.items()}


def _sample(case, branch):
    sign, reverse, load = case
    masses = (1., 2. + load) if not reverse else (3. + load, 1.5)
    mass = masses[branch in ('exchange', 'mass_only')]
    weight = 6. + load - masses[branch in ('exchange', 'weight_only')]
    mjm = mujoco.MjModel.from_xml_string(XML.format(sign=sign, coefficient=-sign, mass=mass))
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = ((2., -.5), (-1., 3.))[load]
    mjm.eq_solimp[:, :2] = .5
    mujoco.mj_forward(mjm, source)
    weights = np.array([weight, 1. + load])
    mjm.eq_solimp[:, :2] = (weights / (weights + source.efc_D))[:, None]
    mujoco.mj_forward(mjm, source)
    assert source.ne == source.nefc == 2
    np.testing.assert_array_equal(source.efc_D.astype(np.float32), weights)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    data.qacc[0] = np.array([1., -sign]) * (.25 if load else -.5)
    return mjm, source, model, data


def _newton_base_curvature_measure():
    samples = {(case, branch): _sample(case, branch) for case in CASES for branch in BRANCHES}
    program, sizes = _build(next(iter(samples.values()))[2])
    probe = Probe(program)
    inputs = {key: np.concatenate([getattr(data, key) for _, _, _, data in samples.values()]) for key in program.reads}
    launches = []
    for count in (len(samples), 1, 129):
        indices = (np.arange(count) + np.arange(count) // 128) % len(samples)
        batch = SimpleNamespace(nenv=count, **{key: value[indices] for key, value in inputs.items()})
        result, events = _launch(probe, sizes, batch)
        launches.extend(events)
        if count == len(samples):
            actual = {key: {name: value[index] for name, value in result.items()} for index, key in enumerate(samples)}
        else:
            for name, values in result.items():
                reference = np.stack([lane[name] for lane in actual.values()])
                np.testing.assert_array_equal(values, reference[indices], strict=True)
    report = dict(target='trn2', resources=probe.stats, launches=launches)
    return report, samples, actual, metrics.Tolerances.load()


def _check_lane(sample, got, tols):
    mjm, source, _, data = sample
    mass = np.empty((2, 2))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(2, 2)
    curvature = jac.T @ np.diag(source.efc_D) @ jac
    hessian = mass + curvature
    for name, reference in [('mass', mass), ('curvature', curvature), ('H', hessian)]:
        np.testing.assert_array_equal(got[name], reference.astype(np.float32), strict=True, err_msg=name)
    assert got['failed'].item() == 0
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    floor, tol = tols.lookup('solve_m', 'solve_m_residual', 'chip')
    lower = np.linalg.cholesky(hessian)
    ratios = {'L': float(np.max(abs(got['L'] - lower) / (abs(lower) + floor)) / tol)}
    point = data.qacc[0]
    fields = metrics.check_newton_direction(mjm, source, point, KEY, tols, 'chip',
                                            grad=got['grad'], search=got['search'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    grad, search = got['grad'].astype(np.float64), got['search'].astype(np.float64)
    scale = 16 * np.finfo(np.float32).eps
    bound = scale * (abs(hessian) @ abs(search) + abs(grad) + 1)
    ratios['residual'] = float(np.max(abs(hessian @ search + grad) / bound))
    condition = float(np.linalg.cond(hessian, np.inf))
    rhs = source.qfrc_smooth + jac.T @ (source.efc_D * source.efc_aref) - hessian @ point
    reference = np.linalg.solve(hessian, rhs)
    ratios['forward'] = float(np.max(abs(search - reference) / (scale * condition * (abs(reference) + 1))))
    assert max(ratios.values()) <= 1, ratios
    return dict(M=data.M[0].tolist(), efc_D=data.efc_D[0].tolist(), condition_inf=condition, ratios=ratios,
                **{name: value.tolist() for name, value in got.items()})


@harness_path()
def _check_case(case, samples, actual, tols):
    data = samples[case, 'base'][3]
    record = dict(case=list(case), efc_J=data.efc_J[0].tolist(), qacc=data.qacc[0].tolist(),
                  qfrc_smooth=data.qfrc_smooth[0].tolist(), efc_aref=data.efc_aref[0].tolist())
    for branch in BRANCHES:
        record[branch] = _check_lane(samples[case, branch], actual[case, branch], tols)
    base, exchange, mass_only, weight_only = (actual[case, branch] for branch in BRANCHES)
    delta = exchange['mass'] - base['mass']
    assert np.all(delta != 0)
    np.testing.assert_array_equal(delta, base['curvature'] - exchange['curvature'])
    for name in ('H', 'L', 'grad', 'search'):
        np.testing.assert_array_equal(exchange[name], base[name])
    for branch, fork, change in [('mass_only', mass_only, delta), ('weight_only', weight_only, -delta)]:
        np.testing.assert_array_equal(fork['grad'], base['grad'])
        np.testing.assert_array_equal(fork['H'], base['H'] + change)
        for target, wrong in [('exchange', fork), (branch, base)]:
            mjm, source, _, inputs = samples[case, target]
            rejected, = metrics.check_newton_direction(mjm, source, inputs.qacc[0], KEY, tols, 'chip',
                                                        search=wrong['search'])
            assert rejected.field == 'newton:search' and not rejected.ok and rejected.err > rejected.tol
            record[branch][f'rejected_on_{target}'] = dict(error=rejected.err, tolerance=rejected.tol)
    return record


NEWTON_CURVATURE_WITHDRAWAL_XML = """<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><geom size=".1" contype="0" conaffinity="0"/><joint type="slide"/></default>
  <worldbody>
    <body><joint name="a" axis="1 0 0"/><joint name="b" axis="3 4 0"/><geom mass="2"/></body>
    <body><joint axis="1 0 0"/><geom mass="3"/></body>
    <body><joint axis="0 1 0"/><geom mass="4"/></body>
  </worldbody>
  <equality>
    <joint joint1="a" joint2="b" polycoef="0 1 0 0 0" solimp=".5 .5 .001"/>
    <joint joint1="b" solimp=".75 .75 .001"/>
  </equality>
</mujoco>"""
STAGES = ('both', 'withdraw', 'exchange', 'mass_only', 'reactivate', 'tail', 'repeat')
BOUND = 16 * float(np.finfo(np.float32).eps)


def _program(kernel, folder, record, output_shape):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    model, sources, targets = _load(kernel, folder, record)
    tensors = {key: runtime.NrtpyTensor.from_numpy(np.zeros(output_shape, 'f'), name, core_id=_device._CORE)
               for key, name in targets.items()}
    outputs = {key: tensor.tensor_ref for key, tensor in tensors.items()}

    def launch(arrays, padding):
        count = len(arrays[0])
        rows = np.arange(128 * kernel.G)
        rows[count:] = padding
        ports = {name: np.ascontiguousarray(array[rows].reshape(shape), dtype)
                 for name, array, shape, dtype in zip(kernel.reads, arrays, kernel.shapes, kernel.dtypes, strict=True)}
        uploaded = {name: _device._upload_batch(port, name, None) for name, port in ports.items()}
        inputs = {key: uploaded[name].tensor_ref for key, name in sources.items()}
        start = perf_counter()
        session.execute(model.model_ref, inputs, outputs)
        seconds = perf_counter() - start
        values = {}
        for key, name in targets.items():
            physical = tensors[key].numpy().reshape(len(rows), *output_shape[2:])
            values[name] = physical[:count].copy()
            assert physical.tobytes() == values[name][rows].tobytes() and np.isfinite(physical).all()
        return values, dict(executed='chip', seconds=seconds, ports_sha256=_digest(*ports.values()),
                            outputs_sha256=_digest(*values.values()))

    return launch


def _point(model, count, step, tail):
    env = np.arange(count)
    orders = np.array([4, 3, 2, 0])[(env + step % 3) % 4]
    selected = np.arange(4) < orders[:, None]
    active = np.ones((count, 2), bool)
    if step in (1, 2):
        active[env, (env + step) % 2] = False
    if step == 3:
        active[:] = False
    if tail:
        active[-1, 1] = False
    active[orders == 0] = False
    qacc = np.array([.25, -.5, .125, .75], 'f') * selected * (1 + step / 8)
    states = []
    forces = np.zeros((count, 2), 'f')
    for index, mask in enumerate(active):
        state = mujoco.MjData(model)
        state.eq_active[:] = mask
        state.qfrc_applied[:] = selected[index] * [3 + index / 256, -2, 1, -1]
        mujoco.mj_forward(model, state)
        jac = state.efc_J.reshape(state.nefc, 4)
        assert np.array_equal(state.efc_id, np.flatnonzero(mask))
        if state.nefc:
            mujoco.mj_constraintUpdate(model, state, jac @ qacc[index] - state.efc_aref, None)
            forces[index, state.efc_id] = state.efc_force
        states.append(state)
    return states, selected, active, qacc, forces


def _newton_curvature_withdrawal_curvature(states, mass, actual):
    ratios = []
    for index, state in enumerate(states):
        jac = state.efc_J.reshape(state.nefc, 4)
        terms = state.efc_D[:, None, None] * jac[:, :, None] * jac[:, None, :]
        reference = mass + terms.sum(axis=0)
        ratio = abs(actual[index] - reference) / (BOUND * (abs(mass) + abs(terms).sum(axis=0) + 1))
        assert ratio.max() <= 1, ('curvature', index, ratio.max())
        ratios.append(ratio.max())
        delta = actual[index].astype(float) - mass.astype('f')
        assert np.linalg.matrix_rank(delta, tol=BOUND) == state.nefc
        assert np.linalg.eigvalsh(actual[index]).min() > 0
        untouched = ~np.any(jac, axis=0)
        keep = untouched[:, None] | untouched[None, :]
        assert actual[index][keep].tobytes() == mass.astype('f')[keep].tobytes()
    return max(ratios)


def _newton_curvature_withdrawal_score(metrics, table, model, state, point, grad, search):
    results = metrics.check_newton_direction(model, state, point, 'solve_newton@training', table, 'kernel',
                                             grad=grad, search=search)
    assert len(results) == 2
    for result in results:
        assert result.ok, result.line()
    return [result.err / result.tol for result in results]


def _factor_checks(selected, matrix, rhs, result):
    errors = _validate(selected, matrix, rhs, result)
    errors.pop('active_backward_by_env')
    return errors


@pytest.fixture(scope='module')
def programs(tmp_path_factory):
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from tests.support.mujoco_reference import metrics

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    model = mujoco.MjModel.from_xml_string(NEWTON_CURVATURE_WITHDRAWAL_XML)
    converted = loader.put_model(model)
    builds, runs = {}, []
    curvature = _program(_newton_equality_curvature.build(converted, G=2), tmp_path_factory.mktemp('curvature'),
                         builds.setdefault('curvature', {}), (128, 2, 4, 4))
    gradient = _program(_newton_trial_gradient.build(converted, G=2), tmp_path_factory.mktemp('gradient'),
                        builds.setdefault('gradient', {}), (128, 2, 4, 1))
    solve = _newton_curvature_withdrawal_workspace(_chol.build(nv=4, G=2), tmp_path_factory.mktemp('chol'),
                                                   builds.setdefault('chol', {}))
    yield model, curvature, gradient, solve, metrics, metrics.Tolerances.load(), runs
    if destination := os.environ.get('NEWTON_CURVATURE_WITHDRAWAL_REPORT'):
        report = dict(target='trn2', core=_device._CORE, utc=datetime.now(UTC).isoformat(), versions=image['versions'],
                      scope='standalone kernels; seconds = blocking nrtpy execute, excluding transfers',
                      ratios='curvature: compact C rows / sum bound; search, grad: check_newton_direction kernel; '
                             'factor and active solve: cholesky mixed, full_backward_error is unnormalized by '
                             'tolerance',
                      builds=builds, runs=runs)
        Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n')


@pytest.fixture(scope='module', params=[7, 129])
def sequence(programs, request):
    model, curvature, gradient, solve, metrics, table, runs = programs
    count = request.param
    base = mujoco.MjData(model)
    mujoco.mj_forward(model, base)
    mass = np.empty((4, 4))
    mujoco.mj_fullM(model, base, mass)
    assert mass[0, 1] != 0
    dense = np.broadcast_to(mass.astype('f'), (count, 4, 4))
    sparse = np.broadcast_to(base.M, (count, model.nC))
    stages, history = {}, {}
    runs.append(dict(nenv=count, mass=mass.tolist(), stages=stages))
    for name, step in zip(STAGES, (0, 1, 2, 3, 4, 0, 0), strict=True):
        states, selected, active, point, forces = _point(model, count, step, name == 'tail')
        padding = int(name == 'repeat')
        jac = np.tile(base.efc_J.reshape(2, 4), (count, 1, 1))
        weights = np.tile(base.efc_D, (count, 1))
        jac[~active] *= 17
        weights[~active] *= 32
        outputs, curve_run = curvature((dense, jac, weights, active), padding)
        matrix = outputs['mass']
        smooth = np.stack([state.qfrc_smooth for state in states])
        fields, grad_run = gradient((sparse, point, smooth, jac, forces), padding)
        grad = fields['grad']
        rhs = -grad
        result, chol_run = solve(matrix, rhs, padding)
        lower, _, search = result
        curve_run['max_ratio'] = _newton_curvature_withdrawal_curvature(states, mass, matrix)
        chol_run.update(_factor_checks(selected, matrix, rhs, result))
        ratios = [_newton_curvature_withdrawal_score(metrics, table, model, state, point[index], grad[index, :, 0],
                                                     search[index, :, 0])
                  for index, state in enumerate(states)]
        assert not grad[~selected].any() and not search[~selected].any()
        assert np.all((search * grad).sum(axis=(1, 2))[selected.any(axis=1)] < 0)
        stages[name] = dict(curvature=curve_run, gradient=grad_run, chol=chol_run,
                            first_mask=active[0].tolist(), last_mask=active[-1].tolist(), padding_source=padding,
                            orders=np.unique(selected.sum(axis=1)).tolist(),
                            ranks=np.unique(active.sum(axis=1)).tolist(),
                            search_ratio=max(pair[0] for pair in ratios), grad_ratio=max(pair[1] for pair in ratios),
                            h_sha256=_digest(matrix), rhs_sha256=_digest(rhs), active_sha256=_digest(active))
        history[name] = dict(matrix=matrix, lower=lower, grad=grad, search=search, active=active, selected=selected,
                             state=states[0], point=point[0])
    return history, stages, mass


def test_withdraw_exchange_restore(sequence):
    history, _, mass = sequence
    masks = [history[name]['active'][0].tolist() for name in STAGES]
    assert masks == [[True, True], [True, False], [False, True], [False, False]] + [[True, True]] * 3
    assert np.all(history['mass_only']['matrix'] == mass.astype('f'))
    assert not np.array_equal(history['withdraw']['matrix'][0], history['exchange']['matrix'][0])
    for stage in history.values():
        assert set(stage['selected'].sum(axis=1)) == {0, 2, 3, 4}


def test_repeat_with_different_padding(sequence):
    history, _, _ = sequence
    for field in ('matrix', 'grad', 'lower', 'search'):
        assert history['both'][field].tobytes() == history['repeat'][field].tobytes()


def test_tail_only(sequence):
    history, _, _ = sequence
    for field in ('matrix', 'grad', 'lower', 'search'):
        original, changed = history['both'][field], history['tail'][field]
        assert original[:-1].tobytes() == changed[:-1].tobytes()
        assert not np.array_equal(original[-1], changed[-1])


@pytest.mark.parametrize('field', ['matrix', 'rhs'])
def test_inactive_block(sequence, programs, field):
    history, stages, _ = sequence
    current = history['withdraw']
    selected = current['selected']
    square = selected[:, :, None] & selected[:, None, :]
    matrix, rhs = current['matrix'].copy(), -current['grad']
    if field == 'matrix':
        matrix[~square] *= 8
    else:
        rhs[~selected] = 13
    result, run = programs[3](matrix, rhs, 1)
    run.update(_factor_checks(selected, matrix, rhs, result))
    stages['withdraw']['inactive_' + field] = run
    assert result[0][square].tobytes() == current['lower'][square].tobytes()
    assert result[2][selected].tobytes() == current['search'][selected].tobytes()
    assert np.any(result[0][~square] != current['lower'][~square] if field == 'matrix' else result[2][~selected] != 0)


@pytest.mark.parametrize(('old', 'new'), [('both', 'withdraw'), ('withdraw', 'exchange'), ('exchange', 'mass_only')])
def test_stale_rejected(sequence, programs, old, new):
    history, stages, mass = sequence
    previous, current = history[old], history[new]
    with pytest.raises(AssertionError, match='curvature'):
        _newton_curvature_withdrawal_curvature([current['state']], mass, previous['matrix'][:1])
    lower = previous['lower'][0].astype(float)
    grad = current['grad'][0, :, 0]
    stale = np.empty(4)
    mujoco.mju_cholSolve(stale, lower, -grad.astype(float))
    with pytest.raises(AssertionError):
        check_residual(current['matrix'][:1], stale[None, :, None], -current['grad'][:1], 'kernel')
    with pytest.raises(AssertionError, match='newton:search') as failure:
        _newton_curvature_withdrawal_score(programs[4], programs[5], programs[0], current['state'], current['point'],
                                           grad, stale)
    stages[new]['rejected'] = dict(previous=old, env=0, old_factor_current_rhs=stale.tolist(),
                                   diagnostic=str(failure.value).splitlines()[0])
