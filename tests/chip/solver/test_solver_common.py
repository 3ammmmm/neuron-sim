"""First solver line from resident constraint assembly, not a solve exit."""

import copy
import json
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.core.solver_common import reference as numpy_ref
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.constraint.core.constraint_assemble import reference as assembly
from neuron_sim.primitives.support.reference import full_m
from tests.chip.solver.test_cholesky_resident import _equation
from tests.constraint.core.test_constraint_assemble import _compare
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild
from tests.support.chip_probe import Probe, resources
from tests.support.segment_chip_measure import metrics, segments

pytestmark = pytest.mark.chip

SEGMENT = 'solve_newton@training'
TOLS = metrics.Tolerances.load()
STATE = mujoco.mjtConstraintState
QUAD = STATE.mjCNSTRSTATE_QUADRATIC.value
BRANCHES = {
    'quadratic': (0, QUAD), 'negative': (0, STATE.mjCNSTRSTATE_LINEARNEG.value),
    'positive': (0, STATE.mjCNSTRSTATE_LINEARPOS.value), 'binding': (1, QUAD),
    'satisfied': (1, STATE.mjCNSTRSTATE_SATISFIED.value),
}
CONSTRAINT_UPDATE_CASES = {'full': 128, 'mixed_tail': 129, 'limit_only_tail': 129}
CONSTRAINT_UPDATE_WIDTH = dict(efc_force=3, active=3, qfrc_constraint=2, gauss=1, cost=1, h=1)


def build():
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from nki.compiler import driver

    assert Path('/dev/neuron0').is_char_device()
    _device._runtime()
    mjm = mujoco.MjModel.from_xml_string('''
        <mujoco><option gravity="0 0 0"/><worldbody><body>
          <joint type="slide" axis="1 0 0" frictionloss="128"/>
          <joint type="slide" range="-1 1"/><geom size=".1" mass="1"/>
        </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = -1.25
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    np.testing.assert_array_equal(data.efc_active, [[True, True, False]])
    np.testing.assert_array_equal(data.efc_J[0, :2], source.efc_J.reshape(2, 2))
    kernel = _solver.build(model, G=1, update_only=True)
    info = dict(target='trn2', core=0, G=kernel.G, emitted=kernel.instructions, sbuf_peak=kernel.sbuf_peak)
    compile_neff = driver._compile_bir_to_neff

    def record(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        info.update(resources(Path(options.artifacts_dir)))
        binary = Path(compiled.neff_path).read_bytes()
        assert binary
        info.update(sha256=sha256(binary).hexdigest())
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', record):
        start = perf_counter()
        executable, reads, writes = _device._compile(kernel)
        info['compile_load_seconds'] = perf_counter() - start
    assert 'sha256' in info and set(writes.values()) == CONSTRAINT_UPDATE_WIDTH.keys()
    return mjm, source, data, executable, reads, writes, info


def trials(count, isolated):
    env = np.arange(count)
    frames = []
    for phase in (0, 1):
        shift = 0 if isolated else phase
        mass = np.zeros((count, 3), np.float32)
        mass[:, 0] = np.where((env // 3 + shift) % 2, 4, 2)
        mass[:, 1] = 3 + env % 4
        loss = np.zeros_like(mass)
        loss[:, 0] = 128 + 32 * shift
        jar = np.full_like(mass, -255)
        jar[:, 0] = np.choose((env + shift) % 3, [24, -96, 96])
        jar[:, 1] = np.where((env + shift) % 2, 1, -1) * (64 + env / 4)
        jar[4, 1], mass[4, 1] = jar[1, 1], mass[1, 1]
        if isolated and phase:
            jar[128, 1] *= -1
        frames.append(dict(Jaref=jar, efc_D=mass, efc_frictionloss=loss))
    return *frames, frames[0]


def reference(mjm, source, frame):
    count = len(frame['Jaref'])
    force = np.zeros((count, 3))
    state = np.full((count, 3), -1, np.int32)
    cost = np.empty(count)
    qfrc = np.empty((count, 2))
    for env, jar in enumerate(frame['Jaref']):
        source.efc_D[:] = frame['efc_D'][env, :2]
        source.efc_R[:] = 1 / source.efc_D
        source.efc_frictionloss[:] = frame['efc_frictionloss'][env, :2]
        mujoco.mj_constraintUpdate(mjm, source, jar[:2].astype(np.float64), cost[env:env + 1])
        force[env, :2], state[env, :2] = source.efc_force, source.efc_state
        qfrc[env] = source.qfrc_constraint
    return dict(efc_force=force, active=(state == QUAD).astype(np.int32), cost=cost,
                qfrc_constraint=qfrc, gauss=np.zeros(count), h=np.zeros(count)), state


def compare(got, want):
    errors = {}
    for name, expected in want.items():
        field = 'solver_cost' if name in ('cost', 'gauss') else name
        exact = name in ('active', 'h')
        floor, tol = (0., 0.) if exact else TOLS.lookup(SEGMENT, field, 'chip')
        if exact:
            np.testing.assert_array_equal(got[name], expected, err_msg=name)
        else:
            result = metrics.check_array(field, got[name], expected, floor, tol, np.float32)
            assert result.ok, result.line()
            errors[name] = result.err
    np.testing.assert_array_equal(got['efc_force'][want['efc_force'] == 0], 0)
    np.testing.assert_array_equal(got['gauss'], 0)
    return errors


def branches(got, want, state):
    stats = {}
    for name, (row, code) in BRANCHES.items():
        mask = state[:, row] == code
        assert mask.any()
        force = got['efc_force'][mask, row]
        np.testing.assert_array_equal(np.sign(force), np.sign(want['efc_force'][mask, row]))
        stats[name] = dict(n=int(mask.sum()), force_abs=float(abs(force - want['efc_force'][mask, row]).max()),
                           cost_abs=float(abs(got['cost'][mask] - want['cost'][mask]).max()),
                           active_mismatches=int((got['active'][mask, row] != want['active'][mask, row]).sum()))
    return stats


def run(device, case):
    from neuron_sim.runtime import device as _device

    mjm, source, data, executable, reads, writes, _ = device
    runtime, session = _device._runtime()
    count = CONSTRAINT_UPDATE_CASES[case]
    isolated = case == 'limit_only_tail'
    batches, history, records = [], [], []
    for step, frame in enumerate(trials(count, isolated)):
        parts = []
        launches = []
        for index, start in enumerate(range(0, count, 128)):
            valid = min(128, count - start)
            ids = np.where(np.arange(128) < valid, start + np.arange(128), 0)
            if not step:
                inputs, outputs = {}, {}
                for key, name in reads.items():
                    if name in frame:
                        values = frame[name][ids]
                    else:
                        values = data.qfrc_smooth if name == 'Ma' else getattr(data, name)
                        values = np.repeat(values, 128, axis=0)
                    dtype = np.int32 if name == 'efc_active' else np.float32
                    inputs[key] = runtime.NrtpyTensor.from_numpy(values.astype(dtype), name, core_id=0)
                for key, name in writes.items():
                    sentinel = np.full((128, CONSTRAINT_UPDATE_WIDTH[name]), -98765,
                                       np.int32 if name == 'active' else np.float32)
                    assert sentinel.nbytes == executable.output_tensors_info[key].size
                    outputs[key] = runtime.NrtpyTensor.from_numpy(sentinel, name, core_id=0)
                batches.append((inputs, outputs))
            inputs, outputs = batches[index]
            if step:
                for key, name in reads.items():
                    if name not in frame:
                        continue
                    if isolated:
                        if index == 1 and name == 'Jaref':
                            session.tensor_write_from_pybuffer(inputs[key].tensor_ref, frame[name][128, 1:2], 4)
                    else:
                        session.tensor_write_from_pybuffer(inputs[key].tensor_ref, frame[name][ids], 0)
            sources = {key: tensor.tensor_ref for key, tensor in inputs.items()}
            targets = {key: tensor.tensor_ref for key, tensor in outputs.items()}
            before = perf_counter()
            session.execute(executable.model_ref, sources, targets)
            launches.append(dict(start=start, valid=valid, seconds=perf_counter() - before))
            parts.append({writes[key]: tensor.numpy()[:valid].copy() for key, tensor in outputs.items()})
        got = {name: np.concatenate([part[name] for part in parts]) for name in CONSTRAINT_UPDATE_WIDTH}
        got = {name: value[:, 0] if CONSTRAINT_UPDATE_WIDTH[name] == 1 else value for name, value in got.items()}
        want, state = reference(mjm, source, frame)
        errors = compare(got, want)
        records.append(dict(step=step, launches=launches, scaled_max=errors, branches=branches(got, want, state),
                            paired_cost=got['cost'][[1, 4]].tolist(),
                            last={name: value[-1].tolist() for name, value in got.items()}))
        history.append((got, want, state))
    return history, records


@pytest.fixture(scope='module')
def histories():
    device = build()
    return {case: run(device, case)[0] for case in CONSTRAINT_UPDATE_CASES}


@pytest.fixture(scope='module', params=CONSTRAINT_UPDATE_CASES)
def replay(histories, request):
    return histories[request.param]


def test_restore(replay):
    first, changed, restored = replay
    for name, value in first[0].items():
        np.testing.assert_array_equal(value.view(np.uint32), restored[0][name].view(np.uint32))
    assert not np.array_equal(first[0]['cost'], changed[0]['cost'])


def test_denominator(replay):
    got, want, _ = replay[0]
    np.testing.assert_array_equal(got['efc_force'][1], got['efc_force'][4])
    assert got['cost'][4] > got['cost'][1]
    cost = got['cost'].copy()
    cost[4] = cost[1]
    with pytest.raises(AssertionError, match='solver_cost'):
        compare(dict(got, cost=cost), want)


def test_tail_isolation(histories):
    first, changed, _ = histories['limit_only_tail']
    np.testing.assert_array_equal(np.argwhere(first[2] != changed[2]), [[128, 1]])
    for name, value in first[0].items():
        np.testing.assert_array_equal(value[:128], changed[0][name][:128])
    assert first[0]['efc_force'][128, 1] > 0 == changed[0]['efc_force'][128, 1]
    for full, tail in zip(histories['full'], histories['mixed_tail'], strict=True):
        for name, value in full[0].items():
            np.testing.assert_array_equal(value, tail[0][name][:128])


def test_stale_active(replay):
    first, changed, _ = replay
    active = changed[0]['active'].copy()
    active[-1, 1] = first[0]['active'][-1, 1]
    with pytest.raises(AssertionError, match='active'):
        compare(dict(changed[0], active=active), changed[1])


@pytest.mark.parametrize('case', ['full', 'mixed_tail'])
def test_switch_and_stale_friction(histories, case):
    first, changed, _ = histories[case]
    assert np.all(first[2][:, :2] != changed[2][:, :2])
    assert np.all(first[0]['efc_force'][:, 0] != changed[0]['efc_force'][:, 0])
    assert np.all(first[0]['active'][:, 1] != changed[0]['active'][:, 1])
    force = changed[0]['efc_force'].copy()
    force[-1, 0] = first[0]['efc_force'][-1, 0]
    with pytest.raises(AssertionError, match='efc_force'):
        compare(dict(changed[0], efc_force=force), changed[1])


SIZES = (128, 1024)
WIDTH = dict(efc_force=3, active=3, qfrc_constraint=3, gauss=1, cost=1, h=1)


def constraint_class_response_build(equalities, losses):
    from neuron_sim.solver.core.solver_common import kernel as _solver

    axes = ('1 0 0', '0 1 0', '0 0 1')
    joints = ''.join(f'<joint name="j{index}" type="slide" axis="{axis}" frictionloss="{loss}"/>'
                     for index, (axis, loss) in enumerate(zip(axes, losses, strict=True)))
    rules = ''.join(f'<joint joint1="j{index}"/>' for index in equalities)
    mjm = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option gravity="0 0 0"/><worldbody><body>{joints}
        <geom size=".1" mass="1"/></body></worldbody><equality>{rules}</equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    order = [*equalities, *(index for index, loss in enumerate(losses) if loss)]
    np.testing.assert_array_equal(data.efc_J[0], np.eye(3)[order])
    np.testing.assert_array_equal(data.efc_type[0], np.arange(3) >= len(equalities))
    np.testing.assert_array_equal(data.efc_frictionloss[0], np.array(losses)[order])
    assert data.efc_active.all() and not data.efc_aref.any()
    probe = Probe(_solver.build(model, G=1, update_only=True))
    probe.stats.update(row_dof=order, ne=len(equalities), loss=data.efc_frictionloss[0].tolist())
    return probe, data


def devices():
    from neuron_sim.runtime import device as _device

    assert Path('/dev/neuron0').is_char_device()
    _device._runtime()
    return {'A': constraint_class_response_build((0,), (0, 128, 256)),
            'B': constraint_class_response_build((2, 1), (384, 0, 0))}


def trial(data, count, direction, alpha, group='all'):
    env = np.arange(count)
    speed = (160 + env / 64) * np.where(env % 2, -direction, direction)
    qacc = np.repeat((alpha * speed).astype(np.float32)[:, None], 3, axis=1)
    jac = data.efc_J.repeat(count, axis=0)
    jar = np.einsum('bij,bj->bi', jac, qacc)
    np.testing.assert_array_equal(jar, qacc)
    enabled = data.efc_active.repeat(count, axis=0)
    if group != 'all':
        enabled &= data.efc_type == (group == 'friction')
    return dict(efc_J=jac, efc_D=np.full_like(jar, 4), efc_active=enabled.astype(np.int32),
                efc_frictionloss=data.efc_frictionloss.repeat(count, axis=0), Jaref=jar,
                qacc=qacc, Ma=qacc, qacc_smooth=np.zeros_like(qacc), qfrc_smooth=np.zeros_like(qacc))


def constraint_class_response_reference(frame, ne):
    residual = frame['Jaref'].astype(np.float64)
    weight = frame['efc_D'].astype(np.float64)
    enabled = frame['efc_active'].astype(bool)
    limit = frame['efc_frictionloss'].astype(np.float64)
    limit[:, :ne] = np.inf
    free = -weight * residual
    force = np.where(enabled, np.clip(free, -limit, limit), 0.)
    active = enabled & (abs(free) < limit)
    penalty = -force * residual - 0.5 * force**2 / weight
    equality = penalty[:, :ne].sum(axis=1)
    friction = penalty[:, ne:].sum(axis=1)
    gauss = 0.5 * (frame['qacc'].astype(np.float64)**2).sum(axis=1)
    want = dict(efc_force=force, active=active.astype(np.int32),
                qfrc_constraint=np.einsum('bij,bi->bj', frame['efc_J'], force),
                cost=gauss + equality + friction, gauss=gauss, h=np.zeros_like(gauss))
    return want, equality, friction


def constraint_class_response_compare(got, want):
    errors = {}
    for name, expected in want.items():
        if name in ('active', 'h'):
            np.testing.assert_array_equal(got[name], expected, err_msg=name)
            continue
        field = 'solver_cost' if name in ('gauss', 'cost') else name
        result = metrics.check_array(field, got[name], expected, *TOLS.lookup(SEGMENT, field, 'chip'), np.float32)
        assert result.ok, result.line()
        errors[name] = result.err
    np.testing.assert_array_equal(np.sign(got['efc_force']), np.sign(want['efc_force']))
    np.testing.assert_array_equal(got['qfrc_constraint'], want['qfrc_constraint'], err_msg='qfrc_constraint')
    return errors


def execute(probe, frame, buffers):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    executable, reads, writes = probe.executable
    assert set(reads.values()) == frame.keys() and set(writes.values()) == WIDTH.keys()
    parts, times = [], []
    for index, start in enumerate(range(0, len(frame['Jaref']), 128)):
        if index == len(buffers):
            tensors = {}
            for name, values in frame.items():
                tensors[name] = runtime.NrtpyTensor.from_numpy(values[start:start + 128], name, core_id=0)
            for name, width in WIDTH.items():
                sentinel = np.full((128, width), -99999, np.int32 if name == 'active' else np.float32)
                tensors[name] = runtime.NrtpyTensor.from_numpy(sentinel, name, core_id=0)
            buffers.append(tensors)
        else:
            tensors = buffers[index]
            for name, values in frame.items():
                session.tensor_write_from_pybuffer(tensors[name].tensor_ref, values[start:start + 128], 0)
        inputs = {key: tensors[name].tensor_ref for key, name in reads.items()}
        outputs = {key: tensors[name].tensor_ref for key, name in writes.items()}
        begin = perf_counter()
        session.execute(executable.model_ref, inputs, outputs)
        times.append((perf_counter() - begin) * 1e6)
        parts.append({name: tensors[name].numpy().copy() for name in WIDTH})
    got = {name: np.concatenate([part[name] for part in parts]) for name in WIDTH}
    return {name: value.squeeze(1) if WIDTH[name] == 1 else value for name, value in got.items()}, times


def constraint_class_response_run(chips, count):
    buffers, history, records = [], {}, []
    for label, layout, direction, alpha, group in (
        ('start', 'A', 1, 1, 'all'), ('inside', 'A', 1, .125, 'all'), ('reverse', 'A', -1, 1, 'all'),
        ('edge_pos', 'A', 1, .2, 'all'), ('edge_neg', 'A', -1, .4, 'all'),
        ('before', 'A', 1, .5, 'all'), ('after', 'B', 1, .5, 'all'), ('swap', 'B', 1, 1, 'all'),
        ('equality', 'B', 1, 1, 'equality'), ('friction', 'B', 1, 1, 'friction'),
        ('backward', 'B', -1, 1, 'all'), ('edge_swap', 'B', 1, .6, 'all'),
        ('zero', 'B', 1, 0, 'all'), ('restore', 'A', 1, 1, 'all'),
    ):
        probe, data = chips[layout]
        frame = trial(data, count, direction, alpha, group)
        got, times = execute(probe, frame, buffers)
        ne = probe.stats['ne']
        want, equality, friction = constraint_class_response_reference(frame, ne)
        errors = constraint_class_response_compare(got, want)
        linear = frame['efc_active'][:, ne:].astype(bool) & (got['active'][:, ne:] == 0)
        residual = frame['Jaref'][:, ne:]
        branches = dict(quadratic=int(got['active'][:, ne:].sum()),
                        negative=int((linear & (residual < 0)).sum()), positive=int((linear & (residual > 0)).sum()))
        history[label] = got
        records.append(dict(label=label, layout=layout, direction=direction, alpha=alpha, group=group,
                            execute_us=times, scaled_max=errors, active_counts=got['active'].sum(axis=0).tolist(),
                            friction_branches=branches,
                            env0=dict(residual=float(frame['Jaref'][0, 0]), reference_eq=float(equality[0]),
                                      reference_loss=float(friction[0]),
                                      **{name: value[0].tolist() for name, value in got.items()})))
    for name, value in history['start'].items():
        np.testing.assert_array_equal(value.view('I'), history['restore'][name].view('I'))
    return history, records


@pytest.fixture(scope='module')
def chips():
    return devices()


@pytest.fixture(scope='module', params=SIZES)
def history(chips, request):
    return constraint_class_response_run(chips, request.param)[0]


@pytest.mark.parametrize(('forward', 'reverse', 'ne'), [('start', 'reverse', 1), ('swap', 'backward', 2)])
def test_both_sides(history, forward, reverse, ne):
    first, last = history[forward], history[reverse]
    assert first['active'][:, :ne].all() and not first['active'][:, ne:].any()
    assert np.all(abs(first['efc_force'][:, 0]) > abs(first['efc_force'][:, -1]))
    np.testing.assert_array_equal(first['efc_force'], -last['efc_force'])
    np.testing.assert_array_equal(first['cost'], last['cost'])
    assert history['inside']['active'].all() and not history['zero']['cost'].any()


def test_switch(history):
    before, after = history['before'], history['after']
    np.testing.assert_array_equal(before['active'][:, 1:], 0)
    np.testing.assert_array_equal(after['active'], 1)
    np.testing.assert_array_equal(after['efc_force'][:, 1:], before['efc_force'][:, :1].repeat(2, axis=1))
    np.testing.assert_array_equal(history['swap']['qfrc_constraint'], history['swap']['efc_force'][:, ::-1])


def test_linear_at_bound(history):
    for label, row, force in [('edge_pos', 1, -128), ('edge_neg', 2, 256), ('edge_swap', 2, -384)]:
        got = history[label]
        assert got['efc_force'][0, row] == got['efc_force'][0, 0] == force
        assert got['active'][0, row] == 0 and got['active'][0, 0] == 1


def test_cost_attribution(history):
    full = history['swap']
    equality = history['equality']['cost'] - full['gauss']
    friction = history['friction']['cost'] - full['gauss']
    assert np.all(equality > friction) and np.all(friction > 0)
    total = equality.astype(np.float64) + friction + full['gauss']
    result = metrics.check_array('solver_cost', full['cost'], total,
                                 *TOLS.lookup(SEGMENT, 'solver_cost', 'chip'), np.float32)
    assert result.ok, result.line()


@pytest.mark.parametrize(('fault', 'field'), [('wrong_layout', 'efc_force'), ('stale_bound', 'efc_force'),
                                             ('stale_source', 'qfrc_constraint'), ('missing_equality', 'solver_cost')])
def test_reject_fault(chips, history, fault, field):
    probe, data = chips['B']
    frame = trial(data, len(history['swap']['cost']), 1, 1)
    want, _, _ = constraint_class_response_reference(frame, 2)
    if fault == 'missing_equality':
        bad = dict(history['swap'], cost=history['friction']['cost'])
    else:
        if fault == 'wrong_layout':
            probe = chips['A'][0]
        elif fault == 'stale_source':
            frame['efc_J'][:] = chips['A'][1].efc_J
        else:
            frame['efc_frictionloss'][:, 2] = chips['A'][1].efc_frictionloss[0, 2]
        bad, _ = execute(probe, frame, [])
    with pytest.raises(AssertionError, match=field):
        constraint_class_response_compare(bad, want)


CONSTRAINT_UPDATE_WRITES_SIZES = (1, 128, 129)
POISON = -77777


def constraint_update_writes_build():
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver

    assert Path('/dev/neuron0').is_char_device()
    _device._runtime()
    mjm = mujoco.MjModel.from_xml_string('''
        <mujoco><option gravity="0 0 0"/><worldbody><body>
          <joint name="x" type="slide" axis="1 0 0" frictionloss="128"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint type="slide" frictionloss="256"/><geom size=".1" mass="1"/>
        </body></worldbody><equality><joint joint1="x" joint2="y" polycoef="0 2 0 0 0"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    np.testing.assert_array_equal(data.efc_type, [[0, 1, 1]])
    np.testing.assert_array_equal(data.efc_J[0], [[1, -2, 0], [1, 0, 0], [0, 0, 1]])
    assert data.efc_active.all() and not data.efc_aref.any()
    return Probe(_solver.build(model, G=1, update_only=True)), data


def frame(data, count, changed):
    env = np.arange(count)
    sign = np.where(env % 2, -1, 1)
    first = sign * (-96 if changed else 16)
    coupled = sign * (16 if changed else 64 + env / 4)
    qacc = np.column_stack((first, (first - coupled) / 2, env / 8 - 8)).astype(np.float32)
    jac = data.efc_J.repeat(count, axis=0)
    residual = np.einsum('bij,bj->bi', jac, qacc)
    weight = np.full_like(residual, 4)
    if changed:
        weight[:, 0] = 8
    return dict(efc_J=jac, Jaref=residual, efc_D=weight, efc_active=data.efc_active.repeat(count, 0).astype(np.int32),
                efc_frictionloss=data.efc_frictionloss.repeat(count, 0), qacc=qacc, Ma=qacc,
                qacc_smooth=np.zeros_like(qacc), qfrc_smooth=np.zeros_like(qacc))


def constraint_update_writes_reference(inputs, types):
    residual = inputs['Jaref'].astype(np.float64)
    weight = inputs['efc_D'].astype(np.float64)
    bound = np.where(types == mujoco.mjtConstraint.mjCNSTR_EQUALITY, np.inf, inputs['efc_frictionloss'])
    free = -weight * residual
    force = np.clip(free, -bound, bound)
    penalty = -force * residual - force**2 / (2 * weight)
    gauss = .5 * np.square(inputs['qacc'].astype(np.float64)).sum(axis=1)
    generalized = np.einsum('bij,bi->bj', inputs['efc_J'], force)
    return dict(efc_force=force, active=(abs(free) < bound).astype(np.int32), qfrc_constraint=generalized,
                cost=gauss + penalty.sum(axis=1), gauss=gauss, h=np.zeros_like(gauss))


def check(got, want):
    errors = {}
    for name, expected in want.items():
        if name not in ('active', 'h'):
            field = 'solver_cost' if name in ('cost', 'gauss') else name
            result = metrics.check_array(field, got[name], expected, *TOLS.lookup(SEGMENT, field, 'chip'), np.float32)
            assert result.ok, result.line()
            assert len(result.per_env) == len(expected)
            errors[name] = max(result.per_env)
        if name not in ('cost', 'gauss'):
            np.testing.assert_array_equal(got[name], expected, err_msg=name)
    return errors


def constraint_update_writes_run(device, count):
    from neuron_sim.runtime import device as _device

    probe, data = device
    buffers, history, records = [], [], []
    ids = np.arange((count + 127) // 128 * 128)
    ids[ids >= count] = 0
    for label in ('A', 'B', 'restore'):
        inputs = frame(data, count, label == 'B')
        want = constraint_update_writes_reference(inputs, data.efc_type)
        if buffers and count == 129:
            _, session = _device._runtime()
            for batch in buffers:
                for name, width in WIDTH.items():
                    poison = np.full((128, width), POISON, np.int32 if name == 'active' else np.float32)
                    session.tensor_write_from_pybuffer(batch[name].tensor_ref, poison, 0)
        raw, times = execute(probe, {name: value[ids] for name, value in inputs.items()}, buffers)
        assert len(times) == len(ids) // 128
        got = {name: value[:count].copy() for name, value in raw.items()}
        errors = check(got, want)
        changed = {name: np.count_nonzero(got[name] != history[-1][0][name], axis=0).tolist()
                   for name in ('efc_force', 'active', 'qfrc_constraint', 'cost')} if history else None
        history.append((got, want))
        records.append(dict(call=label, execute_us=times, scaled_max=errors, readback=list(got),
                            changed_envs_vs_previous=changed,
                            last_input={name: inputs[name][-1].tolist() for name in ('Jaref', 'efc_D')},
                            last_output={name: value[-1].tolist() for name, value in got.items()}))
    return history, records


@pytest.fixture(scope='module')
def device():
    return constraint_update_writes_build()


@pytest.fixture(scope='module', params=CONSTRAINT_UPDATE_WRITES_SIZES)
def constraint_update_writes_history(device, request):
    return constraint_update_writes_run(device, request.param)[0]


def test_partial_response(constraint_update_writes_history):
    before, middle, restored = (got for got, _ in constraint_update_writes_history)
    assert np.all(before['efc_force'][:, :2] != middle['efc_force'][:, :2])
    np.testing.assert_array_equal(before['efc_force'][:, 2], middle['efc_force'][:, 2])
    assert before['active'].all() and not middle['active'][:, 1].any()
    assert np.all(before['cost'] != middle['cost'])
    for name, value in before.items():
        np.testing.assert_array_equal(value.view('I'), restored[name].view('I'), err_msg=name)


def test_generalized_overwrite(constraint_update_writes_history):
    before, middle, restored = (got['qfrc_constraint'] for got, _ in constraint_update_writes_history)
    assert before[:, 0].all() and restored[:, 0].all()
    np.testing.assert_array_equal(middle[:, 0], 0)
    assert np.all(before[:, 1] != middle[:, 1])
    np.testing.assert_array_equal(before[:, 2], middle[:, 2])


def test_reject_unwritten_unchanged_dof(constraint_update_writes_history):
    got, want = constraint_update_writes_history[1]
    missing = got['qfrc_constraint'].copy()
    missing[-1, 2] = POISON
    with pytest.raises(AssertionError, match='qfrc_constraint'):
        check(dict(got, qfrc_constraint=missing), want)


@pytest.mark.parametrize(('step', 'name'), [(1, 'efc_force'), (1, 'qfrc_constraint'), (2, 'qfrc_constraint'),
                                            (2, 'cost')])
def test_reject_previous_slot(constraint_update_writes_history, step, name):
    got, want = constraint_update_writes_history[step]
    stale = got[name].copy()
    slot = (-1,) if name == 'cost' else (-1, 0)
    stale[slot] = constraint_update_writes_history[step - 1][0][name][slot]
    with pytest.raises(AssertionError, match='solver_cost' if name == 'cost' else name):
        check({**got, name: stale}, want)


COUNT = 129
TABLE = metrics.Tolerances.load()
ROWS = ('efc_active', 'efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss')


@dataclass(frozen=True)
class Packet:
    model: object
    version: int
    lanes: tuple
    values: dict

    def verify(self, model, version, lanes, actual):
        assert self.model is model, 'model'
        assert self.version == version, 'version'
        assert self.lanes == lanes, 'order'
        assert actual.keys() == self.values.keys()
        for name, value in self.values.items():
            np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


def read(state, names):
    from neuron_sim.runtime import device as _device

    return {name: _device.read_field(state, name) for name in names}


def launch(frame, kernel, state):
    from neuron_sim.runtime import conv as _conv, device as _device

    log = _device._LaunchLog()
    compile_neff = _device._compile_neff

    def observe(leaf, folder):
        built = compile_neff(leaf, folder)
        assert leaf is kernel
        frame.builds[leaf.segment] = resources(Path(folder))
        return built

    with patch.object(_device, '_compile_neff', observe):
        _device._launch(frame.model, state, kernel, log)
    assert frame.builds[kernel.segment]['sbuf_bytes_per_partition'] == kernel.sbuf_allocated
    assert [entry['nenv'] for entry in log] == [128, 1]
    for entry, allocation in zip(log, log.allocations, strict=True):
        assert set(entry) == {'kernel', 'nenv', 'executed', 'seconds', 'sbuf_peak', 'instructions'}
        assert entry['kernel'] == kernel.segment and entry['executed'] == 'chip'
        assert allocation == dict(kernel=kernel.segment, nenv=entry['nenv'], sbuf_allocated=kernel.sbuf_allocated)
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY and sum(entry['instructions'].values()) > 0
    frame.log.append(dict(inputs=kernel.input_names or kernel.reads, shapes=kernel.shapes,
                          outputs=kernel.output_names or kernel.writes,
                          launches=list(log), allocations=log.allocations))


def consume(frame, kernel, inputs, outputs):
    from neuron_sim.runtime import device as _device

    names = kernel.input_names or kernel.reads
    assert set(names) == set(inputs)
    packet = replace(frame.packet, values=inputs)
    state = _device.DeviceData(COUNT, np.float32, {}, {}, {})
    for name, value in inputs.items():
        state.fields[name] = value.shape[1:], value.dtype
        if name in ROWS:
            state.tensors[name] = frame.resident.tensors[name]
        else:
            padded = np.concatenate((value, np.repeat(value[:1], 127, axis=0)))
            state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in np.split(padded, 2)]
    for name, value in outputs.items():
        state.fields[name] = value.shape[1:], value.dtype
        state.tensors.setdefault(name, [None, None])
    frame.packet.verify(frame.model, frame.version, frame.lanes, read(frame.resident, ROWS))
    ports = read(state, names)
    packet.verify(frame.model, frame.version, frame.lanes, ports)
    frame.ports[kernel.segment] = ports
    launch(frame, kernel, state)
    frame.log[-1]['input_hashes'] = {key: sha256(value.tobytes()).hexdigest() for key, value in ports.items()}
    result = read(state, kernel.output_names or kernel.writes)
    assert result.keys() == outputs.keys() and all(np.isfinite(value).all() for value in result.values())
    return result


def score(frame, ctx, line, grad):
    ratios = {}
    for lane in set(frame.lanes):
        indices = np.flatnonzero(np.asarray(frame.lanes) == lane)
        index = indices[0]
        source = frame.sources[lane]
        slots = layout_constraint._destinations(frame.mjm, source, frame.model,
                                                layout_constraint.make_constraint_layout(frame.model))
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(frame.data.efc_active[index]))
        for value in frame.results.values():
            np.testing.assert_array_equal(value[indices], np.broadcast_to(value[index], value[indices].shape))
        args = frame.mjm, source, ctx.qacc[index]
        key = frame.path + '@training'
        direction = ctx.search[index]
        alpha = line['alpha'][index]
        checks = metrics.check_line_search(*args, direction, alpha, line['improvement'][index], key,
                                           frame.rules, 'chip')
        checks += metrics.check_line_update(*args, direction, alpha, line['qacc'][index], line['Ma'][index],
                                            line['Jaref'][index, slots], level='chip', Ma0=ctx.Ma[index],
                                            Jaref0=ctx.Jaref[index, slots])
        if frame.path == 'solve_newton':
            checks += metrics.check_newton_direction(*args, key, frame.rules, 'chip', search=direction,
                                                     grad=grad[index], Ma=ctx.Ma[index], Jaref=ctx.Jaref[index, slots])
        for result in checks:
            assert result.ok, result.line()
            ratios[result.field] = max(ratios.get(result.field, 0), float(result.err / result.tol))
    return ratios


def solve_line(frame):
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    model, data = frame.model, frame.data
    newton = frame.path == 'solve_newton'
    ctx = (solve_newton if newton else solve_cg).init(model, data)
    np.testing.assert_array_equal(ctx.Jaref, np.einsum('erv,ev->er', data.efc_J, ctx.qacc) - data.efc_aref)

    def inputs(kernel):
        return {name: getattr(ctx if hasattr(ctx, name) else data, name) for name in kernel.input_names}

    update = _solver.build(model, update_only=True)
    expected = {name: getattr(ctx, name) for name in update.output_names}
    actual = consume(frame, update, inputs(update), expected)
    frame.errors = {}
    for name, value in actual.items():
        reference = expected[name]
        if name in ('active', 'h'):
            np.testing.assert_array_equal(value, reference)
            continue
        field = 'solver_cost' if name in ('cost', 'gauss') else name
        floor, tol = frame.rules.lookup(frame.path + '@training', field, 'chip')
        result = metrics.check_array(name, value, reference.astype(float), floor, tol, np.float32)
        assert result.ok, result.line()
        frame.errors[name] = float(result.err / tol)
    np.testing.assert_array_equal(actual['efc_force'][~data.efc_active], 0)
    ctx = replace(ctx, **actual)
    grad = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    if newton:
        weighted = data.efc_J * (data.efc_D * ctx.active)[..., None]
        matrix = full_m(model, data) + data.efc_J.swapaxes(1, 2) @ weighted
        matrix = (matrix + matrix.swapaxes(1, 2)) * .5
        result = consume(frame, _newton_direction.build(model), dict(h=matrix, grad=grad), dict(direction=grad))
        ctx = replace(ctx, search=result['direction'])
        frame.backward = _equation(matrix, ctx.search, grad)
    else:
        ctx = replace(ctx, search=-_chol.solve(ctx.lower, grad))
    kernel = _solver_linesearch.build(model)
    line = consume(frame, kernel, inputs(kernel), {name: getattr(ctx, name) for name in kernel.output_names})
    inactive = ~data.efc_active
    np.testing.assert_array_equal(line['Jaref'][inactive], ctx.Jaref[inactive])
    frame.results = dict(**frame.packet.values, **actual, **line, search=ctx.search, grad=grad)
    frame.ratios = score(frame, ctx, line, grad)


@pytest.fixture(scope='module', params=CASES, ids=lambda recipe: recipe.label())
def frames(request):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.cg.solve_cg import kernel as chip_cg

    recipe = request.param
    name = recipe.xml.split('/')[0]
    mjm, base = rebuild(recipe)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    mjm.opt.ls_iterations = 3
    for field, value in segments.OPERATING_POINTS['training'].items():
        setattr(mjm.opt, field, value)
    lifted = copy.copy(base)
    lifted.qpos[2] += .02
    sources = testing.staged(mjm, [base, lifted], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation',
                             'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(np.float32)
    prefix = plan.build_plan(model, through='acceleration').steps
    steps = plan.build_plan(model).steps
    path = steps[len(prefix)].name
    assert steps[:len(prefix)] == prefix and [step.name for step in prefix].count('constraint_assemble') == 1
    assert path == ('solve_cg' if recipe.solver == mujoco.mjtSolver.mjSOL_CG else 'solve_newton')
    if path == 'solve_cg':
        program = chip_cg.build_resident(model, G=1)
        start, *iterations = program.steps
        assert start.target.segment == 'cg_start'
        assert len(iterations) == model.opt.iterations
        for field in ROWS:
            assert start.inputs[field] == program.inputs[field] == field
        previous = start
        for step in iterations:
            assert step.target.segment == 'cg_iteration'
            assert step.inputs['Jaref'] == previous.outputs['Jaref']
            previous = step
        for field in ('qacc', 'efc_force', 'qfrc_constraint'):
            assert program.outputs[field] == previous.outputs[field]
    small, large = sorted(range(2), key=lambda index: sources[index].nefc)
    assert 0 < sources[small].nefc < sources[large].nefc
    kernel = constraint_assemble.build(model)
    builds = {}
    runs = []
    for version, tail in enumerate((large, small, large)):
        lanes = tuple(index % 2 for index in range(128)) + (tail,)
        data = loader.put_data(mjm, [sources[index] for index in lanes], model, np.float32)
        data = data.replace(**{key: np.zeros_like(getattr(data, key)) for key in assembly.BINDING.writes})
        if not runs:
            resident = _device.upload(model, data)
        else:
            for key in kernel.input_names:
                _device.write(resident, key, [128], getattr(data, key)[-1:], Recorder())
        frame = SimpleNamespace(model=model, mjm=mjm, sources=sources, path=path, rules=TABLE.for_model(name),
                                version=version, lanes=lanes, resident=resident, log=[], builds=builds, ports={})
        launch(frame, kernel, resident)
        rows = read(resident, assembly.BINDING.writes)
        reference = assembly.run(model, data)
        _compare('constraint_assemble', name, rows, {key: getattr(reference, key) for key in rows})
        frame.data = data.replace(**rows)
        frame.packet = Packet(model, version, lanes, {key: rows[key] for key in ROWS})
        solve_line(frame)
        runs.append(frame)
    return runs


def test_dispatch(frames):
    for frame in frames:
        expected = ['constraint_assemble', '_solver']
        if frame.path == 'solve_newton':
            expected.append('_newton_direction')
        assert [item['launches'][0]['kernel'] for item in frame.log] == [*expected, '_solver_linesearch']


def test_isolation_and_restore(frames):
    first, second, restored = frames
    for stage, ports in first.ports.items():
        for name, value in ports.items():
            np.testing.assert_array_equal(second.ports[stage][name][:-1], value[:-1], err_msg=f'{stage}:{name}')
            np.testing.assert_array_equal(restored.ports[stage][name], value, err_msg=f'{stage}:{name}')
    for name, value in first.results.items():
        np.testing.assert_array_equal(second.results[name][:-1], value[:-1], err_msg=name)
        np.testing.assert_array_equal(restored.results[name], value, err_msg=name)
    for name in ('efc_active', 'active', 'efc_force', 'search', 'qacc'):
        assert not np.array_equal(first.results[name][-1], second.results[name][-1]), name


def test_reject_stale_ports(frames):
    first, second, restored = frames
    fields = {'_solver': 'Jaref', '_solver_linesearch': 'search'}
    if restored.path == 'solve_newton':
        fields['_newton_direction'] = 'h'
    for stage, field in fields.items():
        actual = restored.ports[stage]
        stale = replace(first.packet, values=first.ports[stage])
        with pytest.raises(AssertionError, match='version'):
            stale.verify(restored.model, restored.version, restored.lanes, actual)
        current = replace(restored.packet, values=actual)
        wrong = {**actual, field: second.ports[stage][field]}
        with pytest.raises(AssertionError, match=field):
            current.verify(restored.model, restored.version, restored.lanes, wrong)


@pytest.mark.parametrize('fault', ['model', 'version', 'order', 'efc_J', 'efc_D', 'efc_aref', 'efc_active'])
def test_reject(frames, fault):
    first, second, restored = frames
    packet = restored.packet
    actual = read(restored.resident, ROWS)
    if fault == 'model':
        packet = replace(packet, model=loader.put_model(restored.mjm).cast(np.float32))
    elif fault == 'version':
        packet = first.packet
    elif fault == 'order':
        actual = {key: np.roll(value, 1, axis=0) for key, value in actual.items()}
    else:
        actual[fault] = second.packet.values[fault]
    with pytest.raises(AssertionError):
        packet.verify(restored.model, restored.version, restored.lanes, actual)


SCENES = ('boxstack', 'humanoid', 'humanoid_elliptic')
CONSTRAINT_UPDATE_SIZES = (1, 128, 129, 1024)
CONSTRAINT_UPDATE_QUAD = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC.value
CONE = mujoco.mjtConstraintState.mjCNSTRSTATE_CONE.value


def independent(mjm, source, model, data, ctx):
    valid = np.flatnonzero(data.efc_active[0])
    force = np.zeros(data.efc_active.shape[1])
    active = np.zeros(force.shape, np.int32)
    generalized = np.zeros(model.nv)
    penalty = np.zeros(1)
    curve = np.zeros(ctx.h.shape[1:])
    residual = ctx.Jaref[0].astype(float)
    if valid.size:
        np.testing.assert_array_equal(data.efc_type[0, valid], source.efc_type)
        contact = source.efc_type >= mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS.value
        owners = data.efc_id[0, valid]
        np.testing.assert_array_equal(owners[~contact], source.efc_id[~contact])
        np.testing.assert_array_equal(data.contact_geom[0, owners[contact]],
                                      source.contact.geom[source.efc_id[contact]])
        jar = residual[valid]
        mujoco.mj_constraintUpdate(mjm, source, jar, penalty)
        force[valid] = source.efc_force
        generalized[:] = source.qfrc_constraint
        state = source.efc_state.copy()
        active[valid] = state == CONSTRAINT_UPDATE_QUAD
        if np.any(state == CONE):
            indices = np.flatnonzero(state == CONE)
            slot, = np.flatnonzero(cone_rows(model).slots == owners[indices[0]])
            for axis, row in enumerate(indices):
                offset = np.zeros_like(jar)
                offset[row] = 2.0**-12
                for sign in (-1, 1):
                    mujoco.mj_constraintUpdate(mjm, source, jar + sign * offset, None)
                    np.testing.assert_array_equal(source.efc_state, state)
                    curve[slot, :len(indices), axis] -= sign * source.efc_force[indices] / (2 * offset[row])
    change = ctx.qacc[0].astype(float) - data.qacc_smooth[0]
    gauss = 0.5 * (ctx.Ma[0].astype(float) - data.qfrc_smooth[0]) @ change
    result = dict(active=active, efc_force=force, qfrc_constraint=generalized, gauss=gauss, cost=gauss + penalty[0],
                  h=curve)
    if ctx.fri.size:
        rows = cone_rows(model).rows
        mu = ctx.fri[0, :, 0].astype(float)
        result['dm'] = data.efc_D[0, rows[:, 0]] / (mu**2 * (1 + mu**2))
        result['u'] = ctx.fri[0] * np.where(data.efc_active[0], residual, 0)[rows]
    return result


def freeze(scene):
    from neuron_sim.solver.core.solver_common import kernel as _solver

    name = scene.split('_')[0]
    recipe, = (item for item in CASES if item.xml.startswith(name + '/')
               and item.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    mjm, source = rebuild(recipe)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    if scene.endswith('_elliptic'):
        mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    initial = mujoco.MjData(mjm)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(mjm, spec))
    mujoco.mj_getState(mjm, source, state, spec)
    mujoco.mj_setState(mjm, initial, state, spec)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [initial], model, np.float32)
    assert not data.efc_active.any()
    prefix = plan.build_plan(model, through='acceleration').steps
    full = plan.build_plan(model).steps
    assert full[:len(prefix)] == prefix and full[len(prefix)].name == 'solve_newton'
    for step in prefix:
        assert step.kind == 'segment'
        data = launcher.run_segment(model, data, step.name, device='reference')
    assert not data.flags.any() and data.efc_active.any() and not data.efc_active.all()
    if name == 'humanoid':
        assert len(np.unique(data.efc_type[data.efc_active])) > 1
    start = solve_newton.init(model, data)
    accepted = solve_newton.iteration(model, data, start)
    assert accepted.alpha.item() > 0 and accepted.cost < start.cost
    assert np.any(start.qacc != accepted.qacc) and np.any(start.active != accepted.active)
    if scene.endswith('_elliptic'):
        assert start.h.any()
    else:
        assert start.active.any() and (data.efc_active & ~start.active).any()
    kernel = _solver.build(model, G=1, update_only=True)
    frames, replays, references, witness = [], [], [], []
    empty = data.replace(efc_active=np.zeros_like(data.efc_active))
    for label, rows, point in [('start', data, start), ('zero', empty, accepted), ('accepted', data, accepted)]:
        frame = {key: getattr(point if key in ('qacc', 'Ma', 'Jaref', 'fri') else rows, key)[0].copy()
                 for key in kernel.input_names}
        replay = numpy_ref.update_constraint(model, rows, point)
        frames.append(frame)
        replays.append({key: getattr(replay, key)[0] for key in kernel.output_names})
        references.append(independent(mjm, source, model, rows, point))
        witness.append(dict(point=label, valid=np.flatnonzero(frame['efc_active']).tolist(),
                            quadratic=np.flatnonzero(replay.active).tolist(), qacc=frame['qacc'].tolist(),
                            digest=sha256(b''.join(value.tobytes() for value in frame.values())).hexdigest()))

    def stack(items):
        return {key: np.stack([item[key] for item in items]) for key in items[0]}

    info = dict(recipe=recipe.label(), prefix=[step.name for step in prefix], alpha=accepted.alpha.item(),
                points=witness, inputs=kernel.input_names, outputs=kernel.output_names, shapes=kernel.shapes)
    return SimpleNamespace(model=model, kernel=kernel, inputs=stack(frames), replay=stack(replays),
                           reference=stack(references), info=info, rules=TABLE.for_model(name))


def constraint_update_score(case, got, want):
    assert got.keys() == want.keys()
    errors = {}
    for key, expected in want.items():
        actual = got[key]
        assert actual.shape == expected.shape and np.isfinite(expected).all()
        if key == 'active' or (key == 'h' and not expected.any()):
            np.testing.assert_array_equal(actual, expected, err_msg=key)
            errors[key] = dict(max_abs=0, ratio=0)
            continue
        if key in ('dm', 'u', 'h'):
            floor, tol = case.rules.lookup('solve_m', 'solve_m_residual', 'chip')
        else:
            field = 'solver_cost' if key in ('gauss', 'cost') else key
            floor, tol = case.rules.lookup('solve_newton@training', field, 'chip')
        result = metrics.check_array(key, actual, expected.astype(float), floor, tol, np.float32)
        assert result.ok, result.line()
        if key in ('efc_force', 'h', 'u'):
            np.testing.assert_array_equal(actual[expected == 0], 0, err_msg=key)
        errors[key] = dict(max_abs=float(np.max(abs(actual.astype(float) - expected))), ratio=result.err / tol)
    return errors


def measure(case, count):
    from neuron_sim.runtime import conv as _conv, device as _device

    kernel = case.kernel
    ids = np.arange(count) % len(case.info['points'])
    inputs = SimpleNamespace(nenv=count, **{key: value[ids] for key, value in case.inputs.items()})
    device = _device.DeviceData(count, np.float32, {}, {}, {})
    transfers = Counter()
    for batch in kernel.batches(inputs):
        for key, value in zip(kernel.input_names, batch, strict=True):
            device.tensors.setdefault(key, []).append(_device._upload_batch(value, key, transfers))
    batches = (count + 127) // 128
    for key, value in case.replay.items():
        device.fields[key] = (value.shape[1:], np.dtype(np.int32 if key == 'active' else np.float32))
        device.tensors[key] = [None] * batches
    recorder = Recorder()

    def download():
        return {key: _device.read(device, key, np.arange(count), recorder) for key in kernel.output_names}

    def once():
        launches = []
        before = transfers.copy()
        begin = perf_counter()
        _device._launch(case.model, device, kernel, launches, transfers)
        seconds = perf_counter() - begin
        assert transfers == before
        assert [item['nenv'] for item in launches] == [min(128, count - start) for start in range(0, count, 128)]
        assert all(item['executed'] == 'chip' and item['kernel'] == kernel.segment for item in launches)
        return dict(seconds=seconds, launches=[item['seconds'] for item in launches])

    builds = []
    compile_neff = _device._compile_neff

    def observe(leaf, folder):
        begin = perf_counter()
        compiled, tensors = compile_neff(leaf, folder)
        duration = perf_counter() - begin
        binary = Path(compiled.neff_path).read_bytes()
        dump, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(dump.read_text())['functions']
        engines = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
        builds.append(dict(seconds=duration, neff_bytes=len(binary), sha256=sha256(binary).hexdigest(),
                           engines=engines))
        return compiled, tensors

    with patch.object(_device, '_compile_neff', observe):
        warm = once()
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    got = download()
    resident = tuple(tensor for group in device.tensors.values() for tensor in group)
    with patch.object(_device, '_compile', side_effect=AssertionError('recompile')):
        runs = [once() for _ in range(5)]
    current = tuple(tensor for group in device.tensors.values() for tensor in group)
    assert all(old is new for old, new in zip(resident, current, strict=True))
    for key, value in download().items():
        np.testing.assert_array_equal(value.view(np.uint32), got[key].view(np.uint32), err_msg=key)
    report = recorder.report()
    best = min(item['seconds'] for item in runs)
    record = dict(nenv=count, builds=builds, warm=warm, runs=runs, best=best, env_per_second=count / best,
                  sbuf_allocated=kernel.sbuf_allocated, sbuf_peak=kernel.sbuf_peak, emitted=kernel.instructions,
                  resident_tensors=len(resident), timed_copies=0, **transfers, downloads=report['copies']['out'],
                  bytes_out=report['totals']['bytes_out'],
                  batch_rows=[min(128, count - start) for start in range(0, count, 128)])
    for label in ('replay', 'reference'):
        record[label] = constraint_update_score(case, got,
                                                {key: value[ids] for key, value in getattr(case, label).items()})
    record['samples'] = [dict(point=case.info['points'][index]['point'],
                              cost=float(got['cost'][index]), gauss=float(got['gauss'][index]),
                              quadratic=np.flatnonzero(got['active'][index]).tolist(),
                              efc_force=got['efc_force'][index, case.info['points'][index]['valid']].tolist(),
                              max_force=float(abs(got['efc_force'][index]).max()),
                              max_h=float(abs(got['h'][index]).max())) for index in range(min(count, 3))]
    return record, got


@pytest.fixture(scope='module', params=SCENES)
def scene(request):
    assert Path('/dev/neuron0').is_char_device() and TABLE.has_chip()
    case = freeze(request.param)
    return case, {size: measure(case, size) for size in CONSTRAINT_UPDATE_SIZES}


@pytest.mark.parametrize('size', CONSTRAINT_UPDATE_SIZES)
def test_chip_update(scene, size):
    case, results = scene
    record, got = results[size]
    assert len(record['runs']) == 5 and record['replay'].keys() == record['reference'].keys()
    if size > 1:
        for key in ('active', 'efc_force', 'qfrc_constraint', 'h'):
            np.testing.assert_array_equal(got[key][1::3], 0)
        np.testing.assert_array_equal(got['cost'][1::3], got['gauss'][1::3])
        assert got['gauss'][1] > 0 and got['cost'][0] != got['cost'][2]
    if size == 129:
        assert record['batch_rows'] == [128, 1]
        assert not np.array_equal(got['active'][128], got['active'][0])
        np.testing.assert_array_equal(got['active'][128], case.reference['active'][2])


@pytest.mark.parametrize('fault', ['state', 'trial', 'environment', 'curve'])
def test_reject_mismatch(scene, fault):
    case, results = scene
    _, output = results[129]
    wrong = {key: value.copy() for key, value in output.items()}
    if fault == 'state':
        active = wrong['active'][0]
        first = np.flatnonzero(active)[0]
        second = np.flatnonzero(case.inputs['efc_active'][0] & (active == 0))[0]
        active[[first, second]] = active[[second, first]]
    elif fault == 'trial':
        for key in ('cost', 'gauss', 'efc_force', 'qfrc_constraint'):
            wrong[key][0] = output[key][2]
    elif fault == 'environment':
        for value in wrong.values():
            value[[127, 128]] = value[[128, 127]]
    else:
        wrong['h'][0] = 0 if wrong['h'][0].any() else 1
    for reference in (case.replay, case.reference):
        with pytest.raises(AssertionError):
            constraint_update_score(case, wrong, {key: value[np.arange(129) % 3] for key, value in reference.items()})
