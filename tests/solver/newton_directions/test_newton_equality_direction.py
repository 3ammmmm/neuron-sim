# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed equality-only Newton direction.
"""Replay the equality-curvature weight witness through the raw-input equality direction binding."""

import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.types import make_data_class
from tests.primitives.test_chol import _assert_close, check_residual

MODULE = 'tests.solver.newton_directions.test_newton_equality_direction'
LEVELS = ('reference', 'nki', 'compiled')
FIELDS = ('mass', 'grad', 'efc_J', 'efc_D', 'efc_active')


def freeze(path, nenv):
    if nenv < 1:
        raise ValueError('nenv must be positive')
    mass = np.tile(np.array([[3, -1], [-1, 5]], np.float32), (nenv, 1, 1))
    grad = np.tile(np.array([2, -3], np.float32), (nenv, 1))
    jac = np.tile(np.array([[1, 2], [2, -1]], np.float32), (nenv, 1, 1))
    weights = np.ones((nenv, 2), np.float32)
    weights[:, 0] = np.resize([3, 1, 0, 2], nenv)
    np.savez(path, mass=mass, grad=grad, efc_J=jac, efc_D=weights, efc_active=np.ones_like(weights, dtype=bool))


def kernel_output(level, fields, records):
    import mujoco

    from neuron_sim.runtime.loader import put_model
    from neuron_sim.solver.newton_directions import newton_equality_direction as kernel
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.types import make_data_class

    mass, grad, jac, weights, active = fields
    model = put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><joint name="a"/><geom size=".1"/><body><joint name="b"/><geom size=".1"/></body></body>
      </worldbody><equality><joint joint1="a"/><joint joint1="b"/></equality></mujoco>'''))
    ports = dict(M=mass[:, *np.tril_indices(2)], grad=grad, efc_J=jac, efc_D=weights, efc_active=active)
    data = make_data_class(ports)(nenv=len(grad), dtype=np.float32, **ports)
    program = kernel.build(model, (len(grad) + 127) // 128)
    batch, = program.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            output = program.simulate_batch(*batch)
    else:
        compiler = compiled.namespace()
        neff, output = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(records),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert output.shape == (128, program.G, model.nv)
    return output


def replay(path, level, records):
    records.mkdir(parents=True)
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        assert set(packet.files) == set(FIELDS)
        fields = [packet[key] for key in FIELDS]
    mass, grad, jac, weights, active = fields
    if level == 'reference':
        from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
        from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature

        output = newton_direction(equality_curvature(mass, jac, weights, active), grad)
        assert output.shape == grad.shape
    else:
        output = kernel_output(level, fields, records)
    assert output.dtype == np.float32
    np.save(records / 'direction.npy', output, allow_pickle=False)
    manifest = dict(level=level, input_sha256=hashlib.sha256(raw).hexdigest(), nenv=len(grad))
    (records / 'record.json').write_text(json.dumps(manifest) + '\n')


def run_replay(path, level):
    records = path.parent / level
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    command = [sys.executable, '-c', code, str(path), level, str(records)]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    (records / 'stdout.log').write_text(result.stdout)
    (records / 'stderr.log').write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((records / 'record.json').read_text())
    assert record['level'] == level and record['input_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(records / 'direction.npy', allow_pickle=False).reshape(-1, 2)[:record['nenv']]


def compare(path, direction, numpy_ref):
    with np.load(path, allow_pickle=False) as packet:
        matrix = packet['mass'].astype(np.float64)
        rhs = -packet['grad'][..., None]
        for env, rows in enumerate(packet['efc_J'].astype(np.float64)):
            for index, row in enumerate(rows):
                if packet['efc_active'][env, index]:
                    matrix[env] += packet['efc_D'][env, index] * np.outer(row, row)
    expected = np.linalg.solve(matrix, rhs)[..., 0]
    _assert_close(direction, numpy_ref)
    assert_fields({'qacc': direction}, {'qacc': expected}, 'solve_newton@training', dtype=np.float32)
    check_residual(matrix, direction[..., None], rhs, 'kernel')
    if len(direction) > 1:
        assert not np.array_equal(direction[0], direction[1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    path = tmp_path / 'system.npz'
    freeze(path, nenv)
    numpy_ref = run_replay(path, 'reference')
    for level in ('nki', 'compiled'):
        compare(path, run_replay(path, level), numpy_ref)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
@pytest.mark.parametrize('fault', ['ignore_rows', 'shared_update'])
def test_bad_update(tmp_path, level, fault):
    path = tmp_path / 'system.npz'
    freeze(path, 2)
    numpy_ref = run_replay(path, 'reference')
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'ignore_rows':
        changed['efc_active'][:] = False
    else:
        changed['efc_D'][1] = changed['efc_D'][0]
    corrupted = tmp_path / 'fault.npz'
    np.savez(corrupted, **changed)
    direction = run_replay(corrupted, level)
    np.testing.assert_array_equal(direction[0], direction[1])
    with pytest.raises(AssertionError, match='solve_m_residual:'):
        compare(path, direction, numpy_ref)


def inputs(count, rows):
    joints = ''.join(f'<joint joint1="{joint}"/>' for joint in ('a', 'b')[:rows])
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body><joint name="a"/><geom size=".1"/>
        <body><joint name="b"/><geom size=".1"/></body></body></worldbody><equality>{joints}</equality></mujoco>''')
    model = loader.put_model(mjm)
    mass = np.tile(np.array([[3, -1], [-1, 5]], np.float32), (count, 1, 1))
    jac = np.tile(np.array([[1, 2], [2, -1]], np.float32)[:rows], (count, 1, 1))
    weights = np.ones((count, rows), np.float32)
    active = np.ones_like(weights, dtype=bool)
    if rows:
        phase = np.arange(count) % 5
        weights[:, 0] = np.array([2, 2, 3, 1, 0])[phase]
        active[:, 0] = phase != 0
    grad = np.tile(np.array([2, -3], np.float32), (count, 1))
    fields = dict(M=mass[:, *np.tril_indices(2)], grad=grad, efc_J=jac, efc_D=weights, efc_active=active,
                  direction=np.full_like(grad, np.nan))
    return model, make_data_class(fields)(nenv=count, dtype=np.float32, **fields), mass


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count,rows,group', [(1, 0, 1), (7, 1, 1), (129, 2, 2)])
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_equality_direction(level, count, rows, group, tmp_path):
    from neuron_sim.solver.newton_directions import newton_equality_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    model, data, base = inputs(count, rows)
    updated = equality_curvature(base, data.efc_J, data.efc_D, data.efc_active)
    numpy_ref = newton_direction(updated, data.grad)
    independent = base.astype(np.float64)
    for env, matrix in enumerate(independent):
        for row in np.flatnonzero(data.efc_active[env]):
            jac = data.efc_J[env, row]
            matrix += data.efc_D[env, row] * np.outer(jac, jac)
    reference = np.linalg.solve(independent, -data.grad[..., None])[..., 0]
    if rows:
        assert not np.array_equal(reference[0], reference[1])

    program = kernel.build(model, group)
    if level == 'nki':
        with _testing.simulator_only():
            direction = program.simulate(data).direction
    else:
        compiler = compiled.namespace()
        batch, = program.batches(data)
        neff, result = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(tmp_path),
                                                simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0 and result.shape == (128, group, model.nv)
        direction = result.reshape(-1, model.nv)[:count]

    assert direction.dtype == np.float32 and direction.shape == data.grad.shape
    _assert_close(direction, numpy_ref)
    testing.assert_fields({'qacc': direction}, {'qacc': reference}, 'solve_newton@training', dtype=np.float32)
    check_residual(updated, direction[..., None], -data.grad[..., None], 'kernel')


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.newton_directions import newton_equality_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(kernel.BINDING.segment, 'humanoid', group)


@pytest.mark.compiled
def test_compiles():
    from neuron_sim.solver.newton_directions import newton_equality_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(kernel.BINDING.segment, 'pendula') > 0
