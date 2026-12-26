"""Freeze a lower CSR input; replay without MuJoCo state or a dense input."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.types import Model, Option, make_data_class
from tests.support import fixtures as testing

MODULE = 'tests.solver.newton.test_newton_mass_base'
CSR = ('M_rowadr', 'M_rownnz', 'M_colind')


@pytest.fixture
def arm():
    return mujoco.MjModel.from_xml_string('''
      <mujoco><default><joint axis="0 0 1" armature="0.1"/>
        <geom type="capsule" size="0.05" fromto="0 0 0 1 0 0" mass="1"/>
      </default><worldbody><body><joint/><geom/><body pos="1 0 0">
        <joint/><geom/></body></body></worldbody></mujoco>''')


def reference_batch(arm, dtype, angles):
    sources = []
    for angle in angles:
        source = mujoco.MjData(arm)
        source.qpos[1] = angle
        mujoco.mj_forward(arm, source)
        sources.append(source)
    model = loader.put_model(arm).cast(dtype)
    return model, loader.put_data(arm, sources, model, dtype), sources


def product(arm, source, vector):
    result = np.empty(arm.nv)
    mujoco.mj_mulM(arm, source, result, vector)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_c_mass_columns(arm, dtype):
    model, data, sources = reference_batch(arm, dtype, [0, 0.7, 1.5])
    expected = np.stack([np.column_stack([product(arm, source, axis) for axis in np.eye(arm.nv)])
                         for source in sources])
    testing.assert_fields({'M': mass_base(model, data)}, {'M': expected}, 'crb', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_recover_qacc(arm, dtype):
    model, data, sources = reference_batch(arm, dtype, [0, 0.7, 1.5])
    qacc = np.array([[1., -2.], [-0.5, 3.], [2., 0.]])
    rhs = np.stack([product(arm, source, vector) for source, vector in zip(sources, qacc, strict=True)])
    lower, failed = _chol.factor(mass_base(model, data))
    assert not failed.any()
    actual = _chol.solve(lower, rhs.astype(dtype))
    testing.assert_fields({'qacc': actual}, {'qacc': qacc}, 'solve_newton@training', dtype=dtype)


def test_pose_is_local(arm):
    model, original, _ = reference_batch(arm, np.float64, [0.1, 0.7])
    _, changed, _ = reference_batch(arm, np.float64, [0.1, 1.5])
    before, after = mass_base(model, original), mass_base(model, changed)
    np.testing.assert_array_equal(after[0], before[0])
    assert after[1, 0, 1] != before[1, 0, 1]


def test_row_update_is_private(arm):
    model, data, _ = reference_batch(arm, np.float64, [0, 0.7])
    raw = data.M.copy()
    base = mass_base(model, data)
    before = base.copy()
    row = np.array([1., -2.])
    base[0] += np.outer(row, row)
    np.testing.assert_array_equal(base[1], before[1])
    np.testing.assert_array_equal(data.M, raw)
    np.testing.assert_array_equal(mass_base(model, data), before)


def kernel_batch(coupled, count):
    child = '<body pos="1 0 0"><joint/><geom/></body>' if coupled else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><joint axis="0 0 1" armature=".1"/>
        <geom type="capsule" size=".05" fromto="0 0 0 1 0 0" mass="1"/></default><worldbody>
        <body><joint/><geom/>{child}</body><body pos="0 3 0"><joint type="slide"/><geom mass="3"/>
        </body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    states = []
    for angle in np.linspace(0, 2.4, count):
        state = mujoco.MjData(mjm)
        state.qpos[1] = angle
        mujoco.mj_forward(mjm, state)
        states.append(state)
    data = loader.put_data(mjm, states, model, np.float32)
    return mjm, model, data, states


def compiled(program, data, folder):
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    args, = program.batches(data)
    path, result = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(path).stat().st_size
    assert size > 0
    return result.reshape(-1, *data.mass.shape[1:])[:data.nenv]


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('coupled,count,group', [(False, 1, 1), (True, 7, 1), (True, 129, 2)])
def test_mass_and_action(coupled, count, group, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton.newton_mass_base import kernel

    mjm, model, source, states = kernel_batch(coupled, count)
    expected = mass_base(model, source)
    if coupled:
        assert expected[0, 0, 1] != expected[-1, 0, 1]
        assert not np.array_equal(source.M, source.qLD)
    program = kernel.build(model, group)
    data = make_data_class(('M', 'qLD', 'mass'))(nenv=count, dtype=np.float32, M=source.M,
                                                 qLD=source.qLD, mass=np.full_like(expected, np.nan))
    raw_before = data.M.copy()
    if level == 1:
        with _testing.simulator_only():
            result = program.simulate(data).mass
        padded, valid = layout.pad(data, group)
        padded.M[~valid] = np.nan
        np.testing.assert_array_equal(program.simulate(padded).mass[valid], result)
    else:
        result = compiled(program, data, tmp_path)
    np.testing.assert_array_equal(result, expected, strict=True)
    assert program.reads == ('M',) and program.writes == ('mass',)
    np.testing.assert_array_equal(data.M, raw_before)
    assert not np.shares_memory(result, data.M)

    columns = np.stack([np.column_stack([product(mjm, state, axis) for axis in np.eye(model.nv)]) for state in states])
    testing.assert_fields({'M': result}, {'M': columns}, 'crb', dtype=np.float32)
    accel = np.random.default_rng(160).normal(size=(count, model.nv)).astype(np.float32)
    rhs = np.stack([product(mjm, state, vector) for state, vector in zip(states, accel, strict=True)])
    factors, failed = _chol.factor(result)
    assert not failed.any()
    recovered = _chol.solve(factors, rhs.astype(np.float32))
    _testing.assert_kernel_fields('solve_newton@training', '*', {'qacc': recovered}, {'qacc': accel})


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing
    model = loader.put_model(testing.model('humanoid'))
    peak = _testing.check_capacity('_newton_mass_base', 'humanoid', group)
    assert peak == 4 * group * (model.nC + model.nv**2)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing
    assert _testing.check_compiles('_newton_mass_base', 'pendula') > 0


def freeze(path, nenv):
    import mujoco

    if nenv < 1:
        raise ValueError('nenv must be positive')
    model = mujoco.MjModel.from_xml_string('''<mujoco><default><joint armature=".125"/>
      <geom size=".1" mass="1" contype="0" conaffinity="0"/></default><worldbody>
      <body><joint type="slide" axis="1 0 0"/><geom/><body><joint axis="0 0 1"/><geom/>
      <body><joint type="slide" axis="1 0 0"/><geom/></body></body></body>
      <body><joint type="slide"/><geom/></body></worldbody></mujoco>''')
    state = mujoco.MjData(model)
    raw = np.empty((nenv, model.nC), np.float32)
    dense = np.empty((nenv, model.nv, model.nv), np.float64)
    for env, angle in enumerate(np.linspace(.2, 2.8, nenv)):
        state.qpos[1:3] = angle, .5
        mujoco.mj_fwdPosition(model, state)
        raw[env] = state.M
        mujoco.mj_fullM(model, state, dense[env])
    reference = dense.astype(np.float32)
    assert np.all(np.linalg.eigvalsh(reference) > 0)
    diagonals = reference.diagonal(axis1=1, axis2=2)
    assert np.all(diagonals == diagonals[0])
    assert np.unique(reference[:, 2, 0]).size == nenv
    assert np.all(reference[:, 3, :3] == 0)
    np.savez(path, M=raw, nv=model.nv, nC=model.nC, **{key: getattr(model, key) for key in CSR})
    frozen_model, inputs = load(path)
    np.testing.assert_array_equal(mass_base(frozen_model, inputs), reference, strict=True)


def load(path):
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'M', 'nv', 'nC', *CSR}
        sizes = {key: int(packet[key]) for key in ('nv', 'nC')}
        model = Model(opt=Option(), sizes=sizes, arrays={key: packet[key] for key in CSR}, stat={}, dtype=np.float32)
        raw = packet['M']
    assert raw.ndim == 2 and raw.shape[1] == model.nC and raw.dtype == np.float32
    inputs = make_data_class(('M',))(nenv=len(raw), dtype=np.float32, M=raw)
    return model, inputs


def replay(path, level, records):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    model, inputs = load(path)
    expected = mass_base(model, inputs)
    group = (inputs.nenv + 127) // 128
    kernel = _newton_mass_base.build(model, group)
    assert kernel.reads == ('M',) and kernel.writes == ('mass',)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    (matrix,), = kernel.batches(inputs)
    assert matrix.shape == (128, group, model.nC)
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(matrix)
    elif level == 'compiled':
        from tests.support import compiled as compiled_support

        compiler = compiled_support.namespace()
        records.mkdir(parents=True, exist_ok=True)
        neff, result = compiler['compile_trn2'](kernel.function, matrix, artifacts_dir=str(records),
                                                simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
    else:
        raise ValueError(level)
    assert result.shape == (128, group, model.nv, model.nv)
    actual = result.reshape(-1, model.nv, model.nv)[:inputs.nenv]
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=f'{level} mass mismatch')


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_replay(tmp_path, nenv, level):
    path = tmp_path / 'csr.npz'
    freeze(path, nenv)
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    result = subprocess.run([sys.executable, '-c', command, str(path), level, str(tmp_path / 'compiler')],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['diagonal_only', 'swap_environments'])
def test_rejects_wrong_mass(tmp_path, monkeypatch, fault, level):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    path = tmp_path / 'csr.npz'
    freeze(path, 7)
    if fault == 'diagonal_only':
        def diagonal_only(context, model, raw):
            result = context.temp(model.nv, model.nv)
            context.issue('fill', result, result, 0.)
            for row, address in enumerate(model.M_rowadr + model.M_rownnz - 1):
                context.issue('copy', result.rows(row, 1).cols(row), raw.rows(int(address), 1))
            return result

        monkeypatch.setattr(_newton_mass_base, 'emit_mass_base', diagonal_only)
    else:
        batches = _conv.Kernel.batches

        def swapped(kernel, inputs):
            raw = inputs.M.copy()
            raw[[0, 1]] = raw[[1, 0]]
            return batches(kernel, inputs.replace(M=raw))

        monkeypatch.setattr(_conv.Kernel, 'batches', swapped)
    with pytest.raises(AssertionError, match=f'{level} mass mismatch'):
        replay(path, level, tmp_path / 'compiler')
