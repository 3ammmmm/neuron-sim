# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalUpdateGrad.
"""Freeze pre-selection fields of the Newton initial gradient; replay with no saved decision or gradient."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice
from tests.solver.newton.test_newton_selected_start_gradient import _equality_reference, _selected_gradient

XML = '''<mujoco>
    <option solver="Newton" iterations="0" gravity="0 0 0"><flag island="disable"/></option>
    <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
    <equality><joint joint1="slide" solimp=".5 .5 .001"/></equality></mujoco>'''
INPUTS = ('qacc_warmstart', 'qacc_smooth', 'M', 'qfrc_smooth', 'efc_J', 'efc_aref', 'efc_D',
          'efc_active', 'efc_frictionloss', 'contact_friction')
MODULE = 'tests.solver.newton.test_newton_initial_gradient_cases'
SEGMENT = 'solve_newton@training'


def freeze(path, nenv, swapped=False):
    from neuron_sim.solver.newton import newton_initial_gradient as initial

    _, data, witness = rebuild_newton_initial_choice(np.float32, swapped=swapped)
    assert nenv > 0 and INPUTS == initial.BINDING.reads
    order = np.arange(nenv) % 2
    np.savez(path, xml=XML, **{name: getattr(data, name)[order] for name in INPUTS})
    np.testing.assert_array_equal(witness.use_warmstart, [not swapped, swapped])
    return witness.use_warmstart[order], witness.qacc[order].astype(np.float32)


def load(path):
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'xml', *INPUTS}
        model = loader.put_model(mujoco.MjModel.from_xml_string(packet['xml'].item())).cast(np.float32)
        fields = {name: packet[name] for name in INPUTS}
    data = loader.make_data(model, len(fields['qacc_smooth']), np.float32)
    for name, value in fields.items():
        target = getattr(data, name)
        assert value.shape == target.shape and value.dtype == target.dtype, name
    return model, data.replace(**fields)


def replay(packet, level, output):
    import nki

    from neuron_sim.solver.newton import newton_initial_gradient as initial
    from tests.support import kernel_contract_checks as _testing

    model, data = load(packet)
    kernel = initial.build(model, (data.nenv + 127) // 128)
    args, = kernel.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    elif level == 'trn2':
        records = output.with_suffix('.artifacts')
        records.mkdir(exist_ok=True)
        outputs, _, counts = compile_program(kernel, args, records)
    else:
        raise ValueError(level)
    fields = {}
    for name, tile in zip(('qacc', 'qfrc_smooth', 'qfrc_constraint', 'solver_grad'), outputs, strict=True):
        assert tile.shape == (128, kernel.G, model.nv, 1) and tile.dtype == np.float32
        fields[name] = tile.reshape(-1, model.nv)[:data.nenv]
    np.savez(output, **fields)


def references(packet, choice, start):
    model, data = load(packet)
    selected, reference_start, numpy_ref = _selected_gradient(model, data)
    np.testing.assert_array_equal(selected, choice)
    np.testing.assert_array_equal(reference_start, start)
    warm, smooth = (_equality_reference(data, candidate) for candidate in (data.qacc_warmstart, data.qacc_smooth))
    assert np.all(warm[2] != smooth[2])
    computed = (numpy_ref.Ma, numpy_ref.qfrc_constraint, numpy_ref.grad)
    for left, right, actual in zip(warm, smooth, computed, strict=True):
        expected = np.where(choice[:, None], left, right).astype(np.float32)
        np.testing.assert_array_equal(actual, expected, strict=True)
    return {'solver_grad': numpy_ref.grad, 'qacc': start, 'qfrc_constraint': numpy_ref.qfrc_constraint,
            'qfrc_smooth': numpy_ref.Ma}


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    for name, value in expected.items():
        segment = 'acceleration' if name == 'qfrc_smooth' else SEGMENT
        _testing.assert_kernel_fields(segment, '*', actual, {name: value})
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,swapped', [(1, False), (7, False), (7, True), (129, True)])
def test_frozen_gradient(tmp_path, nenv, swapped):
    packet = tmp_path / 'inputs.npz'
    witness = freeze(packet, nenv, swapped)
    packet.chmod(0o444)
    expected = references(packet, *witness)
    command = (f'import sys; from pathlib import Path; from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    for level in ('nki', 'trn2'):
        output = tmp_path / f'{level}.npz'
        subprocess.run([sys.executable, '-c', command, packet, level, output],
                       cwd=Path(__file__).resolve().parents[3], check=True)
        with np.load(output, allow_pickle=False) as actual:
            check(actual, expected)


@pytest.mark.simulator
def test_wrong_candidate(tmp_path, monkeypatch):
    from neuron_sim.solver.newton import newton_initial_gradient as initial

    packet, output = tmp_path / 'inputs.npz', tmp_path / 'wrong.npz'
    choice, start = freeze(packet, 7)
    expected = references(packet, choice, start)
    select = initial._newton_start.emit

    def wrong_select(context, warm, smooth, warm_cost, smooth_cost):
        return select(context, warm, smooth, smooth_cost, warm_cost)

    monkeypatch.setattr(initial._newton_start, 'emit', wrong_select)
    replay(packet, 'nki', output)
    _, data = load(packet)
    other = np.where(choice[:, None], data.qacc_smooth, data.qacc_warmstart)
    with np.load(output, allow_pickle=False) as actual:
        np.testing.assert_array_equal(actual['qacc'], other)
        np.testing.assert_array_equal(actual['solver_grad'], _equality_reference(data, other)[2].astype(np.float32))
        with pytest.raises(AssertionError, match=r'solver_grad(:|\nMismatched elements:)'):
            check(actual, {'solver_grad': expected['solver_grad']})
