"""Replay supplied frictionless contact records without collision detection or row inputs.

Compare both outputs of the resident row emitter to the frictionless position reference and the addressed C row.
"""

import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.constraint.contact_rows.frictionless_position import frictionless_position
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.contact_rows.test_frictionless_position import _contact

SEGMENT = 'constraint_assemble'
FIELDS = ('efc_pos', 'efc_margin')
INPUTS = ('contact_dist', 'contact_includemargin', 'valid')


def freeze(path, case, nenv):
    index = np.arange(nenv)
    dist = (index - nenv // 2).astype(np.float32) / 4096
    margin = (1 + index % 7).astype(np.float32) / 64
    valid = np.ones(nenv, np.int32)
    if case == 'zero-margin':
        dist.fill(-1 / 64)
        margin.fill(0)
    elif case == 'vary-margin':
        dist.fill(-1 / 64)
    elif case == 'vary-distance':
        margin.fill(1 / 32)
    elif case == 'mixed':
        valid[::11] = 0
        dist[::11], margin[::11] = np.nan, np.inf
    else:
        raise ValueError(case)
    order = np.random.default_rng(56).permutation(nenv)
    np.savez(path, contact_dist=dist[order], contact_includemargin=margin[order], valid=valid[order])
    return {'efc_pos': np.where(valid, dist, 0)[order], 'efc_margin': np.where(valid, margin, 0)[order]}


def replay(path, backend):
    from neuron_sim.constraint.contact_rows import frictionless_row_position as position
    from tests.support.kernel_contract_checks import simulator_only

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(INPUTS)
        dist, margin, valid = (packet[name] for name in INPUTS)
    nenv = dist.size
    assert dist.shape == margin.shape == valid.shape == (nenv,)
    assert dist.dtype == margin.dtype == np.float32 and valid.dtype == np.int32
    if backend == 'reference':
        active = valid.astype(bool)
        result = {}
        for name, field in zip(FIELDS, frictionless_position(dist[active], margin[active]), strict=True):
            result[name] = np.zeros(nenv, field.dtype)
            result[name][active] = field
    else:
        group = (nenv + 127) // 128
        shape = (128, group, 1, 1)
        args = [np.pad(field, (0, 128 * group - nenv)).reshape(shape) for field in (dist, margin, valid)]
        kernel = position.build(None, group)
        if backend == 'sim':
            with simulator_only():
                outputs = kernel.simulate_batch(*args)
        elif backend == 'compiled':
            from tests.constraint.core.test_efc_jac import compile_program

            artifacts = Path(mkdtemp(dir=path.parent, prefix='trn2-'))
            outputs, _, _ = compile_program(kernel, args, artifacts)
        else:
            raise ValueError(backend)
        result = {}
        for name, tile in zip(FIELDS, outputs, strict=True):
            assert tile.shape == shape
            result[name] = tile.reshape(-1)[:nenv]
    np.savez(path.with_name(f'{backend}.npz'), **result)


def run_packet(path, backend):
    command = ('import sys; from pathlib import Path; '
               'from tests.constraint.contact_rows.test_frictionless_row_position import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2])')
    subprocess.run([sys.executable, '-c', command, str(path), backend],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(path.with_name(f'{backend}.npz'), allow_pickle=False) as result:
        assert set(result.files) == set(FIELDS)
        return dict(result)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', [('zero-margin', 1), ('vary-margin', 7), ('vary-distance', 7), ('mixed', 129)])
def test_replay(case, nenv, tmp_path):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    path = tmp_path / 'input.npz'
    expected = freeze(path, case, nenv)
    numpy_ref = run_packet(path, 'reference')
    assert_fields(numpy_ref, expected, SEGMENT, dtype=np.float32)
    for backend in ('sim', 'compiled'):
        actual = run_packet(path, backend)
        assert_fields(actual, expected, SEGMENT, dtype=np.float32)
        assert_kernel_fields(SEGMENT, '*', actual, numpy_ref)


@pytest.mark.simulator
@pytest.mark.parametrize('fault,field', [('drop-margin', 'efc_margin'), ('swap-envs', 'efc_pos')])
def test_reject_corrupt_replay(fault, field, tmp_path):
    path = tmp_path / 'input.npz'
    expected = freeze(path, 'vary-distance', 7)
    with np.load(path, allow_pickle=False) as packet:
        records = dict(packet)
    if fault == 'drop-margin':
        records['contact_includemargin'].fill(0)
    else:
        for values in records.values():
            values[[0, 1]] = values[[1, 0]]
    np.savez(path, **records)
    actual = run_packet(path, 'sim')
    with pytest.raises(AssertionError, match=rf'^{field}:'):
        assert_fields(actual, expected, SEGMENT, dtype=np.float32)


def _inputs(case, nenv):
    env = np.arange(nenv)
    height = .25 + (env % 7 - 3) / 256
    margin = .03125 + (env % 9) / 256
    valid = np.ones(nenv, dtype=np.int32)
    if case == 'vary-margin':
        height[:] = .25
    elif case == 'vary-distance':
        margin[:] = .03125
    elif case == 'invalid':
        valid[:] = 0
    elif case == 'mixed':
        order = np.random.default_rng(162).permutation(nenv)
        height = .24 + order / 8192
        margin = .015625 + (order % 17) / 512
        valid[order % 5 == 0] = 0
    else:
        margin[:] = 0
    dist, include, pos, row_margin = np.array([_contact(z, inc, np.float32)
                                               for z, inc in zip(height, margin, strict=True)]).T
    dist, include = dist.astype(np.float32), include.astype(np.float32)
    dist[valid == 0], include[valid == 0] = np.nan, np.inf
    active = valid.astype(bool)
    numpy_ref = {name: np.zeros(nenv, np.float32) for name in FIELDS}
    numpy_ref['efc_pos'][active], numpy_ref['efc_margin'][active] = frictionless_position(dist[active], include[active])
    reference = {name: np.where(active, field, 0.) for name, field in zip(FIELDS, (pos, row_margin), strict=True)}
    return (dist, include, valid), numpy_ref, reference


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('case,nenv', [('zero-margin', 1), ('vary-margin', 7), ('vary-distance', 7),
                                      ('invalid', 1), ('mixed', 129)])
def test_position_fields(case, nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.constraint.contact_rows import frictionless_row_position as position
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference import metrics

    fields, numpy_ref, reference = _inputs(case, nenv)
    group = (nenv + 127) // 128
    kernel = position.build(None, group)
    assert kernel.sbuf_peak == _testing.check_capacity(position.BINDING.segment, 'pendula', group)
    lanes = np.arange(128 * group) % nenv
    shape = (128, group, 1, 1)
    args = tuple(field[lanes].reshape(shape) for field in fields)
    if compiled:
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    actual = {}
    for name, tile in zip(FIELDS, outputs, strict=True):
        assert tile.shape == shape
        actual[name] = tile.reshape(-1)[:nenv]
        floor, tolerance = metrics.Tolerances.load().lookup(SEGMENT, name, 'kernel')
        result = metrics.check_array(name, actual[name], numpy_ref[name], floor, tolerance, np.float32)
        assert result.ok, result.line()
    assert_fields(actual, reference, SEGMENT, dtype=np.float32)
