"""Replay the CG direction update from frozen caller tiles; only the parent grades against the reference."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PORTS = ('grad', 'gradold', 'Mgrad', 'Mgradold', 'search')
OUTPUTS = ('beta', 'next_search')


def freeze(directory, nenv):
    from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
    from tests.support.cases.cg_direction_cases import direction_cases

    row = np.arange(nenv) % 6
    cases = direction_cases(np.array(['ordinary', 'ordinary', 'ordinary', 'ordinary', 'restart', 'bound'])[row],
                            np.float32)
    cases.gradold[row == 1] = cases.grad[row == 1]
    cases.search[row == 2] *= -1
    cases.Mgradold[row == 3, 1] = cases.Mgrad[row == 3, 1]
    fields = {name: getattr(cases, name) for name in PORTS}
    beta, direction = cg_search_direction(**fields)
    np.savez(directory / 'answer.npz', beta=beta, next_search=direction)

    group = (nenv + 127) // 128
    tiles = {}
    for name, field in fields.items():
        padded = np.zeros((128 * group, field.shape[1]), dtype=np.float32)
        padded[:nenv] = field
        tiles[name] = padded.reshape(128, group, field.shape[1], 1)
    np.savez(directory / 'caller.npz', **tiles)


def replay(packet, backend, destination):
    import nki

    from tests.support.kernel_contract_checks import simulator_only
    from tests.solver.cg.test_cg_next_direction import _wrapper

    with np.load(packet, allow_pickle=False) as archive:
        assert set(archive.files) == set(PORTS)
        args = [archive[name] for name in PORTS]
    partitions, group, dofs, trailing = args[0].shape
    assert (partitions, trailing) == (128, 1)
    assert all(arg.shape == args[0].shape and arg.dtype == np.float32 for arg in args)
    kernel, _ = _wrapper(group, dofs)
    if backend == 'sim':
        with simulator_only():
            outputs = nki.simulate(kernel)(*args)
    elif backend == 'compiled':
        from tests.support.compiled import compile_trn2

        artifacts = destination / 'trn2'
        artifacts.mkdir()
        neff, outputs = compile_trn2(kernel, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    for output, width in zip(outputs, (1, dofs), strict=True):
        assert output.shape == (128, group, width, 1) and output.dtype == np.float32
    np.savez(destination / 'outputs.npz', **dict(zip(OUTPUTS, outputs, strict=True)))


@pytest.fixture(scope='module', params=[1, 7, 129])
def packet(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp('cg-direction')
    freeze(directory, request.param)
    return directory


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['sim', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_direction_replay(packet, backend, tmp_path):
    command = ('import sys; from pathlib import Path; '
               'from tests.solver.cg.test_cg_direction_update_replay import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    str(packet / 'caller.npz'), backend, str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(tmp_path / 'outputs.npz', allow_pickle=False) as actual, np.load(packet / 'answer.npz') as expected:
        for name in OUTPUTS:
            reference = expected[name]
            values = actual[name].reshape(-1, actual[name].shape[2])[:len(reference)]
            np.testing.assert_array_equal(values.reshape(reference.shape), reference, strict=True, err_msg=name)


def test_frozen_contrasts(tmp_path):
    freeze(tmp_path, 7)
    with np.load(tmp_path / 'caller.npz') as caller, np.load(tmp_path / 'answer.npz') as answer:
        for row, changed in enumerate(('gradold', 'search', 'Mgradold'), start=1):
            differences = {name for name in PORTS if not np.array_equal(caller[name][0], caller[name][row])}
            assert differences == {changed}
            assert not np.array_equal(answer['next_search'][row], answer['next_search'][0])
        np.testing.assert_array_equal(answer['beta'][:4], [3, 0, 0, 2])
