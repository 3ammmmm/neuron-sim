"""Freeze two body-fixed points and replay the point Jacobian without reconstructing a pose."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.types import Model, Option
from tests.constraint.core.test_efc_jac import compile_program


def freeze(path, nenv, seed):
    import mujoco

    model = testing.model('pendula')
    body = model.joint('joint9').bodyid.item()
    bodies = np.full(2, body, dtype=np.int32)
    local = np.array([[.13, -.08, .21], [-.24, .32, .07]])
    cdof = np.empty((nenv, model.nv, 6), np.float32)
    com = np.empty((nenv, model.nbody, 3), np.float32)
    points = np.empty((nenv, 2, 3), np.float32)
    jacp = np.empty((nenv, 2, model.nv, 3), np.float32)
    jacr = np.empty_like(jacp)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    for env in range(nenv):
        data.qpos[:] = model.qpos0
        mujoco.mj_integratePos(model, data.qpos, rng.normal(size=model.nv), .2)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        cdof[env], com[env] = data.cdof, data.subtree_com
        points[env] = data.xpos[body] + local @ data.xmat[body].reshape(3, 3).T
        for slot, point in enumerate(points[env]):
            pos = np.empty((3, model.nv))
            rot = np.empty_like(pos)
            mujoco.mj_jac(model, data, pos, rot, point.astype(np.float64), body)
            jacp[env, slot], jacr[env, slot] = pos.T, rot.T

    delta = abs(jacp[:, 0] - jacp[:, 1]).max(axis=(1, 2))
    assert np.all(delta > .1)
    np.testing.assert_array_equal(jacr[:, 0], jacr[:, 1])
    assert np.all(np.any(jacr != 0, axis=(1, 2, 3)))
    assert np.all(np.any(np.all((jacp == 0) & (jacr == 0), axis=(1, 3)), axis=1))
    np.savez(path, bodies=bodies, body_rootid=model.body_rootid, body_parentid=model.body_parentid,
             dof_bodyid=model.dof_bodyid, cdof=cdof, subtree_com=com, points=points, jacp=jacp, jacr=jacr)


def replay(path, backend):
    import nki

    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        cdof, com, points = (packet[key] for key in ('cdof', 'subtree_com', 'points'))
        bodies = tuple(packet['bodies'].tolist())
        nenv, nv, _ = cdof.shape
        model = Model(Option(), {'nv': nv, 'nbody': com.shape[1]},
                      {key: packet[key] for key in ('body_rootid', 'body_parentid', 'dof_bodyid')}, {}, np.float32)
        group = (nenv + 127) // 128
        rows = np.arange(128 * group).reshape(128, group) % nenv
        ports = cdof[rows], com[rows], points[rows]
        kernel = _efc_jac.build(model, group, bodies=bodies)
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel.function)(*ports)
        elif backend == 'compiled':
            with TemporaryDirectory() as artifacts:
                outputs, _, counts = compile_program(kernel, ports, artifacts)
        else:
            raise ValueError(backend)
        for field, output in zip(('jacp', 'jacr'), outputs, strict=True):
            assert output.shape == (128, group, len(bodies) * nv, 3)
            got = output.reshape(-1, len(bodies), nv, 3)[:nenv]
            want = packet[field]
            try:
                _testing.assert_kernel_fields('constraint_assemble', 'pendula', {'efc_J': got}, {'efc_J': want})
            except AssertionError as error:
                raise AssertionError(f'{backend} {field}: {error}') from error


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    path = tmp_path / 'points.npz'
    freeze(path, nenv, seed=75 + nenv)
    command = ('import sys; from pathlib import Path; '
               'from tests.constraint.core.test_point_jacobian_replay import replay; '
               "replay(Path(sys.argv[1]), 'nki'); replay(Path(sys.argv[1]), 'compiled')")
    subprocess.run([sys.executable, '-c', command, str(path)],
                   cwd=Path(__file__).resolve().parents[3], check=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_other_point(tmp_path, backend):
    path = tmp_path / 'original.npz'
    freeze(path, 7, seed=82)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    changed['points'][:, 0] = changed['points'][:, 1]
    path = tmp_path / 'wrong-point.npz'
    np.savez(path, **changed)
    with pytest.raises(AssertionError, match=rf'^{backend} jacp: efc_J: .* > '):
        replay(path, backend)
