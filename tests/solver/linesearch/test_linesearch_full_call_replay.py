"""Replay a full line-search call from a pre-search state, without trial endpoints."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.solver.linesearch.test_solver_linesearch import check_official, launch

MODULE = 'tests.solver.linesearch.test_linesearch_full_call_replay'
INPUTS = ('xml', 'qpos', 'qvel', 'qacc0', 'search')
OUTPUTS = ('alpha', 'improvement', 'qacc', 'Ma', 'Jaref')
XML = '''<mujoco><option solver="Newton" tolerance="0" ls_iterations="4" ls_tolerance="0.01">
    <flag island="disable"/></option><worldbody><body><joint name="slide" type="slide"/>
    <geom size=".1" mass="1"/></body></worldbody><equality><joint joint1="slide"/></equality></mujoco>'''


def freeze(path, count, moving):
    lane = np.arange(count, dtype=np.float32)[:, None] % 5
    np.savez(path, xml=XML, qpos=(lane + 1) / 256, qvel=lane / 32, qacc0=4 - lane,
             search=np.where(lane % 2 == 0, lane + 1, -lane) if moving else np.zeros_like(lane))


def load(path, names):
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(names)
        return dict(packet)


def rebuild(packet):
    mjm = mujoco.MjModel.from_xml_string(packet['xml'].item())
    sources = []
    for pos, vel in zip(packet['qpos'], packet['qvel'], strict=True):
        source = mujoco.MjData(mjm)
        source.qpos[:], source.qvel[:] = pos, vel
        for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
            stage(mjm, source)
        source.efc_force.fill(0)
        sources.append(source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    ctx = replace(init_context(model, data, packet['qacc0']), search=packet['search'])
    return mjm, sources, model, data, ctx


def replay(path, level, output):
    _, _, model, data, ctx = rebuild(load(path, INPUTS))
    if level == 'reference':
        updated, alpha, delta = linesearch_result(model, data, ctx)
        values = dict(alpha=alpha, improvement=-delta, qacc=updated.qacc, Ma=updated.Ma, Jaref=updated.Jaref)
    else:
        assert level in ('simulator', 'compiled')
        actual = launch(model, data, ctx, level, output.with_suffix('.artifacts'), group=(data.nenv + 127) // 128)
        values = {key: getattr(actual, key) for key in OUTPUTS}
    np.savez(output, **values)


def run(path, level):
    output = path.with_name(f'{path.stem}-{level}.npz')
    command = f'import sys; from pathlib import Path; from {MODULE} import replay; ' \
              'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))'
    subprocess.run([sys.executable, '-c', command, path, level, output], check=True,
                   cwd=Path(__file__).resolve().parents[3])
    return SimpleNamespace(**load(output, OUTPUTS))


def verify(metrics, problem, actual, level):
    ctx = problem[-1]
    for key in OUTPUTS:
        shape = ctx.cost.shape if key in ('alpha', 'improvement') else getattr(ctx, key).shape
        assert getattr(actual, key).shape == shape and getattr(actual, key).dtype == np.float32, key
    check_official(metrics, *problem, actual, level, 'full_call_slide')
    moving = np.any(ctx.search != 0, axis=1)
    assert np.all(actual.alpha[moving] != 0) and np.all(actual.improvement[moving] > 0)
    for key in ('qacc', 'Ma', 'Jaref'):
        np.testing.assert_array_equal(getattr(actual, key)[~moving], getattr(ctx, key)[~moving])


@pytest.fixture
def official(monkeypatch):
    from tests.support.mujoco_reference import metrics

    return metrics


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,moving', [(1, False), (7, True), (129, True)],
                         ids=['zero-curvature', 'descent', 'tail'])
def test_full_call(tmp_path, official, count, moving, level):
    path = tmp_path / 'before.npz'
    freeze(path, count, moving)
    problem = rebuild(load(path, INPUTS))
    for backend in ('reference', level):
        verify(official, problem, run(path, backend), backend)


@pytest.mark.simulator
def test_direction_perturbation(tmp_path, official):
    original, changed = tmp_path / 'before.npz', tmp_path / 'reversed.npz'
    freeze(original, 7, True)
    packet = load(original, INPUTS)
    np.savez(changed, **(packet | {'search': -packet['search']}))
    actual = run(changed, 'simulator')
    verify(official, rebuild(load(changed, INPUTS)), actual, 'simulator')
    with pytest.raises(AssertionError, match='ls_step'):
        verify(official, rebuild(packet), actual, 'simulator')
