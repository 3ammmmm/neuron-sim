"""Equal resultant forces at distinct depths of a moving articulated tree."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from tests.chip.solver.test_post_body_net_force import _cuts
from tests.solver.postconstraint.test_rne_site_acceleration_observation import POST, TOLS, runner

pytestmark = pytest.mark.chip

TREE = '''<mujoco>
  <option gravity=".5 -1 -3"/>
  <default><geom type="box" size=".12 .08 .15" mass="1.25" contype="0" conaffinity="0"/></default>
  <worldbody><body name="ancestor"><joint axis="1 2 1"/><geom pos=".1 .2 -.15"/>
    <body name="middle" pos=".4 -.2 .3"><joint axis="0 1 -1"/><geom pos=".2 0 .1"/>
      <body name="leaf" pos=".2 .35 .25"><joint axis="1 0 1"/><geom pos="-.1 .1 .2"/></body>
    </body>
    <body name="peer" pos="-.3 .15 .2"><joint axis="1 -1 0"/><geom pos=".1 .1 .1"/></body>
  </body></worldbody>
</mujoco>'''
SHARES = {'baseline': (0, 0), 'ancestor': (1, 0), 'leaf': (0, 1), 'split': (.25, .75)}


def _frame(scene, lane, shares):
    data = mujoco.MjData(scene)
    rng = np.random.default_rng(1787 + lane)
    data.qpos[:] = rng.uniform(-.6, .6, scene.nq)
    data.qvel[:] = rng.uniform(-.75, .75, scene.nv)
    mujoco.mj_forward(scene, data)
    assert data.nefc == data.ncon == 0
    data.qacc[:] = rng.uniform(-2, 2, scene.nv)
    force = np.array([2., -4., 8.]) * (1 + lane / 256)
    for name, share in zip(('ancestor', 'leaf'), shares, strict=True):
        data.xfrc_applied[scene.body(name).id, :3] = share * force
    mujoco.mj_rnePostConstraint(scene, data)
    return data


def _launch(model, entry):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    WRITES = rne_postconstraint.BINDING.writes
    for field in WRITES:
        getattr(entry, field).fill(np.nan)
    view = _testing.resident_view(model, entry)
    assert launcher.run_segment(model, view._data, POST, device='trn') is view._data
    record = launcher.last_run()
    assert record['executed'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, entry.nenv - start) for start in range(0, entry.nenv, 128)]
    assert all(item['executed'] == 'chip' and item['kernel'] == POST and item['seconds'] > 0 for item in launches)
    actual = view.read(*WRITES)
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in actual.values())
    return actual, launches


def _compare(case, actual, terms):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    WRITES = rne_postconstraint.BINDING.writes
    checks = runner.compare(case, actual, TOLS, 'float32', np.float32)
    assert {check.field for check in checks} == set(WRITES)
    for check in checks:
        assert check.ok and check.n == actual[check.field].size, check.line()
    reference = np.stack([source['dense']['cfrc_int'] for source in case.expected])
    return dict(fraction_C={check.field: float(check.err / check.tol) for check in checks},
                balance_C=_balance(actual['cfrc_int'], reference, terms))


def _balance(actual, reference, magnitude):
    error = abs(actual - reference)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + magnitude))
    assert ratio.max() <= 1, f'cut imbalance: {ratio.max()}'
    return float(ratio.max())


def _run(scene, model, count, shares):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    WRITES = rne_postconstraint.BINDING.writes
    sources = [_frame(scene, lane, shares) for lane in range(count)]
    expected = [{'dense': {field: getattr(data, field).copy() for field in WRITES}} for data in sources]
    case = runner.Case(runner.seglib.get(POST), POST, 'ancestor_load', 'ancestor.xml', None, count, 0, 0, 1,
                       scene, scene, [], expected, {})
    actual, launches = _launch(model, loader.put_data(scene, sources, model, np.float32))

    def batch(field):
        return np.stack([getattr(data, field) for data in sources])

    force = batch('xfrc_applied')[..., :3]
    center = batch('subtree_com')[:, scene.body_rootid]
    position = batch('xipos')
    external = np.concatenate((np.cross(position - center, force), force), axis=-1)
    local = postconstraint_body_wrench(batch('cinert'), batch('cvel'), batch('cacc'), external)
    magnitude = abs(local + external) + abs(external)
    membership = _cuts(scene.body_parentid)
    cuts = membership @ local
    terms = membership @ magnitude
    report = dict(launches=launches, cuts={}, **_compare(case, actual, terms))
    internal = actual['cfrc_int'].astype(np.float64)
    error = abs(internal - batch('cfrc_int'))
    for body in range(scene.nbody):
        report['cuts'][scene.body(body).name] = dict(
            torque_abs_C=float(error[:, body, :3].max()), force_abs_C=float(error[:, body, 3:].max()),
            balance_ratio=_balance(internal[:, body], cuts[:, body], terms[:, body]))
    return SimpleNamespace(case=case, actual=actual, internal=internal, force=force, position=position,
                           center=center, anchor=batch('xanchor'), cuts=cuts, terms=terms, report=report)


@pytest.fixture(scope='module', params=[1, 7, 129])
def runs(request):
    scene = mujoco.MjModel.from_xml_string(TREE)
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 2, 1])
    model = loader.put_model(scene).cast(np.float32)
    results = {name: _run(scene, model, request.param, shares) for name, shares in SHARES.items()}
    return results


@pytest.mark.parametrize('name', ['ancestor', 'leaf', 'split'])
def test_joint_loads(runs, name):
    base, loaded = runs['baseline'], runs[name]
    np.testing.assert_array_equal(loaded.force.sum(axis=1), runs['ancestor'].force[:, 1])
    np.testing.assert_array_equal(loaded.actual['cfrc_ext'][..., 3:], loaded.force)
    np.testing.assert_array_equal(loaded.actual['cfrc_ext'][:, [0, 2, 4]], 0.)
    np.testing.assert_array_equal(loaded.actual['cacc'], base.actual['cacc'])
    delta = loaded.internal - base.internal
    errors = {}
    for body, sources in ((1, [1, 3]), (2, [3]), (3, [3]), (4, [])):
        joint = loaded.anchor[:, body - 1]
        arm = loaded.center[:, body] - joint
        change = delta[:, body]
        moment = change[:, :3] + np.cross(arm, change[:, 3:])
        forces = loaded.force[:, sources]
        moments = np.cross(loaded.position[:, sources] - joint[:, None], forces)
        scale = loaded.terms[:, body] + base.terms[:, body]
        force_ratio = _balance(change[:, 3:], -forces.sum(axis=1), scale[:, 3:])
        lever = abs(arm[:, [1, 2, 0]]) * scale[:, [5, 3, 4]] + abs(arm[:, [2, 0, 1]]) * scale[:, [4, 5, 3]]
        moment_ratio = _balance(moment, -moments.sum(axis=1), scale[:, :3] + lever)
        errors[loaded.case.mjm_r.body(body).name] = dict(force_ratio=force_ratio, moment_ratio=moment_ratio)
        if not forces.any():
            assert loaded.internal[:, body].tobytes() == base.internal[:, body].tobytes()
        else:
            assert np.all(np.linalg.norm(moment, axis=1) > 0)


@pytest.mark.parametrize('fault', ['downward', 'missing_leaf'])
def test_reject_misallocation(runs, fault):
    run = runs['split']
    wrong = run.actual['cfrc_int'].copy()
    external = run.actual['cfrc_ext']
    if fault == 'downward':
        wrong[:, 2:4] -= external[:, 1:2]
    else:
        wrong[:, :3] += external[:, 3:4]
    with pytest.raises(AssertionError, match='cut imbalance'):
        _compare(run.case, run.actual | {'cfrc_int': wrong}, run.terms)
    with pytest.raises(AssertionError, match='cut imbalance'):
        _balance(wrong, run.cuts, run.terms)
