"""Solved rows and applied loads through the production postconstraint kernel."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.rne_postconstraint import reference as numpy_ref
from tests.support import compiled

SEGMENT = 'rne_postconstraint'
FIELD = 'cfrc_ext'
CASES = ('all', 'contact', 'connect', 'weld', 'user', 'no-user', 'no-contact', 'no-equality',
         'no-connect', 'no-weld', 'separated', 'partial', 'zero')
XML = '''<mujoco>
  <option cone="elliptic"/>
  <default><geom size=".25" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom type="plane" name="floor" size="2 2 .1"/><site name="ground"/>
    <body name="root" pos="0 0 .125"><freejoint/><geom/>
      <body name="fixed" pos=".5 0 0"><geom name="left"/><site name="pin" pos=".125 .25 -.125"/></body>
    </body>
    <body name="peer" pos=".875 0 .125"><freejoint/><geom name="right"/>
      <site name="socket" pos="-.25 .125 .25"/><site name="plate" pos=".25 -.25 .125"/>
    </body>
  </worldbody>
  <contact><pair geom1="left" geom2="right" condim="6"/>
    <pair geom1="floor" geom2="right" condim="6"/></contact>
  <equality><connect site1="pin" site2="socket"/>
    <weld site1="plate" site2="ground" torquescale=".75"/></equality>
</mujoco>'''


def _snapshot(scene, case, scale):
    state = mujoco.MjData(scene)
    state.eq_active[:] = [case not in ('no-connect', 'zero'), case not in ('no-weld', 'zero')]
    if case == 'separated':
        state.qpos[7] += 1
    if case == 'zero':
        state.qpos[9] += 1
    mujoco.mj_forward(scene, state)
    assert state.ncon == {'zero': 0, 'separated': 1}.get(case, 2)
    assert state.ne == state.eq_active @ np.array([3, 6])
    state.efc_force[:] = 0
    expected = np.zeros_like(state.cfrc_ext)

    def apply(body, point, force, torque):
        if body:
            origin = state.subtree_com[scene.body_rootid[body]]
            expected[body, :3] += torque + np.cross(point - origin, force)
            expected[body, 3:] += force

    isolated = case in ('contact', 'connect', 'weld', 'user', 'zero')
    state.xfrc_applied[0] = 4096
    if case == 'user' or (not isolated and case != 'no-user'):
        for name, load in [('fixed', [320, 512, -128, 17, 31, -128]), ('peer', [-24, 36, 80, -11, 7, 23])]:
            body = scene.body(name).id
            applied = state.xfrc_applied[body]
            applied[:] = np.array(load) * scale
            apply(body, state.xipos[body], applied[:3], applied[3:])

    if case == 'contact' or (not isolated and case != 'no-contact'):
        for contact in state.contact:
            assert contact.dim == 6 and contact.efc_address >= state.ne
            bodies = scene.geom_bodyid[contact.geom]
            values = [512, 64, -32, 16, -12, 8] if all(bodies) else [96, -20, 12, -5, 7, 3]
            local = scale * np.array(values)
            state.efc_force[contact.efc_address:contact.efc_address + 6] = local
            force, torque = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
            for body, sign in zip(bodies, (-1, 1), strict=True):
                apply(body, contact.pos, sign * force, sign * torque)

    for index, (kind, values) in enumerate([('connect', [192, -80, 40]), ('weld', [-48, 72, 56, 32, -64, 16])]):
        if not state.eq_active[index] or (isolated and case != kind) or case == 'no-equality':
            continue
        rows = np.flatnonzero(state.efc_id[:state.ne] == index)
        load = np.array(values) * scale
        if case == 'partial' and kind == 'connect':
            load[1] = 0
        state.efc_force[rows] = load
        torque = np.zeros(3) if kind == 'connect' else .5 * scene.eq_data[index, 10] * load[3:]
        for site, sign in ((scene.eq_obj1id[index], 1), (scene.eq_obj2id[index], -1)):
            np.testing.assert_array_equal(state.site_xmat[site], np.eye(3).ravel())
            apply(scene.site_bodyid[site], state.site_xpos[site], sign * load[:3], sign * torque)

    mujoco.mj_rnePostConstraint(scene, state)
    np.testing.assert_array_equal(expected, state.cfrc_ext)
    return state, expected


def _compiled(kernel, data, folder):
    compiler = compiled.fresh()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        batch = dict(zip(kernel.writes, outputs, strict=True))[FIELD]
        assert batch.shape == (128, 1, *data.cfrc_ext.shape[1:])
        batches.append(batch[:, 0])
    assert len(batches) == (data.nenv + 127) // 128
    return np.concatenate(batches)[:data.nenv]


def _check(actual, expected):
    from tests.support.mujoco_reference.kernel_compare import metrics

    bounds = metrics.Tolerances.load().for_model('*').lookup(SEGMENT, FIELD, 'float32')
    return metrics.check_array(FIELD, actual, expected, *bounds, np.float32)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    yield request.param


def _run(level, folder, nenv):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint

    scene = mujoco.MjModel.from_xml_string(XML)
    model = put_model(scene)
    samples = [_snapshot(scene, CASES[lane % len(CASES)], 1 + lane // len(CASES)) for lane in range(nenv)]
    states, references = zip(*samples, strict=True)
    expected = np.stack(references)
    data = put_data(scene, list(states), model, np.float32)
    layout = make_constraint_layout(model)
    connect = next(family.rows for family in layout.families if family.name == 'equality_connect')
    for lane in range(CASES.index('partial'), nenv, len(CASES)):
        assert data.efc_active[lane, connect].all() and data.efc_force[lane, connect.start + 1] == 0
        data.efc_active[lane, connect.start + 1] = False
    for lane in range(CASES.index('no-contact'), nenv, len(CASES)):
        assert (data.contact_cand[lane] >= 0).all() and data.efc_active[lane, layout.ne:].all()
        data.efc_active[lane, layout.ne:] = False
    data.efc_force[~data.efc_active] = 8192
    data.cfrc_ext.fill(np.nan)
    if nenv == 129:
        assert data.efc_active[0].all() and not data.efc_active[CASES.index('zero')].any()
        for case in ('no-connect', 'no-weld', 'separated', 'partial', 'no-contact'):
            assert 0 < data.efc_active[CASES.index(case)].sum() < data.efc_active.shape[1]
        assert not np.array_equal(expected[128], expected[0])
    reference32 = numpy_ref.run(model, data).cfrc_ext
    if level == 'nki':
        with _testing.simulator_only():
            kernel = rne_postconstraint.build(model)
            actual = kernel.simulate(data).cfrc_ext
    else:
        kernel = rne_postconstraint.build(model)
        actual = _compiled(kernel, data, folder)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    checked = _check(actual, expected)
    assert checked.ok and checked.n == expected.size, checked.line()
    _testing.assert_kernel_fields(SEGMENT, '*', {FIELD: actual}, {FIELD: reference32})
    np.testing.assert_array_equal(actual, expected)
    fixed = scene.body('fixed').id
    arm = data.xipos[:, fixed] - data.subtree_com[:, scene.body_rootid[fixed]]
    return actual, expected, fixed, arm


@pytest.mark.parametrize('nenv', [1, 7])
def test_short_batch(level, tmp_path, nenv):
    _run(level, tmp_path, nenv)


@pytest.fixture(scope='module')
def chain(level, tmp_path_factory):
    return _run(level, tmp_path_factory.mktemp('load_chain'), 129)


@pytest.mark.parametrize('case', CASES)
def test_load_chain(chain, case):
    actual, expected, fixed, _ = chain
    lanes = slice(CASES.index(case), None, len(CASES))
    checked = _check(actual[lanes], expected[lanes])
    assert checked.ok and checked.n == expected[lanes].size, checked.line()
    np.testing.assert_array_equal(actual[lanes, :fixed], 0)
    if case == 'zero':
        np.testing.assert_array_equal(actual[lanes], 0)
    else:
        assert np.any(actual[lanes, :, :3]) and np.any(actual[lanes, :, 3:])


def test_source_removal(chain):
    actual, _, fixed, _ = chain
    full = actual[0]
    for source in ('contact', 'connect', 'weld', 'user'):
        contribution = actual[CASES.index(source)]
        assert np.any(contribution)
        np.testing.assert_array_equal(full - actual[CASES.index('no-' + source)], contribution)
    assert all(actual[CASES.index(source), fixed, 3] for source in ('contact', 'connect', 'user'))
    assert full[fixed, 3] == 0


@pytest.mark.parametrize('last', ['user', 'connect'])
def test_reject_last_writer(chain, last):
    actual, expected, fixed, _ = chain
    overwritten = actual[:1].copy()
    overwritten[0, fixed] = actual[CASES.index(last), fixed]
    assert not _check(overwritten, expected[:1]).ok


def test_reject_wrong_origin(chain):
    actual, expected, fixed, arm = chain
    lane = CASES.index('user')
    misplaced = actual[lane:lane + 1].copy()
    misplaced[0, fixed, :3] -= np.cross(arm[lane], misplaced[0, fixed, 3:])
    assert not _check(misplaced, expected[lane:lane + 1]).ok
