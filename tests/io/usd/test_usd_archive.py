"""SI motion and absolute joint identity through public USD checkpoints."""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.io.checkpoint import checkpoint_step_extension as checkpoint
from neuron_sim.runtime import launcher
from neuron_sim.io.usd.usd_step_extension import load_usd
from tests.support.cases import usd_restart_reference as ref
from tests.rigid.core.test_rk4_next_step_derivative import _compile
from tests.runtime.test_layout_constraint_cases import kernel_compare

KEYS = tuple(key for key in ref.KEYS if key in ref.LIMITS or key == (ref.LOOSE, 'transX'))
BODIES = {ref.LEFT: 'A', ref.RIGHT: 'B', ref.LOOSE: 'C'}
FIELDS = ('qpos', 'qvel', 'time', 'qfrc_applied', 'qacc_warmstart')
TOLS = kernel_compare.metrics.Tolerances.load().for_model('*')
equal = np.testing.assert_array_equal


def _scene(cm):
    radius, low, high, stop = (50, -25, 75, -50) if cm else (.5, -.25, .75, -.5)
    bodies = ''.join(f'''def Sphere "{name}" (apiSchemas=["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {{
        double radius={radius} float physics:mass=10 }}\n''' for name in 'BCA')
    locked = ('transY', 'transZ', 'rotX', 'rotY')
    schemas = ','.join(f'"PhysicsLimitAPI:{axis}"' for axis in ref.AXES)
    locks = '\n'.join(f'float limit:{axis}:physics:low=1 float limit:{axis}:physics:high=0' for axis in locked)

    def pin(side, body, limits):
        return f'''def Xform "{side}" {{ def PhysicsJoint "Pin" (apiSchemas=[{schemas}]) {{
            rel physics:body1=</{body}> {locks} {limits} }} }}'''

    left = pin('Left', 'A', f'''float limit:transX:physics:low={low} float limit:transX:physics:high={high}
                                float limit:rotZ:physics:high=90''')
    right = pin('Right', 'B', f'''float limit:rotZ:physics:low=-45 float limit:rotZ:physics:high=180
                                  float limit:transX:physics:low={stop}''')
    loose = 'def PhysicsPrismaticJoint "Loose" { rel physics:body1=</C> token physics:axis="X" }'
    joints = [left, loose, right] if cm else [right, loose, left]
    return f'''#usda 1.0
    (metersPerUnit={0.01 if cm else 1} upAxis="Z")
    def PhysicsScene "World" {{ float physics:gravityMagnitude=0 int physics:timeStepsPerSecond=16 }}
    {bodies} def Scope "Rig" {{ {' '.join(joints)} }}'''


def _addresses(sim):
    model = sim._model
    names = model.names.tobytes()

    def name(start):
        return names[start:].split(b'\0', 1)[0].decode()

    keys = [tuple(name(start).rsplit(':', 1)) for start in model.name_jntadr]
    assert sorted(keys) == sorted(KEYS)
    assert model.nq == model.nv == len(KEYS) and model.opt.timestep == 1 / 16
    equal(model.geom_size[:, 0], [.5] * 3)
    equal(model.body_mass[1:], [10.] * 3)
    equal(model.body_inertia[1:], np.ones((3, 3)))
    for index, key in enumerate(keys):
        path, axis = key
        assert name(model.name_bodyadr[model.jnt_bodyid[index]]) == '/' + BODIES[path]
        equal(model.jnt_axis[index], [1, 0, 0] if axis == 'transX' else [0, 0, 1])
        assert model.jnt_type[index] == (2 if axis == 'transX' else 3)
        assert bool(model.jnt_limited[index]) == (key in ref.LIMITS)
        bounds = ref.LIMITS[key][1:] if key in ref.LIMITS else (0., 0.)
        maximum = float(np.finfo(np.float32).max)
        equal(model.jnt_range[index], np.clip(bounds, -maximum, maximum), err_msg=str(key))
    order = [keys.index(key) for key in KEYS]
    pos, vel = model.jnt_qposadr[order], model.jnt_dofadr[order]
    for addresses in (pos, vel):
        equal(np.sort(addresses), np.arange(len(KEYS)))
    return pos, vel


MASS = np.array([10 if axis == 'transX' else 1 for _, axis in KEYS], np.float32)


def _seed(sim, count):
    pos, vel = _addresses(sim)
    rows = np.arange(count)
    columns = [ref.KEYS.index(key) for key in KEYS]
    initial = {field: value[rows % 3].astype(np.float32) for field, value in ref.trajectory(0).items()}
    for field in ('qpos', 'qvel', 'qfrc_applied'):
        initial[field] = initial[field][:, columns] + rows[:, None].astype(np.float32) / 65536
    initial['qfrc_applied'] *= MASS
    initial['time'] += rows.astype(np.float32) / 256
    sim.write(**{field: value if field == 'time' else value[:, np.argsort(pos if field == 'qpos' else vel)]
                 for field, value in initial.items()})
    _check(sim, initial)


def _check(sim, expected):
    pos, vel = _addresses(sim)
    state = sim.read(*FIELDS, 'flags', 'overflow_count')
    assert not state['flags'].any() and not state['overflow_count'].any()
    for field in FIELDS:
        if field != 'time':
            state[field] = state[field][:, pos if field == 'qpos' else vel]
        if field in expected:
            equal(state[field], expected[field], strict=True, err_msg=field)
    return {field: state[field] for field in FIELDS}


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def engine(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    simulate = _conv.Kernel.simulate_batch
    programs = {}
    launches = []

    def launch(leaf, *args):
        launches.append(leaf.segment)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return simulate(leaf, *args)
        key = (digest, leaf.segment, leaf.shapes, leaf.G)
        if key not in programs:
            result, programs[key] = _compile(leaf, args, tmp_path_factory.mktemp(leaf.segment))
            return result
        return programs[key](*args)

    digest = None

    def run(sim, archive=None, order=None):
        nonlocal digest
        digest = checkpoint.model_digest(sim._model)
        launches.clear()
        with patch.object(_conv.Kernel, 'simulate_batch', launch):
            if archive is None:
                sim.step()
            else:
                checkpoint.restore_state(sim, archive, env_ids=order)
        log = launcher.last_run()
        assert log['device'] == 'sim' and log['nstep'] == int(archive is None)
        assert {'kinematics', 'factor_m', 'acceleration', 'cg_start', 'cg_iteration'} <= set(launches)
        assert ('integrate_euler' in launches) == (archive is None)

    return run


def _compare(segment, field, actual, expected):
    rule = TOLS.lookup(segment, field, 'float32')
    report = kernel_compare.metrics.check_array(field, actual, expected, *rule, np.float32)
    assert report.ok, report.line()


def _body_motion(sim, entry):
    actual = sim.read('xpos', 'xquat', 'cvel')
    for body, path in enumerate((ref.RIGHT, ref.LOOSE, ref.LEFT), 1):
        slide = KEYS.index((path, 'transX'))
        equal(actual['xpos'][:, body, 0], entry['qpos'][:, slide], strict=True)
        velocity = np.zeros_like(actual['cvel'][:, body])
        velocity[:, 3] = entry['qvel'][:, slide]
        angle = np.zeros(len(velocity))
        if path != ref.LOOSE:
            hinge = KEYS.index((path, 'rotZ'))
            angle[:] = entry['qpos'][:, hinge]
            velocity[:, 2] = entry['qvel'][:, hinge]
        quat = np.zeros((len(velocity), 4))
        quat[:, 0], quat[:, 3] = np.cos(angle / 2), np.sin(angle / 2)
        _compare('kinematics', 'xquat', actual['xquat'][:, body], quat)
        _compare('com_vel', 'cvel', actual['cvel'][:, body], velocity)


def _advance(sim, run):
    entry = _check(sim, {})
    run(sim)
    _body_motion(sim, entry)
    state = _check(sim, {'qfrc_applied': entry['qfrc_applied']})
    acceleration = entry['qfrc_applied'].astype(float) / MASS
    velocity = entry['qvel'] + acceleration / 16
    expected = dict(qvel=velocity, qpos=entry['qpos'] + velocity / 16,
                    time=entry['time'] + 1 / 16, qacc_warmstart=acceleration)
    for field, value in expected.items():
        _compare('integrate_euler', field, state[field], value)
    return state


@pytest.mark.parametrize('cm,count', [(True, 1), (False, 3), (True, 129), (False, 7)])
def test_usd_continuation(engine, cm, count, tmp_path):
    source = load_usd(_scene(cm), count, 'sim')
    _seed(source, count)
    saved = _advance(source, engine)
    archive = tmp_path / 'state'
    checkpoint.save_state(source, archive)
    continuous = _advance(source, engine)
    target = load_usd(_scene(not cm), count, 'sim')
    order = np.arange(count)[::-1]
    engine(target, archive, order)
    restored = _check(target, {field: value[order] for field, value in saved.items()})
    _body_motion(target, restored)
    resumed = _advance(target, engine)
    for field, value in continuous.items():
        equal(resumed[field], value[order], strict=True, err_msg=field)


@pytest.fixture(scope='module')
def saved_rig(engine, tmp_path_factory):
    source = load_usd(_scene(True), 3, 'sim')
    _seed(source, 3)
    _advance(source, engine)
    archive = tmp_path_factory.mktemp('rig') / 'state'
    checkpoint.save_state(source, archive)
    return archive


@pytest.mark.parametrize('old,new', [('"Left"', '"West"'), ('"Right"', '"East"'),
                                     ('high=75', 'high=0.75'), ('high=90', 'high=45')])
def test_usd_foreign_archive(saved_rig, old, new):
    target = load_usd(_scene(True).replace(old, new), 3, 'sim')
    before = target.read(*FIELDS)
    with pytest.raises(ValueError, match='incompatible archive header'):
        checkpoint.restore_state(target, saved_rig)
    for field, value in target.read(*FIELDS).items():
        equal(value, before[field], strict=True)
