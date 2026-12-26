"""Independent weighted point systems and a planar eccentric attachment.

Replay the same device programs with different routes and previous-step records.
"""

import inspect
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import static as ports
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import reference as pbd_rigid_attachment
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.reference import run
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.reference import run as reference
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch
from tests.coupling.pbd_rigid.test_pbd_rigid_attachment import compare


def _scene(dtype, count=1, rounds=3):
    def batch(values, kind=dtype):
        array = np.array(values, kind)
        return np.broadcast_to(array, (count, *array.shape)).copy()

    args = dict(
        timestep=dtype(.5), position=batch([[.25, 0, 0], [0, .25, 0], [0, 0, .25]]),
        predicted_position=batch([[1, -.5, .25], [.25, .5, -.5], [-.5, .25, 1]]),
        inv_mass=batch([1, .5, 2]), valid=batch([1, 1, 1], bool),
        xpos=batch([[0, 0, .5]]), xquat=batch([[1, 0, 0, 0]]),
        predicted_xpos=batch([[.25, -.25, 0]]), predicted_xquat=batch([[1, 0, 0, 0]]),
        body_inv_mass=batch([.5]), inv_inertia=np.zeros((count, 1, 3, 3), dtype),
        body_valid=batch([1], bool), bindings=np.array([[0, 1], [1, 2]]),
        weights=batch([[.75, .25], [.5, .5]]), body_id=np.array([0, 0]),
        local_anchor=batch([[.125, 0, 0], [0, .25, 0]]), compliance=batch([.125, 0]),
        constraint_valid=batch([1, 1], bool), iterations=rounds,
        node_id=np.array([30, 10, 20]), rigid_id=np.array([12]), link_id=np.array([8, 4]),
        generation=batch([0, 0], int), history=None,
    )
    args['predicted_position'][:, 0, 0] += np.arange(count, dtype=dtype) / 256
    return args


def _reference_check(actual, expected):
    assert actual.dtype in (np.float32, np.float64)
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1)


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _reference(args):
    count, rounds = len(args['position']), args['iterations']
    shape = (count, rounds, 2)
    changes = np.zeros((*shape, 3))
    totals = np.zeros_like(changes)
    shifts = np.zeros((*shape, 2, 3))
    translations = np.zeros_like(changes)
    response = np.zeros((*shape, 3, 3))
    skipped = np.ones(shape, bool)
    active = np.zeros((count, 2), bool)
    original = np.concatenate((args['position'], args['xpos']), axis=1).astype(float)
    predicted = np.concatenate((args['predicted_position'], args['predicted_xpos']), axis=1).astype(float)
    masses = np.column_stack((args['inv_mass'], args['body_inv_mass'])).astype(float)
    state = np.where(masses[..., None] > 0, predicted, original)
    state[:, :3][~args['valid']] = 0
    multiplier = np.zeros((count, 2, 3))
    dt = float(args['timestep'])
    jacobian = np.array([[.75, .25, 0, -1], [0, .5, .5, -1]])
    for env in range(count):
        matrix = np.diag(masses[env])
        for row in range(2):
            active[env, row] = (args['constraint_valid'][env, row] and args['body_valid'][env, 0]
                                and args['valid'][env, row:row + 2].all())
        for sweep in range(rounds):
            for row, gradient in enumerate(jacobian):
                if not active[env, row]:
                    continue
                key = (env, sweep, row)
                mobility = gradient @ matrix @ gradient
                response[key] = mobility * np.eye(3)
                if not mobility:
                    translations[key] = -masses[env, 3] * np.zeros(3)
                    continue
                skipped[key] = False
                alpha = float(args['compliance'][env, row]) / dt**2
                gap = gradient @ state[env] - args['local_anchor'][env, row]
                old = multiplier[env, row].copy()
                multiplier[env, row] = (mobility * old - gap) / (mobility + alpha)
                changes[key] = multiplier[env, row] - old
                delta = matrix @ np.outer(gradient, changes[key])
                shifts[key], translations[key] = delta[row:row + 2], delta[3]
                state[env] += delta
            totals[env, sweep] = multiplier[env]
    speed = (state - original) / dt
    speed[:, :3][~args['valid']] = 0
    material = jacobian[:, :3] @ state[:, :3]
    rigid = state[:, 3:] + args['local_anchor']
    material[~active] = rigid[~active] = 0
    return dict(position=state[:, :3], xpos=state[:, 3:], velocity=speed[:, :3], body_velocity=speed[:, 3:],
                multiplier=multiplier, multiplier_history=totals, delta_multiplier=changes, correction=shifts,
                translation=translations, response=response, material_anchor=material, rigid_anchor=rigid,
                active=active, no_response=skipped)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,rounds', [(1, 0), (1, 1), (7, 2), (129, 5)])
def test_shared_body(dtype, count, rounds):
    args = _scene(dtype, count, rounds)
    args['inv_mass'][1::5, 1] = 0
    args['body_inv_mass'][2::5] = 0
    args['valid'][3::7, 0] = False
    args['constraint_valid'][4::7, 1] = False
    args['body_valid'][5::7] = False
    args['body_inv_mass'][5::7] = 0
    args['inv_mass'][6::7] = 0
    args['body_inv_mass'][6::7] = 0
    expected = _reference(args)
    result = run(**args)
    for name, value in expected.items():
        actual = getattr(result, name)
        if value.dtype == bool:
            _exact(actual, value)
        else:
            assert actual.dtype == dtype
            _reference_check(actual, value)
    _exact(result.history.valid, (~expected['no_response']).any(1))
    _exact(result.history.multiplier, result.multiplier)
    _exact(result.xquat, args['xquat'])
    _exact(result.omega, np.zeros_like(result.omega))
    _exact(result.rotation, np.zeros_like(result.rotation))
    for mass, field, velocity in [('inv_mass', 'position', 'velocity'), ('body_inv_mass', 'xpos', 'body_velocity')]:
        fixed = args[mass] == 0
        _exact(getattr(result, field)[fixed], args[field][fixed])
        _exact(getattr(result, velocity)[fixed], np.zeros_like(args[field][fixed]))
    for field in ('correction', 'translation', 'delta_multiplier'):
        values = getattr(result, field)[expected['no_response']]
        _exact(values, expected[field][expected['no_response']].astype(dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_anchor(dtype):
    args = _scene(dtype, rounds=1)
    args['constraint_valid'][0, 1] = False
    args['weights'][0, 0] = [1, 0]
    args['local_anchor'][0, 0] = [1, 0, 0]
    args['predicted_xpos'][:] = 0
    args['predicted_position'][0, 0] = [1, .75, 0]
    args['inv_inertia'][0, 0] = np.diag([.25, .5, 1])
    result = run(**args)
    _reference_check(result.response[0, 0, 0], np.diag([1.5, 2.5, 2]))
    _reference_check(result.multiplier[0, 0], np.array([0, -.25, 0]))
    _reference_check(result.position[0, 0], np.array([1, .5, 0]))
    _reference_check(result.xpos[0, 0], np.array([0, .125, 0]))
    _reference_check(result.rotation[0, 0, 0], np.array([0, 0, .25]))
    _reference_check(result.xquat[0, 0], np.array([np.cos(.125), 0, 0, np.sin(.125)]))
    _reference_check(result.omega[0, 0], np.array([0, 0, .5]))
    _reference_check(result.rigid_anchor[0, 0], np.array([np.cos(.25), np.sin(.25) + .125, 0]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_recovery(dtype, monkeypatch):
    args = _scene(dtype, rounds=4)
    args['inv_inertia'][0, 0] = np.eye(3)
    args['predicted_xquat'][0, 0] = [-np.cos(.25), 0, -np.sin(.25), 0]
    args['constraint_valid'][:] = False
    recover = pbd_rigid_attachment.pbd_velocity_recovery
    calls = []

    def counted(*inputs):
        calls.append(inputs)
        return recover(*inputs)

    monkeypatch.setattr(pbd_rigid_attachment, 'pbd_velocity_recovery', counted)
    result = run(**args)
    assert len(calls) == 1
    _exact(result.position, args['predicted_position'])
    _exact(result.xpos, args['predicted_xpos'])
    _exact(result.xquat, args['predicted_xquat'])
    _exact(result.velocity, np.array([[[1.5, -1, .5], [.5, .5, -1], [-1, .5, 1.5]]], dtype))
    _exact(result.body_velocity, np.array([[[.5, -.5, -1]]], dtype))
    _reference_check(result.omega[0, 0], np.array([0, 1, 0]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_identity(dtype):
    args = _scene(dtype, 7)
    first = run(**args)
    args['history'] = first.history
    args['generation'][1, 0] += 1
    args['weights'][2, 0] = [.5, .5]
    args['local_anchor'][3, 0, 1] += .5
    args['compliance'][4, 0] *= 2
    args['constraint_valid'][5, 0] = False
    args['inv_mass'][6] = args['body_inv_mass'][6] = 0
    args['predicted_position'] *= -1
    second = run(**args)
    slots = np.array([[0, 1]] + [[-1, 1]] * 5 + [[-1, -1]], np.intp)
    _exact(second.claimed_slot, slots)
    _exact(second.previous_multiplier, np.where(slots[..., None] >= 0, first.multiplier, 0))
    _exact(second.history.valid, np.array([[1, 1]] * 5 + [[0, 1], [0, 0]], bool))
    _exact(second.multiplier[5:, 0], np.zeros((2, 3), dtype))
    args['history'] = second.history
    args['constraint_valid'][:] = True
    args['inv_mass'][6] = 1
    third = run(**args)
    _exact(third.claimed_slot[5:], slots[5:])
    assert third.history.valid.all()
    _reference_check(third.multiplier[5:], _reference(args)['multiplier'][5:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reorder_and_cold_start(dtype):
    args = _scene(dtype)
    first = run(**args)
    args['history'] = first.history
    for name in ('link_id', 'bindings', 'body_id'):
        args[name] = args[name][::-1]
    for name in ('weights', 'local_anchor', 'compliance'):
        args[name] = args[name][:, ::-1]
    args['bindings'] = args['bindings'][:, ::-1]
    args['weights'] = args['weights'][:, :, ::-1]
    args['predicted_position'][:] = args['predicted_xpos']
    args['predicted_position'][0, 0, 0] += .5
    args['iterations'] = 1
    second = run(**args)
    _exact(second.claimed_slot, np.array([[1, 0]], np.intp))
    _exact(second.previous_multiplier, first.multiplier[:, ::-1])
    _reference_check(second.multiplier[0, 0], np.array([0, .25 / 1.125, 0]))
    _exact(second.multiplier, np.zeros_like(second.multiplier) + second.delta_multiplier[:, 0])
    args['iterations'] = 0
    empty = run(**args)
    assert not empty.history.valid.any()
    _exact(empty.claimed_slot, np.full((1, 2), -1, np.intp))
    _exact(empty.history.multiplier, np.zeros((1, 2, 3), dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_next_step_and_empty_topology(dtype):
    args = _scene(dtype, 7)
    first = run(**args)
    args.update(position=first.position, xpos=first.xpos, xquat=first.xquat, history=first.history,
                predicted_position=first.position + dtype(.25) * first.velocity,
                predicted_xpos=first.xpos + dtype(.25) * first.body_velocity, timestep=dtype(.25))
    second = run(**args)
    expected = _reference(args)
    for name in ('position', 'velocity', 'xpos', 'body_velocity', 'multiplier', 'multiplier_history'):
        _reference_check(getattr(second, name), expected[name])
    _exact(second.previous_multiplier, first.multiplier)
    empty = args.copy()
    for name in ('bindings', 'body_id', 'link_id'):
        empty[name] = args[name][:0]
    for name in ('weights', 'compliance', 'local_anchor', 'generation', 'constraint_valid'):
        empty[name] = args[name][:, :0]
    detached = run(**empty)
    assert detached.multiplier_history.shape == (7, 3, 0, 3)
    _exact(detached.position, args['predicted_position'])
    _exact(detached.xpos, args['predicted_xpos'])
    args['history'] = detached.history
    reconnected = run(**args)
    _exact(reconnected.claimed_slot, np.full((7, 2), -1, np.intp))
    _exact(reconnected.previous_multiplier, np.zeros((7, 2, 3), dtype))
    _reference_check(reconnected.multiplier, expected['multiplier'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_singular_rotation_drops_history(dtype):
    args = _scene(dtype)
    args['history'] = run(**args).history
    args['inv_mass'][:] = args['body_inv_mass'][:] = 0
    args['inv_inertia'][0, 0] = np.eye(3)
    args['constraint_valid'][0, 0] = False
    result = run(**args)
    assert result.active[0, 1] and result.no_response.all()
    assert not result.history.valid.any()
    _exact(result.xquat, args['xquat'])
    _exact(result.history.multiplier, np.zeros((1, 2, 3), dtype))
    _exact(result.claimed_slot, np.full((1, 2), -1, np.intp))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['link_id', 'node_id', 'rigid_id'])
def test_replaced_identity(dtype, field):
    args = _scene(dtype)
    args['history'] = run(**args).history
    args[field][0] += 100
    result = run(**args)
    slots = np.array([[-1, -1 if field == 'rigid_id' else 1]], np.intp)
    _exact(result.claimed_slot, slots)
    _exact(result.previous_multiplier[0, 0], np.zeros(3, dtype))
    _reference_check(result.multiplier, _reference(args)['multiplier'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_binding(dtype):
    args = _scene(dtype)
    assert pbd_rigid_exchange.BINDING is ports.BINDING
    assert ports.STAGES == () and ports.BINDING.segment == 'pbd_rigid_exchange'
    assert ports.BINDING.reads == tuple(inspect.signature(run).parameters)
    for value in args.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = run(*(args[name] for name in ports.BINDING.reads))
    assert result._fields == ports.BINDING.writes
    assert not np.shares_memory(result.multiplier, result.history.multiplier)
    assert not np.shares_memory(args['weights'], result.history.weights)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_contract(dtype):
    args = _scene(dtype)
    history = run(**args).history
    for change in (dict(link_id=np.array([1, 1])), dict(generation=np.array([0, 0])), dict(iterations=-1),
                   dict(history=history._replace(valid=np.ones((2, 2), bool))),
                   dict(history=history._replace(multiplier=np.full((1, 2, 3), np.nan, dtype)))):
        with pytest.raises(ValueError):
            run(**(args | change))


CASES = ('shared', 'tail', 'fixed', 'zero_response', 'no_rounds', 'eccentric', 'rotation_only', 'disabled',
         'reordered', 'generation', 'link', 'body', 'node', 'weights', 'anchor', 'compliance', 'reconnect', 'step')
EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module')
def programs():
    return {}


def _inputs(case):
    count = {'tail': 129, 'shared': 1}.get(case, 7)
    scene = _scene(np.float32, count, 0 if case == 'no_rounds' else 2)
    for name in ('xpos', 'xquat', 'predicted_xpos', 'predicted_xquat', 'body_inv_mass', 'inv_inertia', 'body_valid'):
        scene[name] = np.repeat(scene[name], 2, axis=1)
    scene['predicted_xpos'][:, 1, 1] = .75
    scene['rigid_id'] = np.array([2**50, 2**50 + 1])
    scene['node_id'] = np.array([2**63 + 1, 2**32 + 2, 2**32 + 3], np.uint64)
    scene['link_id'] += 2**40
    scene['generation'] += 2**48
    if case == 'tail':
        scene['constraint_valid'][::3, 0] = False
        scene['local_anchor'][::3, 0] = np.nan
        scene['valid'][1::5, 2] = False
        scene['weights'][1::5, 1] = np.nan
        scene['body_valid'][2::7, 0] = False
        scene['inv_mass'][::4, 1] = 0
        scene['predicted_position'][-1, 0, 1] = 2
    if case == 'fixed':
        scene['inv_mass'][:, 1] = 0
        scene['body_inv_mass'][::2] = 0
    if case in ('zero_response', 'rotation_only'):
        scene['inv_mass'].fill(0)
        scene['body_inv_mass'].fill(0)
    if case in ('eccentric', 'rotation_only'):
        scene['inv_inertia'][:, 0] = np.diag([1, .5, 2])
        scene['predicted_xquat'][:, 0] = [-1, 0, 0, 0]
    if case == 'disabled':
        scene['constraint_valid'].fill(False)
        scene['compliance'].fill(np.nan)
    if case == 'reconnect':
        scene['constraint_valid'][::2, 0] = False
    return scene


def _change(scene, case, previous):
    scene['history'] = previous.history
    if case == 'reordered':
        for name in ('bindings', 'body_id', 'link_id'):
            scene[name] = scene[name][::-1].copy()
        for name in ('weights', 'local_anchor', 'compliance', 'constraint_valid', 'generation'):
            scene[name] = scene[name][:, ::-1].copy()
        scene['bindings'] = scene['bindings'][:, ::-1]
        scene['weights'] = scene['weights'][:, :, ::-1]
    elif case == 'generation':
        scene['generation'][::2, 1] += 1
    elif case == 'link':
        scene['link_id'][0] += 1
    elif case == 'body':
        scene['body_id'][0] = 1
    elif case == 'node':
        scene['bindings'][0, 0] = 2
    elif case == 'weights':
        scene['weights'][::2, 1] = [.25, .75]
    elif case == 'anchor':
        scene['local_anchor'][::2, 0, 2] += 2**-22
    elif case == 'compliance':
        scene['compliance'][::2, 1] += .125
    elif case == 'reconnect':
        scene['constraint_valid'].fill(True)
    elif case == 'step':
        scene.update(position=previous.position, xpos=previous.xpos, xquat=previous.xquat,
                     predicted_position=previous.position + scene['timestep'] * previous.velocity,
                     predicted_xpos=previous.xpos + scene['timestep'] * previous.body_velocity)


def _systems(scene, actual, expected, solves):
    calls = iter(solves)
    double = {name: value.astype(np.float64) if getattr(value, 'dtype', None) == np.float32 else value
              for name, value in scene.items()}
    double['history'] = None
    response64 = reference(**double).response
    worst = np.zeros(3)
    for sweep in range(scene['iterations']):
        for row in range(len(scene['bindings'])):
            active = expected.active[:, row]
            if not active.any():
                continue
            solved = ~expected.no_response[:, sweep, row]
            rhs = next(calls).args[1].astype(float)
            assert rhs.shape == (solved.sum(), 3)
            if not solved.any():
                continue
            key = (solved, sweep, row)
            alpha = scene['compliance'][solved, row].astype(float) / float(scene['timestep'])**2
            matrix = expected.response[key].astype(float) + alpha[:, None, None] * np.eye(3)
            condition = np.linalg.cond(response64[key] + alpha[:, None, None] * np.eye(3), np.inf)
            delta = actual.delta_multiplier[key].astype(float)
            target = expected.delta_multiplier[key].astype(float)
            terms = matrix * delta[:, None, :]
            residual = abs(terms.sum(-1) - rhs) / (EPS * (sweep + 1) * (abs(terms).sum(-1) + abs(rhs) + 1))
            forward = abs(delta - target) / (EPS * (sweep + 1) * condition[:, None] * (abs(target) + 1))
            worst = np.maximum(worst, [condition.max(), residual.max(), forward.max()])
    assert next(calls, None) is None
    assert (worst[1:] <= 1).all()


def _kernel_check(scene, actual):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.kernel import RigidAttachment
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel

    with patch.object(_chol, 'solve', wraps=_chol.solve) as solve:
        expected = reference(**scene)
    assert kernel.BINDING is ports.BINDING and isinstance(actual, ports.Exchange)
    compare(RigidAttachment(*actual[:15]), RigidAttachment(*expected[:15]), scene)
    _systems(scene, actual, expected, solve.call_args_list)
    for name in ('active', 'claimed_slot'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    for name in ports.History._fields[:-1]:
        np.testing.assert_array_equal(getattr(actual.history, name), getattr(expected.history, name), strict=True)
    np.testing.assert_array_equal(actual.history.multiplier, actual.multiplier, strict=True)
    for name in ('multiplier_history', 'previous_multiplier'):
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        ratio = abs(value.astype(float) - target) / (EPS * (1 + abs(target.astype(float))))
        assert (ratio <= 1).all(), name
    if scene['iterations']:
        np.testing.assert_array_equal(actual.multiplier_history[:, -1], actual.multiplier, strict=True)
    np.testing.assert_array_equal(actual.previous_multiplier[actual.claimed_slot < 0], 0)
    if scene['history'] is not None:
        env, row = np.nonzero(expected.claimed_slot >= 0)
        saved = scene['history'].multiplier[env, expected.claimed_slot[env, row]]
        assert actual.previous_multiplier[env, row].tobytes() == saved.tobytes()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_exchange(level, case, programs, tmp_path_factory):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    scene = _inputs(case)
    spec, data = kernel.bind(**scene)
    plan = kernel.build(spec)
    launches = []

    def launch(leaf, *args):
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        launches.append(leaf.segment.split('_')[-1])
        key = (leaf.segment, leaf.shapes)
        folder = programs.get(key) or tmp_path_factory.mktemp(leaf.segment)
        outputs = _launch(programs, key, leaf, args, folder)
        for name, value in zip(leaf.writes, outputs, strict=True):
            assert value.shape[:2] == (128, 1)
            if name == 'no_response':
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            else:
                assert value.dtype == np.float32
        return outputs

    actual = None
    for step in range(2 if case in CASES[8:] else 1):
        if step:
            _change(scene, case, actual)
            other, data = kernel.bind(**scene)
            assert other == spec
        launches.clear()
        if level == 'nki':
            with _testing.simulator_only():
                actual, info = _conv.run_segment(spec, data, kernel.BINDING.segment)
            launches.extend(item['kernel'].split('_')[-1] for item in info['steps'])
        else:
            actual = plan.run(data, launch)
        stages = ['initialize', *['sweep'] * spec.iterations, 'recover']
        assert launches == stages * ((data.nenv + 127) // 128)
        _kernel_check(scene, actual)


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel

    scene = _inputs('shared')
    scene['history'] = reference(**scene).history
    for name in ('bindings', 'body_id', 'link_id'):
        scene[name] = scene[name][:0]
    for name in ('weights', 'compliance', 'local_anchor', 'generation', 'constraint_valid'):
        scene[name] = scene[name][:, :0]
    _kernel_check(scene, kernel.run(**scene))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['multiplier', 'velocity'])
def test_nki_detects_fault(monkeypatch, fault):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel

    scene = _inputs('shared')
    if fault == 'multiplier':
        project = kernel.emit

        def lose_total(cx, spec):
            outputs = project(cx, spec)
            cx.issue('copy', cx.fields['multiplier'], outputs[6])
            return outputs

        monkeypatch.setattr(kernel, 'emit', lose_total)
    else:
        recover = kernel._recover

        def twice(cx, spec):
            velocity, *rest = recover(cx, spec)
            return (cx.binary('add', velocity), *rest)

        monkeypatch.setattr(kernel, '_recover', twice)
    faulty = kernel.run(**scene)
    with pytest.raises(AssertionError, match=fault):
        _kernel_check(scene, faulty)
