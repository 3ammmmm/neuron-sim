"""Run the same joint frames through NKI and the compiled trn2 program."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.rigid_fem_cable_joint import reference as numpy_ref
from neuron_sim.coupling.deformable.rigid_fem_cable_joint.reference import run
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, nenv=1, count=3):
    rng = np.random.default_rng(3901)

    def vectors(size, width=3):
        return rng.uniform(-0.5, 0.5, (nenv, size, width)).astype(dtype)

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype)
    tets = np.array([[2, 0, 3, 1], [1, 2, 3, 4]])
    points = np.array([[1, 2, 3], [4, 1, 1], [4, 3, 5]], dtype)[:count] / 8
    fem_position, fem_velocity = vectors(5), vectors(5)
    binding = fem_embedded_surface(reference, tets, points, np.tile([1, 0], (count, 1)),
                                   fem_position, fem_velocity, np.zeros((nenv, count, 3), dtype))
    quat = vectors(2, 4)
    quat /= np.linalg.norm(quat, axis=2, keepdims=True)
    return dict(
        xpos=vectors(2), xquat=quat, body_velocity=vectors(2), omega=vectors(2),
        body_inv_mass=np.tile(np.array([0.5, 0.75], dtype), (nenv, 1)),
        inv_inertia=np.tile(np.array([[1, .2, 0], [.2, .75, -.1], [0, -.1, .5]], dtype), (nenv, 2, 1, 1)),
        body_id=np.array([1, 1, 0])[:count], local_anchor=vectors(count)[0],
        fem_position=fem_position, fem_velocity=fem_velocity,
        fem_inv_mass=np.tile(np.array([1, 2, .5, 1.5, .75], dtype), (nenv, 1)),
        tets=tets, owner=binding.owner, weights=binding.weights,
        cable_position=vectors(3), cable_velocity=vectors(3), cable_node=np.array([2, 0, 2])[:count],
        cable_inv_mass=np.tile(np.array([.75, 2, 1], dtype), (nenv, 1)),
        dt=np.linspace(.25, .375, nenv, dtype=dtype), beta=.125,
        compliance=np.array([.0625, .125, .09375], dtype)[:count],
    )


def dense(data, env):
    def state(name):
        return data[name][env].astype(float)

    count = len(data['owner'])
    inverse = np.concatenate([state(name + '_inv_mass') for name in ('body', 'fem', 'cable')])
    mobility = np.diag(np.repeat(np.r_[inverse, np.zeros(2)], 3))
    for body in range(2):
        start = 30 + body * 3
        if inverse[body]:
            mobility[start:start + 3, start:start + 3] = state('inv_inertia')[body]
    velocity = np.vstack([state(name) for name in ('body_velocity', 'fem_velocity', 'cable_velocity', 'omega')])
    positions = np.vstack([state(name) for name in ('xpos', 'fem_position', 'cable_position')])
    mapping = np.zeros((count, 3, 3, 36))
    anchors = np.empty((count, 3, 3))
    barycentric = np.array([[2, 2, 3, 1], [1, 2, 1, 4], [2, 1, 3, 2]]) / 8
    for link, body in enumerate(data['body_id']):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, state('xquat')[body])
        arm = rotation.reshape(3, 3) @ data['local_anchor'][link]
        endpoint = 7 + data['cable_node'][link]
        nodes = 2 + data['tets'][int(link == 2)]
        anchors[link] = positions[body] + arm, barycentric[link] @ positions[nodes], positions[endpoint]
        for axis in range(3):
            mapping[link, 0, axis, 3 * body + axis] = 1
            mapping[link, 0, :, 30 + 3 * body + axis] = np.cross(np.eye(3)[axis], arm)
            mapping[link, 1, axis, 3 * nodes + axis] = barycentric[link]
            mapping[link, 2, axis, 3 * endpoint + axis] = 1
    jacobian = (mapping[:, 1:] - mapping[:, :1]).reshape(-1, 36)
    step = float(data['dt'][env])
    regularizer = np.diag(data['compliance'].astype(float).repeat(6) / step**2)
    system = np.block([[np.eye(36), -mobility @ jacobian.T], [jacobian, regularizer]])
    bias = data['beta'] * (anchors[:, :1] - anchors[:, 1:]) / step
    solution = np.linalg.solve(system, np.r_[velocity.ravel(), bias.ravel()])
    updated = solution[:36].reshape(-1, 3)
    ends = solution[36:].reshape(count, 2, 3)
    impulse = (jacobian.T @ solution[36:]).reshape(-1, 3)
    reaction = np.where((np.r_[inverse, inverse[:2]] == 0)[:, None], -impulse, 0)
    response = mapping @ mobility @ mapping.swapaxes(-1, -2)
    return dict(anchors=anchors, anchor_velocity=mapping @ velocity.ravel(),
                fem_response=response[:, 1, 0, 0], body_response=response[:, 0],
                impulse=np.concatenate((-ends.sum(axis=1, keepdims=True), ends), axis=1),
                body_impulse=impulse[:2], fem_impulse=impulse[2:7], cable_impulse=impulse[7:10],
                angular_impulse=impulse[10:], body_reaction=reaction[:2], fem_reaction=reaction[2:7],
                cable_reaction=reaction[7:10], angular_reaction=reaction[10:], body_velocity=updated[:2],
                fem_velocity=updated[2:7], cable_velocity=updated[7:10], omega=updated[10:])


@pytest.mark.parametrize('nenv,count,fixed', [(1, 1, 'free'), (7, 1, 'hard'), (7, 3, 'free'),
                                             (7, 3, 'body'), (7, 3, 'nodes'), (129, 3, 'mixed')])
def test_dense(dtype, nenv, count, fixed):
    data = scene(dtype, nenv, count)
    if fixed == 'hard':
        data['compliance'][:] = 0
    if fixed in ('body', 'mixed'):
        data['body_inv_mass'][::2, 1] = 0
    if fixed in ('nodes', 'mixed'):
        data['fem_inv_mass'][:, [0, 3]] = 0
        data['cable_inv_mass'][1::2, 2] = 0
    expected = [dense(data, env) for env in range(nenv)]
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = run(**data)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    assert result.valid.all() and not result.no_response.any() and not result.failed.any()
    maximum = 0
    for name in expected[0]:
        actual = getattr(result, name)
        assert actual.dtype == dtype
        reference = np.stack([row[name] for row in expected])
        ratio = abs(actual - reference) / ((1 + abs(reference)) * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1, (name, ratio.max())
        maximum = max(maximum, ratio.max())
    transfers = []
    for side in ('body', 'fem', 'cable'):
        inverse = data[side + '_inv_mass'][..., None]
        mask = inverse[..., 0] == 0
        name = side + '_velocity'
        np.testing.assert_array_equal(getattr(result, name)[mask], data[name][mask])
        change = getattr(result, name).astype(float) - data[name]
        momentum = np.divide(change, inverse, out=np.zeros_like(change), where=inverse > 0)
        transfers.append(momentum - getattr(result, side + '_reaction'))
    mask = data['body_inv_mass'] == 0
    np.testing.assert_array_equal(result.omega[mask], data['omega'][mask])
    terms = np.concatenate(transfers, axis=1)
    reference = np.stack([np.vstack([row[name + '_impulse'] for name in ('body', 'fem', 'cable')])
                          for row in expected])
    balance = abs(terms.sum(axis=1)) / (16 * np.finfo(dtype).eps * (1 + abs(reference).sum(axis=1)))
    assert balance.max() <= 1


@pytest.mark.parametrize('reason', ['outside', 'missing', 'disabled', 'invalid_cell', 'fixed'])
def test_no_response(dtype, reason):
    data = scene(dtype, 7, 1)
    if reason in ('outside', 'missing'):
        data['owner'][:] = -1 if reason == 'outside' else 2
        data['weights'][:] = 0
    elif reason == 'disabled':
        data['active'] = False
    elif reason == 'invalid_cell':
        data['tet_valid'] = [False, True]
    else:
        for side in ('body', 'fem', 'cable'):
            data[side + '_inv_mass'][:] = 0
    result = run(**data)
    assert result.no_response.all() and not result.failed.any()
    np.testing.assert_array_equal(result.valid, reason in ('disabled', 'fixed'))
    if not result.valid.any():
        np.testing.assert_array_equal(result.anchors[:, :, 1], 0)
        np.testing.assert_array_equal(result.anchor_velocity[:, :, 1], 0)
    for name in ('body_velocity', 'omega', 'cable_velocity', 'fem_velocity'):
        np.testing.assert_array_equal(getattr(result, name), data[name])
    for name, value in result._asdict().items():
        if name.endswith(('impulse', 'reaction')):
            np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('weights', [[.25, .25, .25, .125], [-.25, .5, .5, .25], [0, 0, np.nan, 1]])
def test_reject_wrong_weights(dtype, weights):
    data = scene(dtype)
    data['weights'][1] = weights
    with pytest.raises(ValueError, match='barycentric'):
        run(**data)


def test_mixed_masks(dtype):
    data = scene(dtype, 3)
    data['active'] = np.array([[True, False, True], [True, True, True], [False, False, False]])
    data['tet_valid'] = np.array([[True, False], [False, True], [True, True]])
    result = run(**data)
    np.testing.assert_array_equal(result.valid, data['tet_valid'][:, [0, 0, 1]])
    enabled = np.array([[True, False, False], [False, False, True], [False, False, False]])
    np.testing.assert_array_equal(result.no_response, np.repeat(~enabled[..., None], 2, axis=2))
    np.testing.assert_array_equal(result.impulse[~enabled], 0)
    assert np.all(np.linalg.norm(result.impulse[enabled], axis=-1) > 0)


def test_empty(dtype):
    data = scene(dtype, 7, 0)
    result = run(**data)
    assert result.impulse.shape == (7, 0, 3, 3)
    np.testing.assert_array_equal(result.fem_velocity, data['fem_velocity'])


def test_fixed_pair_keeps_other_row(dtype):
    data = scene(dtype, 1, 1)
    data['body_inv_mass'][:] = 0
    data['cable_inv_mass'][:] = 0
    data['compliance'][:] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.no_response, [[[False, True]]])
    np.testing.assert_array_equal(result.impulse[:, :, 2], 0)
    assert np.linalg.norm(result.fem_impulse) > 0
    np.testing.assert_array_equal(result.body_reaction, -result.body_impulse)


def test_dependent_hard_rows_are_local(dtype):
    data = scene(dtype, 3, 1)
    data['local_anchor'][:] = 0
    data['fem_inv_mass'][1] = 0
    data['cable_inv_mass'][1] = 0
    data['compliance'][:] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.failed, [False, True, False])
    np.testing.assert_array_equal(result.no_response[:, 0], [[False, False], [True, True], [False, False]])
    np.testing.assert_array_equal(result.impulse[1], 0)
    np.testing.assert_array_equal(result.body_velocity[1], data['body_velocity'][1])
    assert np.all(np.linalg.norm(result.impulse[[0, 2]], axis=-1) > 0)


def test_uniform_translation(dtype):
    data = scene(dtype, 7)
    data['beta'] = 0
    data['omega'][:] = 0
    for side in ('body', 'fem', 'cable'):
        data[side + '_velocity'][:] = [1, -.5, .25]
    result = run(**data)
    assert not result.no_response.any()
    np.testing.assert_array_equal(result.impulse, 0)
    for side in ('body', 'fem', 'cable'):
        name = side + '_velocity'
        np.testing.assert_array_equal(getattr(result, name), data[name])


CASES = ('interior', 'boundary', 'eccentric', 'shared', 'fixed', 'inactive', 'invalid', 'replace', 'batch', 'singular',
         'outside', 'translation')


def _scene(case):
    nenv = 129 if case in ('batch', 'singular') else (1 if case == 'interior' else 7)
    links = 3 if case in ('shared', 'batch') else (2 if case in ('fixed', 'inactive', 'invalid', 'singular') else 1)
    rng = np.random.default_rng(139 + CASES.index(case))

    def vectors(*shape):
        return rng.uniform(-.5, .5, shape).astype(np.float32)

    quat = vectors(nenv, 2, 4)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    data = dict(
        xpos=vectors(nenv, 2, 3), xquat=quat, body_velocity=vectors(nenv, 2, 3), omega=vectors(nenv, 2, 3),
        body_inv_mass=np.tile([.5, .75], (nenv, 1)).astype(np.float32),
        inv_inertia=np.tile(np.array([[1, .1, -.2], [.1, .75, 0], [-.2, 0, .625]], np.float32), (nenv, 2, 1, 1)),
        body_id=np.array([1, 1, 0])[:links], local_anchor=vectors(links, 3),
        fem_position=vectors(nenv, 6, 3), fem_velocity=vectors(nenv, 6, 3),
        fem_inv_mass=np.tile([.5, 1, .75, 1.5, 2, 1], (nenv, 1)).astype(np.float32),
        tets=np.array([[2, 0, 3, 1], [4, 2, 1, 5]]), owner=np.array([0, 1, 0])[:links],
        weights=np.array([[.125, .25, .25, .375], [.25, .125, .5, .125], [0, 0, .5, .5]], np.float32)[:links],
        cable_position=vectors(nenv, 3, 3), cable_velocity=vectors(nenv, 3, 3),
        cable_inv_mass=np.tile([1.25, .5, .75], (nenv, 1)).astype(np.float32), cable_node=np.array([2, 0, 2])[:links],
        dt=np.linspace(.23, .41, nenv, dtype=np.float32), compliance=np.full((nenv, links), .09375, np.float32),
        beta=.125, active=np.ones((nenv, links), bool), tet_valid=np.ones((nenv, 2), bool),
    )
    if case == 'boundary':
        data['weights'][0] = [0, .25, .75, 0]
    elif case == 'eccentric':
        data['local_anchor'][0] = [1, -.5, .75]
        data['compliance'][:] = 0
    elif case == 'fixed':
        data['body_inv_mass'][::2] = 0
        data['fem_inv_mass'][:, [0, 2]] = 0
        data['fem_inv_mass'][0] = 0
        data['cable_inv_mass'][2:, 2] = 0
    elif case == 'inactive':
        data['active'][::2, 0] = False
        data['tet_valid'][1::2, 1] = False
        data['active'][-1] = False
    elif case == 'invalid':
        data['owner'][0] = -1
        data['weights'][0] = np.nan
        data['tet_valid'][::2, 1] = False
    elif case == 'outside':
        data['owner'][0] = len(data['tets'])
    elif case == 'translation':
        for prefix in ('body', 'fem', 'cable'):
            data[prefix + '_velocity'][:] = [1, -.5, .25]
        data['omega'][:] = 0
        data['beta'] = 0
    elif case == 'batch':
        data['active'][::5, 1] = False
        data['tet_valid'][::7, 0] = False
        data['body_inv_mass'][::11, 1] = 0
        data['fem_inv_mass'][::3, 3] = 0
        data['cable_inv_mass'][::4, 2] = 0
    elif case == 'singular':
        data['owner'][:] = 0
        data['weights'][1] = data['weights'][0]
        data['local_anchor'][:] = 0
        data['cable_node'][:] = 2
        data['compliance'][42] = 0
    return data


def _check(actual, expected, data):
    from neuron_sim.coupling.deformable.rigid_fem_cable_joint import kernel as joint

    assert joint.BINDING.writes == expected._fields
    worst = (0., '')
    for name, output, reference in zip(expected._fields, actual, expected, strict=True):
        assert output.shape == reference.shape
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(output, reference, err_msg=name)
            continue
        assert output.dtype == reference.dtype == np.float32
        assert np.isfinite(output).all(), name
        ref = reference.astype(np.float64)
        error = abs(output - ref) / ((1 + abs(ref)) * (16 * np.finfo(np.float32).eps))
        worst = max(worst, (float(error.max()), name))
        assert error.max() <= 1, (name, error.max(), np.unravel_index(error.argmax(), error.shape))
    quiet = expected.no_response.all(axis=(1, 2))
    for name in ('body_velocity', 'omega', 'fem_velocity', 'cable_velocity'):
        prefix = 'body' if name == 'omega' else name.split('_')[0]
        mask = (data[prefix + '_inv_mass'] == 0) | quiet[:, None]
        np.testing.assert_array_equal(getattr(actual, name)[mask].view(np.uint32), data[name][mask].view(np.uint32))
    np.testing.assert_array_equal(actual.impulse[:, :, 1:][expected.no_response], 0)
    np.testing.assert_array_equal(actual.impulse[expected.no_response.all(axis=2)], 0)
    for name in expected._fields[8:16]:
        np.testing.assert_array_equal(getattr(actual, name)[quiet], 0)


@pytest.fixture(scope='module')
def programs():
    return {}


def _launch(programs, spec, kernel, args, folder):
    from nki import _config

    if spec not in programs:
        tools = compiled.namespace()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        programs[spec] = folder
        return outputs
    folder = programs[spec]
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    for name, value in zip(kernel.reads, args, strict=True):
        np.save(work / f'{name}.npy', value)
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
    for path in paths:
        path.unlink()
    subprocess.run([compiler / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
                    '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                    f'--act-root-json={compiler}/pwp/pwp_bin_trainium/act_info.json'], cwd=work, check=True)
    return tuple(np.load(path) for path in paths)


def _compiled(programs, spec, kernel, frame, folder):
    from neuron_sim.coupling.deformable.rigid_fem_cable_joint import kernel as joint

    pieces = [_launch(programs, spec, kernel, args, folder) for args in kernel.batches(frame)]
    result = []
    for name, batches in zip(kernel.writes, zip(*pieces, strict=True), strict=True):
        field = getattr(frame, name)
        value = np.concatenate(batches)[:frame.nenv].reshape(field.shape)
        assert value.dtype == (np.int32 if field.dtype == np.bool_ else np.float32)
        result.append(value)
    return joint.JointResult(*result)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_joint(level, case, tmp_path, programs):
    from neuron_sim.coupling.deformable.rigid_fem_cable_joint import kernel as joint
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    data = _scene(case)
    spec, frame = joint.bind(**data)
    kernel = joint.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    for launch in range(3 if case == 'replace' else 1):
        if launch == 1:
            data['owner'][0] = 1
        if launch == 2:
            data['weights'][0] = [0, 0, 1, 0]
            data['tets'][1] = [1, 2, 4, 5]
            data['xpos'][:, 1] += .25
        if launch:
            current, frame = joint.bind(**data)
            assert current == spec
        expected = numpy_ref.run(**data)
        if level == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate(frame)
            actual = joint.JointResult(*(getattr(result, name) for name in kernel.writes))
        else:
            actual = _compiled(programs, spec, kernel, frame, tmp_path)
        _check(actual, expected, data)
        if case in ('replace', 'boundary'):
            support = data['tets'][data['owner'][0], data['weights'][0] > 0]
            observed = np.any(actual.fem_impulse != 0, axis=-1)
            np.testing.assert_array_equal(observed, np.tile(np.isin(np.arange(6), support), (frame.nenv, 1)))
        if case == 'eccentric':
            assert np.all(np.linalg.norm(actual.angular_impulse[:, 1], axis=1) > 0)
        if case in ('outside', 'translation'):
            np.testing.assert_array_equal(actual.impulse, 0)
            np.testing.assert_array_equal(actual.no_response, case == 'outside')
        if case == 'singular':
            np.testing.assert_array_equal(np.flatnonzero(actual.failed), [42])
        if case == 'fixed':
            for name in ('body_reaction', 'angular_reaction', 'fem_reaction', 'cable_reaction'):
                assert np.any(getattr(actual, name))
