"""One fixed pair program, including replay of its allocated trn2 instructions."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.constraint.maximal.maximal_clearance import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_clearance.reference import run
from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _pair(dtype, count=1):
    shape = (count, 2)
    xpos = np.zeros(shape + (3,), dtype=dtype)
    xpos[:, 1, 0] = 1.5
    return dict(xpos=xpos, xquat=np.tile(np.array([1, 0, 0, 0], dtype=dtype), shape + (1,)),
                local_anchor=np.zeros_like(xpos), velocity=np.zeros_like(xpos), omega=np.zeros_like(xpos),
                inv_inertia=np.tile(np.eye(3, dtype=dtype), shape + (1, 1)),
                inv_mass=np.tile(np.array([.5, .25], dtype=dtype), (count, 1)),
                limits=np.tile(np.array([1, 2], dtype=dtype), (count, 1)), dt=np.full(count, .25, dtype=dtype),
                compliance=np.tile(np.array([.25, .5], dtype=dtype), (count, 1)),
                damping=np.tile(np.array([2, 1], dtype=dtype), (count, 1)), valid=np.ones(count, bool))


def _reference_compare(result, **expected):
    dtype = result.xpos.dtype
    peak = 0.
    for name, reference in expected.items():
        actual = getattr(result, name)
        reference = np.asarray(reference)
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(actual, reference, strict=True)
            continue
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, ratio.max())


@pytest.mark.parametrize('distance,speed,expected', [
    (.75, -.5, 2/5), (2.25, .5, -10/41),
    (.75, 1, 0), (2.25, -1, 0),
    (1, -1, 12/25), (2, 1, -12/41),
    (1, 1, 0), (2, -1, 0), (1.5, 8, 0), (1.5, -8, 0),
])
def test_axial_load(dtype, distance, speed, expected):
    data = _pair(dtype)
    data['xpos'][0, 1, 0] = distance
    data['velocity'][0, 1, 0] = speed
    result = run(**data)
    first, second = -.5 * expected, speed + .25 * expected
    _reference_compare(result, impulse=[expected], active=[[distance <= 1, distance >= 2]],
                       velocity=[[[first, 0, 0], [second, 0, 0]]],
                       xpos=[[[first / 4, 0, 0], [distance + second / 4, 0, 0]]],
                       force=[[[-4 * expected, 0, 0], [4 * expected, 0, 0]]], torque=np.zeros((1, 2, 3)))


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass,
               limits, dt, compliance, damping, valid):
    anchors = xpos.copy()
    inverse = np.zeros((12, 12))
    point_map = np.zeros((3, 12))
    for end, sign in enumerate((-1, 1)):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, xquat[end])
        offset = matrix.reshape(3, 3) @ local_anchor[end]
        anchors[end] += offset
        start = 6 * end
        inverse[start:start+3, start:start+3] = inv_mass[end] * np.eye(3)
        inverse[start+3:start+6, start+3:start+6] = inv_inertia[end]
        point_map[:, start:start+3] = sign * np.eye(3)
        point_map[:, start+3:start+6] = sign * np.cross(np.eye(3), offset).T
    delta = anchors[1] - anchors[0]
    distance = np.linalg.norm(delta)
    axis = delta / distance if distance else np.zeros(3)
    jac = axis @ point_map
    twist = np.column_stack((velocity, omega)).ravel()
    speed = jac @ twist
    response = jac @ inverse @ jac
    gap = np.array([distance - limits[0], limits[1] - distance])
    active = np.zeros(2, bool)
    impulse = 0.
    for side, sign in enumerate((1, -1)):
        if valid and response > 0 and gap[side] <= 0:
            active[side] = True
            if compliance[side]:
                stiffness = 1 / compliance[side]
                drag = damping[side] + dt * stiffness
                force = (-stiffness * gap[side] - drag * sign * speed) / (1 + dt * response * drag)
                impulse += sign * dt * max(force, 0.)
            else:
                impulse += sign * max(0., -gap[side] / dt - sign * speed) / response
    wrench = (jac * impulse / dt).reshape(2, 6)
    updated = (twist + inverse @ jac * impulse).reshape(2, 6)
    for end in range(2):
        if inv_mass[end] or inv_inertia[end].any():
            xpos[end] += dt * updated[end, :3]
            local = np.empty(3)
            mujoco.mju_rotVecQuat(local, updated[end, 3:], xquat[end] * [1, -1, -1, -1])
            mujoco.mju_quatIntegrate(xquat[end], local, dt)
    return dict(anchors=anchors, axis=axis, distance=distance, speed=speed, gap=gap, active=active,
                effective_mass=1 / response if active.any() else 0., no_response=not active.any(),
                impulse=impulse, force=wrench[:, :3], torque=wrench[:, 3:], velocity=updated[:, :3],
                omega=updated[:, 3:], xpos=xpos, xquat=xquat)


def _check(data):
    before = {name: value.copy() for name, value in data.items()}
    refs = [_reference(**{name: value[env].astype(float) for name, value in data.items()})
            for env in range(len(data['xpos']))]
    with np.errstate(all='raise'):
        result = run(**data)
    assert result.xpos.dtype == data['xpos'].dtype
    _reference_compare(result, **{name: np.stack([ref[name] for ref in refs]) for name in result._fields})
    for name, value in before.items():
        assert data[name].tobytes() == value.tobytes()
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(2, 3))
    unloaded = np.array([ref['impulse'] == 0 for ref in refs])
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        mask = fixed if name.startswith('x') else fixed | unloaded[:, None]
        assert getattr(result, name)[mask].tobytes() == data[name][mask].tobytes()
    for value in (result.impulse, result.force, result.torque):
        assert value[unloaded].tobytes() == np.zeros_like(value[unloaded]).tobytes()
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_eccentric_pair(dtype, count):
    data = _pair(dtype, count)
    rng = np.random.default_rng(501)
    quat = rng.normal(size=(count, 2, 4))
    data['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    for name in ('velocity', 'omega', 'local_anchor'):
        data[name][:] = rng.uniform(-.25, .25, data[name].shape)
    data['inv_mass'][:] = rng.uniform(.2, 1., (count, 2))
    factor = rng.normal(scale=.3, size=(count, 2, 3, 3))
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + .3 * np.eye(3)
    data['dt'][:] = rng.uniform(.05, .15, count)
    data['limits'][::3] = [2.5, 3]
    data['limits'][1::3] = [.25, .5]
    data['limits'][2::3] = [.5, 2.5]
    data['valid'][6::11] = False
    result = _check(data)
    assert result.impulse[0] > 0
    if count > 1:
        assert result.impulse[1] < 0


@pytest.mark.parametrize('fixed', [0, 1])
def test_support_wrench(dtype, fixed):
    data = _pair(dtype)
    data['inv_mass'][:, fixed] = data['inv_inertia'][:, fixed] = 0
    data['local_anchor'][:, :, 1] = .5
    data['xpos'][0, 1, 0] = 2.5
    data['omega'][0, fixed, 2] = .25
    result = _check(data)
    assert result.torque[0, fixed, 2] != 0
    np.testing.assert_array_equal(result.force[:, 0], -result.force[:, 1])


def test_release_and_switch(dtype):
    data = _pair(dtype)
    data['xpos'][0, 1, 0] = .75
    data['compliance'][:] = 0
    for distance, impulse in [(.75, 4/3), (1, 0), (1.25, 0), (1.5, 0), (1.75, 0)]:
        result = _check(data)
        _reference_compare(result, distance=[distance], impulse=[impulse])
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            data[name] = getattr(result, name)
    separation = data['xpos'][0, 1, 0] - data['xpos'][0, 0, 0]
    result = _check(data)
    if separation < 2:
        _reference_compare(result, distance=[2], impulse=[0])
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            data[name] = getattr(result, name)
        _reference_compare(_check(data), distance=[2.25], impulse=[-8/3])
    else:
        _reference_compare(result, distance=[2], impulse=[-4/3])


def test_zero_width(dtype):
    data = _pair(dtype, 3)
    data['velocity'][:, 1, 0] = [-1, 0, 1]
    data.update(limits=[1.5, 1.5], dt=.25, compliance=[.25, .5], damping=[2, 1], valid=True,
                local_anchor=np.zeros((2, 3), dtype=dtype))
    _reference_compare(run(**data), impulse=[12/25, 0, -12/41], active=np.ones((3, 2), bool))


def test_common_rigid_motion(dtype):
    data = _pair(dtype)
    data['local_anchor'][0] = [[0, .5, 0], [0, -.5, 0]]
    data['limits'][:] = [2, 3]
    data['omega'][:] = [.25, .5, 1]
    data['velocity'][:] = np.cross(data['omega'], data['xpos']) + [1, 2, 3]
    result = _check(data)
    _reference_compare(result, speed=[0.])
    assert result.impulse[0] > 0


def test_degenerate_batch(dtype):
    data = _pair(dtype, 5)
    data['xpos'][:, 1, 0] = [0, .5, 3, .5, 3]
    data['inv_mass'][1:4] = 0
    data['inv_inertia'][1] = 0
    data['local_anchor'][3, :, 1] = .5
    data['valid'][4] = False
    data['velocity'][:, 0, 0] = -.125
    result = _check(data)
    assert result.no_response.tolist() == [True, True, True, False, True]
    assert result.omega[3, 0, 2] > 0


LIMIT = 16 * np.finfo(np.float32).eps
STATE = ('xpos', 'xquat', 'velocity', 'omega')


def _kernel_compare(actual, expected, data):
    assert actual._fields == expected._fields
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-1, -2))
    unloaded = expected.impulse == 0
    boundary = np.count_nonzero(np.abs(expected.gap) < LIMIT)
    assert boundary <= .01 * expected.gap.size
    peak = (0., '', 0)
    for name, value, target in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == np.bool_:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert target.dtype == np.float32 and np.isfinite(value).all() and np.isfinite(target).all()
        if name in STATE:
            preserve = fixed if name.startswith('x') else fixed | unloaded[:, None]
            assert value[preserve].tobytes() == data[name][preserve].tobytes()
        if name in ('effective_mass', 'impulse', 'force', 'torque'):
            mask = expected.no_response if name == 'effective_mass' else unloaded
            assert value[mask].tobytes() == target[mask].tobytes()
        reference = target.astype(np.float64)
        ratio = np.abs(value - reference) / ((1 + np.abs(reference)) * LIMIT)
        env = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
        peak = max(peak, (float(ratio.max()), name, env))
        assert ratio.max() <= 1, (peak, value[env], target[env])


def _unpack(data, batches):
    from neuron_sim.constraint.maximal.maximal_clearance import kernel as device

    fields = []
    for name, outputs in zip(numpy_ref.ClearanceResult._fields, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(outputs)
        assert physical.shape[:2] == (128 * len(batches), 1)
        if host.dtype == np.bool_:
            assert physical.dtype == np.int32 and np.isin(physical, [0, 1]).all()
        else:
            assert physical.dtype == np.float32
        fields.append(physical[:data.nenv].reshape(host.shape).astype(host.dtype, copy=False))
    return device.ClearanceResult(*fields)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_clearance import kernel as device
    from neuron_sim.runtime import conv as _conv

    kernel = device.build()
    folder = tmp_path_factory.mktemp('clearance')
    compiler = compiled_support.namespace()
    initial = _pair(np.float32, 7)
    initial['limits'][::2] = [.25, .75]
    data = device._data(**initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    stats = resources(folder)
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions'] == kernel.instructions
    _kernel_compare(_unpack(data, [first]), numpy_ref.run(**initial), initial)
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(frame):
        data = device._data(**frame)
        batches = []
        for inputs in kernel.batches(data):
            for name, port in zip(kernel.reads, inputs, strict=True):
                np.save(work / f'{name}.npy', port)
            for path in paths:
                path.unlink()
            launch = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60)
            assert (launch.stdout + launch.stderr).count('bir_sim_0 finished') == 1
            batches.append(tuple(np.load(path) for path in paths))
        assert len(batches) == (data.nenv + 127) // 128
        return _unpack(data, batches)

    return replay


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def execute(request):
    if request.param == 'trn2':
        return request.getfixturevalue('compiled')
    model = loader.put_model(testing.model('pendula'))

    def simulate(frame):
        import nki

        from neuron_sim.constraint.maximal.maximal_clearance import kernel as device
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        data = device._data(**frame)
        with _testing.simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as sim:
            result, info = _conv.run_segment(model, data, 'maximal_clearance')
        assert info['executed'] == 'simulator' and sim.call_count == (data.nenv + 127) // 128
        assert info['kernel_module'] == ops.label('maximal_clearance', 'kernel')
        return device.ClearanceResult(*(getattr(result, name) for name in device.BINDING.writes))

    return simulate


def _eccentric(count):
    frame = _pair(np.float32, count)
    rng = np.random.default_rng(150)
    quat = rng.normal(size=frame['xquat'].shape)
    frame['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    for name in ('local_anchor', 'velocity', 'omega'):
        frame[name][:] = rng.uniform(-.25, .25, frame[name].shape)
    factor = rng.normal(scale=.3, size=frame['inv_inertia'].shape)
    frame['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + .3 * np.eye(3)
    frame['inv_mass'][:] = rng.uniform(.2, 1., (count, 2))
    frame['dt'][:] = rng.uniform(.05, .15, count)
    frame['limits'][::3] = [2.5, 3]
    frame['limits'][1::3] = [.25, .5]
    frame['limits'][2::3] = [.5, 2.5]
    frame['valid'][6::11] = False
    return frame


@pytest.mark.simulator
def test_nki_public_batch():
    from neuron_sim.constraint.maximal.maximal_clearance import kernel as device
    from tests.support import kernel_contract_checks as _testing

    frame = _pair(np.float32, 7)
    frame.update(local_anchor=np.array([[0, .25, 0], [0, -.125, 0]], np.float32),
                 dt=.125, limits=[.25, 1.], valid=True, compliance=[0., .25], damping=1.)
    before = {name: np.asarray(value).copy() for name, value in frame.items()}
    with _testing.simulator_only():
        actual = device.run(**frame)
    _kernel_compare(actual, numpy_ref.run(**frame), frame)
    for name, original in before.items():
        np.testing.assert_array_equal(frame[name], original)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129, 2048])
def test_eccentric(execute, count):
    frame = _eccentric(count)
    expected = _check(frame) if count <= 129 else numpy_ref.run(**frame)
    actual = execute(frame)
    _kernel_compare(actual, expected, frame)
    assert actual.impulse[0] > 0
    if count > 1:
        assert actual.impulse[1] < 0 and actual.no_response[2]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fixed', [0, 1])
def test_support(execute, fixed):
    frame = _eccentric(7)
    frame['inv_mass'][:, fixed] = frame['inv_inertia'][:, fixed] = 0
    actual = execute(frame)
    _kernel_compare(actual, _check(frame), frame)
    assert actual.torque[0, fixed].any()
    np.testing.assert_array_equal(actual.force[:, 0], -actual.force[:, 1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['rigid', 'unload', 'degenerate', 'zero_width', 'rotation_only'])
def test_stops(execute, case):
    frame = _pair(np.float32, 129)
    frame['xpos'][::2, 1, 0] = .75
    frame['xpos'][1::2, 1, 0] = 2.5
    if case == 'rigid':
        frame['compliance'][:] = 0
    elif case == 'unload':
        frame['velocity'][::2, 1, 0] = 4
        frame['velocity'][1::2, 1, 0] = -4
    elif case == 'degenerate':
        frame['xpos'][::3] = 0
        frame['inv_inertia'][1::3] = frame['inv_mass'][1::3] = 0
        frame['valid'][2::3] = False
        frame['velocity'][:, 0, 1] = -.25
    elif case == 'zero_width':
        frame['limits'][:] = [1.5, 1.5]
        frame['xpos'][-1, 1, 0] = 1.5
        frame['velocity'][-1, 1, 0] = 1
    else:
        frame['local_anchor'][:, :, 1] = .5
        frame['inv_mass'][:] = 0
    actual = execute(frame)
    _kernel_compare(actual, _check(frame), frame)
    if case == 'unload':
        assert actual.active.any(axis=1).all() and not actual.impulse.any()
    if case == 'zero_width':
        assert actual.active[-1].all() and actual.impulse[-1] < 0
    if case == 'rigid':
        assert actual.impulse[0] == np.float32(4 / 3) and actual.impulse[1] == np.float32(-8 / 3)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('dynamic', [False, True])
def test_feedback(execute, dynamic):
    frame = _pair(np.float32, 7 if dynamic else 384)
    if not dynamic:
        frame['velocity'][7:, 1, 0] = np.linspace(.03, .5, 377)
    frame['xpos'][:, 1, 0] = .75
    frame['inv_mass'][:] = .5
    frame['compliance'][:] = .0625
    frame['damping'][:] = 0
    frame['limits'][:] = [.9375, 1.25]
    reference = {name: array.copy() for name, array in frame.items()}
    signs = []
    for step in range(8):
        if dynamic:
            for inputs in (frame, reference):
                inputs['limits'][:] = ([1.25, 2], [.25, 2], [.125, .5], [.25, 2])[step % 4]
                inputs['local_anchor'][:, 0, 1] = .125 + step / 64
                inputs['local_anchor'][:, 1, 2] = -.125
        expected = numpy_ref.run(**reference)
        actual = execute(frame)
        _kernel_compare(actual, expected, frame)
        signs.append(np.sign(actual.impulse[0]))
        for name in STATE:
            frame[name] = getattr(actual, name)
            reference[name] = getattr(expected, name)
    if dynamic:
        assert signs == [1, 0, -1, 0] * 2
        assert actual.omega.any() and (actual.xquat[..., 1:] != 0).any()
    else:
        assert signs == [1, 0, 0, 0, 0, 0, -1, -1]
