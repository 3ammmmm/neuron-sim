"""Analytic point masses and independent spatial kinetic-energy checks.

Exercise identical installation sequences in NKI and compiler-side simulation.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.io.randomization.payload_randomization.reference import payload_randomization
from tests.support import compiled as compiled_helper


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)], scope='module')
def launch(request):
    if request.param == 'nki':
        return None
    compiler = compiled_helper.fresh()

    def compiled(kernel, *args):
        with TemporaryDirectory() as folder:
            path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            counts = compiler.instruction_counts(folder)
            assert counts['TENSOR_TENSOR'] > 0 and counts['COPY_PREDICATED'] > 0
            assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
            return outputs

    return compiled


def scene(count=7, capacity=3):
    rng = np.random.default_rng(168 + count)
    shape = (count, 3, capacity)
    base = dict(body_mass=np.array([1, 2, 0], np.float32),
                body_ipos=rng.uniform(-.5, .5, (3, 3)).astype(np.float32),
                body_inertia=np.array([np.diag([1, 2, 2]), [[3, 1, 0], [1, 4, 0], [0, 0, 5]],
                                       np.zeros((3, 3))], np.float32))
    frame, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    frame[..., 0] *= np.linalg.det(frame)[..., None]
    points = rng.uniform(-.5, .5, (*shape, 4, 3))
    covariance = points.swapaxes(-1, -2) @ points
    inertia = np.trace(covariance, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - covariance
    snapshot = dict(payload_mass=rng.uniform(.2, 2., shape).astype(np.float32),
                    mount_pos=rng.uniform(-1, 1, (*shape, 3)).astype(np.float32), mount_mat=frame.astype(np.float32),
                    payload_ipos=rng.uniform(-.5, .5, (*shape, 3)).astype(np.float32),
                    payload_inertia=inertia.astype(np.float32), installed=np.ones(shape, bool),
                    selected=np.ones(count, bool))
    return base, snapshot


def assert_float32(name, value, expected):
    ref = np.asarray(expected, np.float64)
    assert value.shape == ref.shape and value.dtype == np.float32
    ratio = np.abs(value - ref) / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref)))
    assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


def check(launch, base, snapshot, current=None, kernel=None, group=1):
    import nki

    from neuron_sim.io.randomization.payload_randomization import kernel as device
    from neuron_sim.runtime.conv import CAPACITY, Kernel

    if kernel is None:
        kernel = device.build(dict(**base, capacity=snapshot['installed'].shape[2]), G=group)
    assert isinstance(kernel, Kernel) and 0 < kernel.sbuf_peak <= CAPACITY
    expected, rejected = payload_randomization(**base, **snapshot, current=current)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulator:
        actual, bad = device.run(kernel, **snapshot, current=current, launch=launch)
    batch = 128 * kernel.G
    assert simulator.call_count == ((len(bad) + batch - 1) // batch if launch is None else 0)
    assert all(call.args[0] is kernel.function for call in simulator.call_args_list)
    assert bad.dtype == bool and actual.keys() == expected.keys()
    np.testing.assert_array_equal(bad, rejected)
    keep = bad | ~snapshot['selected']
    for name, value in actual.items():
        assert_float32(name, value, expected[name])
        fixed = keep[:, None] | ~snapshot['installed'].any(axis=2)
        np.testing.assert_array_equal(value[fixed].view(np.uint32), expected[name][fixed].view(np.uint32))
    return actual, bad


@pytest.mark.parametrize(('count', 'group'), [(1, 1), (7, 2), (129, 1)])
def test_nonaxial_multiple_targets(launch, count, group):
    base, snapshot = scene(count)
    snapshot['installed'][1::3, 1] = False
    snapshot['selected'][2::5] = False
    result, bad = check(launch, base, snapshot, group=group)
    assert not bad.any()
    tensor = result['body_inertia']
    np.testing.assert_array_equal(tensor, tensor.swapaxes(-1, -2))
    assert np.any(tensor[:, 0, 0, 1] != 0)


def test_parallel_axis(launch):
    base, snapshot = scene(1, 2)
    base['body_ipos'][0] = 0
    base['body_inertia'][0] = 0
    snapshot['installed'][:, 1:] = False
    snapshot['payload_inertia'][:] = 0
    snapshot['payload_ipos'][:] = 0
    snapshot['mount_mat'][:] = np.eye(3)
    snapshot['payload_mass'][0, 0] = [2, 1]
    snapshot['mount_pos'][0, 0] = [[2, -2, 0], [-2, 2, 0]]
    result, bad = check(launch, base, snapshot)
    assert not bad.any()
    assert_float32('body_ipos', result['body_ipos'][0, 0], [.5, -.5, 0])
    assert_float32('body_inertia', result['body_inertia'][0, 0], [[11, 11, 0], [11, 11, 0], [0, 0, 22]])


@pytest.mark.simulator
def test_kernel_reinstall_replace_unload(launch):
    from neuron_sim.io.randomization.payload_randomization import kernel as device

    base, snapshot = scene()
    kernel = device.build(dict(**base, capacity=3))
    first, bad = check(launch, base, snapshot, kernel=kernel)
    assert not bad.any()
    current, _ = check(launch, base, snapshot, first, kernel)
    for name in first:
        assert current[name].tobytes() == first[name].tobytes()
    for slot in (1, 2):
        snapshot['selected'][:] = True
        snapshot['selected'][slot] = False
        snapshot['installed'][:, :, slot] = False
        snapshot['mount_pos'] *= -.75
        snapshot['payload_mass'] *= 1.5
        current, _ = check(launch, base, snapshot, current, kernel)
    snapshot['selected'][:] = True
    snapshot['installed'][:] = False
    for name in device.SLOTS[:-1]:
        snapshot[name][:] = np.nan
    restored, bad = check(launch, base, snapshot, current, kernel)
    assert not bad.any()
    for name, value in restored.items():
        assert value.tobytes() == np.broadcast_to(base[name], value.shape).tobytes()


@pytest.mark.parametrize('prior', [False, True])
def test_kernel_atomic_rejection(launch, prior):
    base, snapshot = scene(17)
    current = {name: np.full((17, *table.shape), -7., np.float32) for name, table in base.items()} if prior else None
    snapshot['payload_mass'][:3, 1, 2] = [-1, 0, np.nan]
    snapshot['mount_mat'][3, 1, 2] = np.diag([-1, 1, 1])
    snapshot['mount_mat'][4, 1, 2] *= 2
    snapshot['payload_inertia'][5, 1, 2] = np.diag([1, 1, 3])
    snapshot['payload_inertia'][6, 1, 2, 0, 1] += .1
    snapshot['payload_inertia'][7, 1, 2] = [[1, .75, 0], [.75, 1, 0], [0, 0, 1]]
    snapshot['payload_inertia'][8, 1, 2] = np.nan
    snapshot['mount_pos'][9, 1, 2] = np.inf
    snapshot['mount_pos'][10, 1, 2] = np.finfo(np.float32).max
    snapshot['payload_ipos'][11:14, 1, 2] = np.nan
    snapshot['installed'][12, 1, 2] = False
    snapshot['selected'][13] = False
    _, bad = check(launch, base, snapshot, current)
    np.testing.assert_array_equal(bad, np.arange(17) < 12)


def test_empty_slots(launch):
    base, snapshot = scene(7, 0)
    _, bad = check(launch, base, snapshot)
    assert not bad.any()


def test_first_install(launch):
    base, snapshot = scene(7, 1)
    snapshot['mount_mat'][:, 2, 0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    snapshot['mount_pos'][:, 2, 0] = [3, 1, -3]
    snapshot['payload_ipos'][:, 2, 0] = [1, 2, 3]
    snapshot['payload_mass'][:, 2, 0] = 2
    snapshot['payload_inertia'][:, 2, 0] = [[3, 1, 0], [1, 4, 0], [0, 0, 5]]
    result, bad = check(launch, base, snapshot)
    assert not bad.any()
    assert_float32('body_ipos', result['body_ipos'][0, 2], [1, 2, 0])
    assert_float32('body_inertia', result['body_inertia'][0, 2], [[4, -1, 0], [-1, 3, 0], [0, 0, 5]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=7, capacity=3):
    rng = np.random.default_rng(680 + count)
    shape = (count, 3, capacity)

    def vectors(prefix):
        return rng.uniform(-0.5, 0.5, (*prefix, 3)).astype(dtype)

    def tensors(prefix):
        cloud = vectors((*prefix, 5))
        second = cloud.swapaxes(-1, -2) @ cloud
        return np.trace(second, axis1=-2, axis2=-1)[..., None, None] * np.eye(3, dtype=dtype) - second

    rotation, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    rotation[..., 2] *= np.linalg.det(rotation)[..., None]
    return dict(body_mass=np.array([1, 2, 0.5], dtype=dtype), body_ipos=vectors((3,)), body_inertia=tensors((3,)),
                payload_mass=rng.uniform(0.1, 2, shape).astype(dtype), mount_pos=vectors(shape),
                mount_mat=rotation.astype(dtype), payload_ipos=vectors(shape), payload_inertia=tensors(shape),
                installed=rng.random(shape) > 0.25, selected=np.ones(count, dtype=bool))


def _spatial(mass, position, central):
    velocity = np.eye(6)
    velocity[3:, :3] = np.cross(np.eye(3), position).T
    metric = np.eye(6) * mass
    metric[:3, :3] = central
    return velocity.T @ metric @ velocity


def _reference(args):
    data = {name: value.astype(np.float64) for name, value in args.items()}
    expected = {name: np.broadcast_to(data[name], (len(args['selected']), *data[name].shape)).copy()
                for name in ('body_mass', 'body_ipos', 'body_inertia')}
    for row, body in np.ndindex(args['installed'].shape[:2]):
        if not args['selected'][row] or not args['installed'][row, body].any():
            continue
        spatial = _spatial(data['body_mass'][body], data['body_ipos'][body], data['body_inertia'][body])
        for slot in np.flatnonzero(args['installed'][row, body]):
            index = (row, body, slot)
            rotation = data['mount_mat'][index]
            position = data['mount_pos'][index] + data['payload_ipos'][index] @ rotation.T
            central = rotation @ data['payload_inertia'][index] @ rotation.T
            spatial += _spatial(data['payload_mass'][index], position, central)
        total = spatial[3, 3]
        center = spatial[[2, 0, 1], [4, 5, 3]] / total
        shift = np.eye(6)
        shift[3:, :3] = np.cross(np.eye(3), -center).T
        expected['body_mass'][row, body] = total
        expected['body_ipos'][row, body] = center
        expected['body_inertia'][row, body] = (shift.T @ spatial @ shift)[:3, :3]
    return expected


def _compare(actual, expected, dtype):
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        value = actual[name]
        assert value.dtype == dtype and value.shape == reference.shape
        error = np.abs(value.astype(np.float64) - reference)
        ratio = np.max(error / (16 * np.finfo(dtype).eps * (np.abs(reference) + 1)), initial=0)
        assert ratio <= 1, (name, ratio)
    tensor = actual['body_inertia']
    np.testing.assert_array_equal(tensor, tensor.swapaxes(-1, -2))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_spatial_sum_and_permutation(dtype, count):
    args = _case(dtype, count)
    args['installed'][0] = True
    args['selected'][1::4] = False
    expected = _reference(args)
    for value in args.values():
        value.flags.writeable = False
    for order in ([0, 1, 2], [2, 0, 1]):
        permuted = {name: value[:, :, order] if name.startswith(('mount_', 'payload_')) or name == 'installed'
                    else value for name, value in args.items()}
        result, bad = payload_randomization(**permuted)
        assert bad.dtype == bool and bad.shape == (count,) and not bad.any()
        _compare(result, expected, dtype)


def test_opposite_point_masses(dtype):
    args = _case(dtype, 1, 2)
    args['installed'][:] = False
    args['installed'][0, 0] = True
    args['body_ipos'][0] = 0
    args['body_inertia'][0] = 0
    args['payload_inertia'][:] = 0
    args['mount_mat'][:] = np.eye(3)
    args['payload_ipos'][:] = 0
    args['payload_mass'][0, 0] = [2, 1]
    args['mount_pos'][0, 0] = [[2, -2, 0], [-2, 2, 0]]
    result, bad = payload_randomization(**args)
    assert not bad.any() and result['body_mass'][0, 0] == 4
    np.testing.assert_array_equal(result['body_ipos'][0, 0], [0.5, -0.5, 0])
    np.testing.assert_array_equal(result['body_inertia'][0, 0], [[11, 11, 0], [11, 11, 0], [0, 0, 22]])


def test_reinstall_replace_unload(dtype):
    args = _case(dtype)
    args['installed'][:] = True
    first, bad = payload_randomization(**args)
    assert not bad.any()
    _compare(first, _reference(args), dtype)
    for value in first.values():
        value.flags.writeable = False
    repeated, bad = payload_randomization(**args, current=first)
    assert not bad.any()
    for name in first:
        assert repeated[name].tobytes() == first[name].tobytes()
    args['selected'][::2] = False
    args['installed'][:, :, 0] = False
    args['installed'][:, 1] = False
    args['payload_mass'][:, :, 1] *= 3
    args['mount_pos'][:, :, 1] *= -1
    replaced, bad = payload_randomization(**args, current=first)
    assert not bad.any()
    expected = _reference(args)
    for name in first:
        assert replaced[name][::2].tobytes() == first[name][::2].tobytes()
        expected[name][::2] = first[name][::2]
    _compare(replaced, expected, dtype)
    args['selected'][:] = True
    args['installed'][:] = False
    args['payload_mass'][:] = np.nan
    restored, bad = payload_randomization(**args, current=replaced)
    assert not bad.any()
    for name, value in restored.items():
        assert value.tobytes() == np.broadcast_to(args[name], value.shape).tobytes()


@pytest.mark.parametrize('count,capacity', [(0, 3), (7, 0)])
def test_empty_axes(dtype, count, capacity):
    args = _case(dtype, count, capacity)
    result, bad = payload_randomization(**args)
    assert bad.shape == (count,) and not bad.any()
    for name, value in result.items():
        np.testing.assert_array_equal(value, np.broadcast_to(args[name], (count, *args[name].shape)))


def test_first_install_and_rollback(dtype):
    args = _case(dtype, 2, 1)
    args['body_mass'][0] = 0
    args['body_inertia'][0] = 0
    args['installed'][:] = True
    args['mount_mat'][:, 0, 0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    args['payload_ipos'][:, 0, 0] = [1, 2, 3]
    args['mount_pos'][:, 0, 0] = [3, 1, -3]
    args['payload_mass'][:, 0, 0] = 2
    args['payload_inertia'][:, 0, 0] = [[3, 1, 0], [1, 4, 0], [0, 0, 5]]
    args['payload_mass'][1, 2, 0] = -1
    result, bad = payload_randomization(**args)
    np.testing.assert_array_equal(bad, [False, True])
    assert result['body_mass'][0, 0] == 2
    np.testing.assert_array_equal(result['body_ipos'][0, 0], [1, 2, 0])
    np.testing.assert_array_equal(result['body_inertia'][0, 0], [[4, -1, 0], [-1, 3, 0], [0, 0, 5]])
    for name, value in result.items():
        assert value[1].tobytes() == args[name].tobytes()


@pytest.mark.parametrize('field,invalid', [
    ('payload_mass', -1), ('payload_mass', 0), ('payload_mass', np.nan), ('mount_pos', np.inf),
    ('payload_ipos', np.nan), ('mount_mat', np.diag([-1, 1, 1])), ('mount_mat', np.eye(3) * 2),
    ('payload_inertia', np.diag([1, 1, 3])), ('payload_inertia', np.triu(np.ones((3, 3)))),
    ('payload_inertia', np.nan), ('mount_pos', 'overflow'),
])
def test_atomic_rejection(dtype, field, invalid):
    args = _case(dtype)
    args['installed'][:] = True
    current, bad = payload_randomization(**args)
    assert not bad.any()
    args['payload_mass'] *= 2
    args['selected'][1] = False
    args['installed'][2, 1, 2] = False
    args[field][:4, 1, 2] = np.finfo(dtype).max if isinstance(invalid, str) else invalid
    result, bad = payload_randomization(**args, current=current)
    np.testing.assert_array_equal(bad, [True, False, False, True, False, False, False])
    retain = bad | ~args['selected']
    args['selected'][bad] = False
    expected = _reference(args)
    for name in current:
        assert result[name][retain].tobytes() == current[name][retain].tobytes()
        expected[name][retain] = current[name][retain]
    _compare(result, expected, dtype)


@pytest.mark.parametrize('field', ['body_mass', 'body_ipos', 'body_inertia', 'installed', 'mount_mat', 'payload_mass'])
def test_invalid_contract(dtype, field):
    args = _case(dtype)
    if field.startswith('body_'):
        args[field][0] = np.nan
    elif field == 'mount_mat':
        args[field] = args[field][..., 0]
    else:
        args[field] = args[field].astype(np.int32)
    with pytest.raises(ValueError):
        payload_randomization(**args)


ENGINE_BODIES = """
<mujoco><worldbody>
  <body name="box" pos="0 0 .5"><freejoint/><geom type="box" size=".1 .2 .3" mass="1"/></body>
  <body name="arm" pos="1 0 .5"><joint type="hinge" axis="0 1 0"/>
    <inertial mass="2" pos=".1 0 .2" quat="1 .2 .1 0" diaginertia=".01 .02 .03"/></body>
</worldbody></mujoco>
"""


@pytest.mark.simulator
def test_build_from_engine_model(launch):
    import mujoco

    from neuron_sim.io.randomization.payload_randomization import kernel as device
    from neuron_sim.rigid.solver import model_overrides
    from neuron_sim.runtime import loader

    model = loader.put_model(mujoco.MjModel.from_xml_string(ENGINE_BODIES))
    kernel = device.build(model, capacity=3)
    assert device.build(model, capacity=3) is kernel
    assert kernel.capacity == 3
    tables = model_overrides(model, 1, np.float32)
    for name, table in zip(device.FIELDS, kernel.baseline, strict=True):
        assert table.tobytes() == np.ascontiguousarray(tables[name][0]).tobytes()
    base = {name: np.ascontiguousarray(tables[name][0]) for name in device.FIELDS}
    _, snapshot = scene()
    result, bad = check(launch, base, snapshot, kernel=kernel)
    assert not bad.any()


@pytest.mark.simulator
def test_build_refuses_missing_capacity():
    pytest.importorskip('nki')
    import mujoco

    from neuron_sim.io.randomization.payload_randomization import kernel as device
    from neuron_sim.runtime import loader

    base, _ = scene()
    model = loader.put_model(mujoco.MjModel.from_xml_string(ENGINE_BODIES))
    for source in (model, dict(base), dict(base, capacity=-1), dict(base, capacity=True)):
        with pytest.raises(ValueError, match='capacity'):
            device.build(source)
    with pytest.raises(ValueError, match='body_inertia'):
        device.build({name: base[name] for name in ('body_mass', 'body_ipos')}, capacity=1)
