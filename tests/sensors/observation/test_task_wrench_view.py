"""Independent point-velocity and virtual-work checks for batch loads.

Exercise the task-load ABI in NKI and in compiled trn2 instruction simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.task_wrench_view.reference import task_wrench_view
from tests.support import compiled as compiled_support


def _scalar(jacp, jacr, origin, speed, point, wrench, rotation):
    def rotate(vector):
        return [sum(component * value for component, value in zip(row, vector, strict=True)) for row in rotation]

    if rotation is None:
        dx, dy, dz = point - origin
        fx, fy, fz, mx, my, mz = wrench
    else:
        dx, dy, dz = rotate(point)
        fx, fy, fz = rotate(wrench[:3])
        mx, my, mz = rotate(wrench[3:])
    world = [fx, fy, fz, mx + dy*fz - dz*fy, my + dz*fx - dx*fz, mz + dx*fy - dy*fx]
    qfrc = []
    vx = vy = vz = wx = wy = wz = 0.0
    for linear, angular, rate in zip(jacp, jacr, speed, strict=True):
        ax, ay, az = angular
        ux, uy, uz = linear
        ux += ay*dz - az*dy
        uy += az*dx - ax*dz
        uz += ax*dy - ay*dx
        qfrc.append(ux*fx + uy*fy + uz*fz + ax*mx + ay*my + az*mz)
        vx += rate*ux
        vy += rate*uy
        vz += rate*uz
        wx += rate*ax
        wy += rate*ay
        wz += rate*az
    return world, qfrc, vx*fx + vy*fy + vz*fz + wx*mx + wy*my + wz*mz


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_scalar_virtual_work(dtype, nenv):
    rng = np.random.default_rng(490)

    def samples(*tail):
        shape = (nenv, *tail)
        if dtype == np.float64:
            return rng.integers(-15, 16, shape) / 16
        return rng.uniform(-1, 1, shape).astype(dtype)

    jacp, jacr = samples(3, 5, 3), samples(3, 5, 3)
    xpos, qvel = samples(3, 3), samples(5)
    ids = rng.integers(0, 3, (nenv, 4))
    ids[0] = [2, 0, 1, 2]
    local = rng.integers(0, 2, ids.shape).astype(bool)
    local[0] = [True, False, True, False]
    point, wrench = samples(4, 3), samples(4, 6)
    xmat = np.tile(np.eye(3, dtype=dtype), (nenv, 3, 1, 1))
    xmat[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    xmat[:, 2] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    if dtype == np.float32:
        xmat[:, 0] = [[0.6, 0, -0.8], [0, 1, 0], [0.8, 0, 0.6]]
    selected = list(range(nenv - 1, -1, -1))
    if nenv > 1:
        selected.remove(1)
        qvel[1] = np.nan
    for array in (jacp, jacr, xpos, qvel, ids, point, wrench, xmat, local):
        array.flags.writeable = False
    actual = task_wrench_view(jacp, jacr, xpos, qvel, ids, point, wrench, local=local, xmat=xmat, env_ids=selected)
    valid = np.zeros_like(ids, dtype=bool)
    valid[selected] = True
    np.testing.assert_array_equal(actual.valid, valid, strict=True)
    world = np.zeros((nenv, 4, 6))
    branch = np.zeros((nenv, 4, 5))
    power = np.zeros((nenv, 4))
    total = np.zeros((nenv, 5))
    generalized = np.zeros(nenv)
    for env in selected:
        for slot, task in enumerate(ids[env]):
            inputs = (jacp[env, task], jacr[env, task], xpos[env, task], qvel[env], point[env, slot], wrench[env, slot])
            rotation = xmat[env, task].astype(float) if local[env, slot] else None
            world[env, slot], branch[env, slot], power[env, slot] = _scalar(
                *(value.astype(float) for value in inputs), rotation
            )
            total[env] += branch[env, slot]
        generalized[env] = sum(total[env, dof] * float(qvel[env, dof]) for dof in range(5))

    def check(value, reference, scale=None):
        assert value.dtype == dtype and value.shape == reference.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(value, reference)
            return 0
        bound = 16 * np.finfo(np.float32).eps * (1 + (abs(reference) if scale is None else scale))
        ratio = np.max(abs(value.astype(float) - reference) / bound)
        assert ratio <= 1
        return ratio

    task_sum = actual.task_power.sum(axis=1)
    check(actual.wrench_world, world)
    check(actual.task_qfrc, branch)
    check(actual.qfrc, total, abs(branch).sum(axis=1))
    check(actual.task_power, power)
    check(actual.generalized_power, generalized, abs(total * np.nan_to_num(qvel)).sum(axis=1))
    check(task_sum, generalized, abs(power).sum(axis=1))
    check(task_sum - actual.generalized_power, np.zeros(nenv), abs(power).sum(axis=1) + abs(generalized))
    for field in actual[1:]:
        assert field[~valid.any(axis=1)].tobytes() == bytes(field[~valid.any(axis=1)].nbytes)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("point", "load", "expected"), [
    ([0, 0, 0], [0, 0, 0, -2, 3, 5], [0, 0, 0, -2, 3, 5]),
    ([2, 0, 0], [0, 3, 0, 0, 0, -1], [0, 3, 0, 0, 0, 5]),
    ([0, 0, 0], [4, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]),
])
def test_point_load(dtype, point, load, expected):
    basis = np.eye(6, dtype=dtype)[None, None]
    result = task_wrench_view(basis[..., :3], basis[..., 3:], np.zeros((1, 1, 3)), np.zeros((1, 6), dtype),
                              [[0]], [[point]], [[load]])
    np.testing.assert_array_equal(result.qfrc, [expected])
    np.testing.assert_array_equal(result.task_power, [[0]])
    np.testing.assert_array_equal(result.generalized_power, [0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_shared_root_and_cancellation(dtype):
    jacp = np.zeros((1, 2, 3, 3), dtype)
    jacp[0, :, :, 0] = [[1, 2, 0], [1, 0, 3]]
    wrench = np.zeros((1, 3, 6), dtype)
    wrench[0, :, 0] = [5, -7, 2]
    result = task_wrench_view(jacp, np.zeros_like(jacp), np.zeros((1, 2, 3)), np.array([[1, -2, 3]], dtype),
                              [[1, 0, 1]], np.zeros((1, 3, 3)), wrench)
    np.testing.assert_array_equal(result.task_qfrc, [[[5, 0, 15], [-7, -14, 0], [2, 0, 6]]])
    np.testing.assert_array_equal(result.qfrc, [[0, -14, 21]])
    np.testing.assert_array_equal(result.task_power, [[50, 21, 20]])
    np.testing.assert_array_equal(result.generalized_power, [91])


@pytest.mark.parametrize("ids", [np.array([[-1, 0, 1]]), np.array([[2**64-1, 0, 1]], np.uint64)])
def test_invalid_slots_never_gather(ids):
    jacp = np.ones((1, 1, 1, 3))
    wrench = np.full((1, 3, 6), np.nan)
    wrench[0, 1] = [1, 2, 3, 0, 0, 0]
    result = task_wrench_view(jacp, jacp, np.zeros((1, 1, 3)), np.ones((1, 1)), ids, np.zeros((1, 3, 3)), wrench,
                              local=[[True, False, True]])
    np.testing.assert_array_equal(result.valid, [[False, True, False]])
    np.testing.assert_array_equal(result.task_qfrc, [[[0], [6], [0]]])
    np.testing.assert_array_equal(result.task_power, [[0, 6, 0]])
    np.testing.assert_array_equal(result.wrench_world[~result.valid], np.zeros((2, 6)))
    np.testing.assert_array_equal(result.qfrc, [[6]])


@pytest.mark.parametrize(("nenv", "ntask", "nslot", "env_ids"), [(0, 2, 1, None), (2, 0, 1, None),
                                                               (2, 1, 0, None), (2, 1, 3, [])])
def test_empty_selection(nenv, ntask, nslot, env_ids):
    jacp = np.ones((nenv, ntask, 2, 3))
    result = task_wrench_view(jacp, jacp, np.ones((nenv, ntask, 3)), np.ones((nenv, 2)),
                              np.zeros((nenv, nslot), int), np.ones((nenv, nslot, 3)), np.ones((nenv, nslot, 6)),
                              env_ids=env_ids)
    assert result.task_qfrc.shape == (nenv, nslot, 2)
    assert result.qfrc.shape == (nenv, 2)
    for field in result:
        assert not field.any()


@pytest.mark.parametrize(("options", "error"), [
    ({"env_ids": [0, 0]}, ValueError), ({"env_ids": [-1]}, IndexError), ({"env_ids": [1]}, IndexError),
    ({"env_ids": [0.0]}, TypeError), ({"task_ids": [[False]]}, ValueError), ({"task_ids": [[0.5]]}, ValueError),
    ({"local": True}, ValueError), ({"jacr": np.zeros((1, 1, 3, 2))}, ValueError),
])
def test_bad_request(options, error):
    inputs = dict(jacp=np.ones((1, 1, 2, 3)), jacr=np.ones((1, 1, 2, 3)), xpos=np.zeros((1, 1, 3)),
                  qvel=np.ones((1, 2)), task_ids=[[0]], point=np.zeros((1, 1, 3)), wrench=np.ones((1, 1, 6)))
    with pytest.raises(error):
        task_wrench_view(**(inputs | options))


def _inputs(name):
    if name in ("couple", "offset", "reverse"):
        basis = np.eye(6, dtype=np.float32)[None, None]
        load = [0, 0, 0, -2, 3, 5] if name == "couple" else [0, 3, 0, 0, 0, -1]
        return dict(jacp=basis[..., :3], jacr=basis[..., 3:], xpos=[[[1, 2, 3]]],
                    qvel=np.array([[0, 0, 0, 0, 0, -2 if name == "reverse" else 2]], np.float32),
                    task_ids=[[0]], point=[[[3, 2, 3]]], wrench=[[load]])
    if name == "shared":
        jacp = np.zeros((1, 2, 3, 3), np.float32)
        jacp[0, :, :, 0] = [[1, 2, 0], [1, 0, 3]]
        loads = np.zeros((1, 3, 6), np.float32)
        loads[0, :, 0] = [5, -7, 2]
        return dict(jacp=jacp, jacr=np.zeros_like(jacp), xpos=np.zeros((1, 2, 3)),
                    qvel=np.array([[1, -2, 3]], np.float32), task_ids=[[1, 0, 1]],
                    point=np.zeros((1, 3, 3)), wrench=loads)
    nenv = 129 if name == "tail" else 7
    rng = np.random.default_rng(149)

    def samples(*shape):
        return rng.uniform(-1, 1, (nenv, *shape)).astype(np.float32)

    ids = rng.integers(0, 3, (nenv, 4), dtype=np.int32)
    local = rng.integers(0, 2, ids.shape).astype(bool)
    rotation = np.tile(np.eye(3, dtype=np.float32), (nenv, 3, 1, 1))
    rotation[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rotation[:, 2] = [[.6, 0, -.8], [0, 1, 0], [.8, 0, .6]]
    values = dict(jacp=samples(3, 5, 3), jacr=samples(3, 5, 3), xpos=samples(3, 3), qvel=samples(5),
                  task_ids=ids, local=local, point=samples(4, 3), wrench=samples(4, 6), xmat=rotation)
    if name == "invalid":
        ids[:, :2] = [-1, 3]
        ids[0] = -1
        values["task_ids"] = ids.astype(np.int64)
        values["task_ids"][2, 0] = 2**32
        values["qvel"][:2] = np.nan
        values["point"][:, :2] = np.inf
        values["wrench"][:, :2] = np.nan
        values["env_ids"] = [6, 4, 2, 0, 5]
    if name == "empty":
        values["env_ids"] = []
        values["jacr"][:] = np.nan
    return values


def _compiled(program, data, directory):
    from neuron_sim.sensors.observation.task_wrench_view import kernel

    compiler = compiled_support.fresh()
    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = directory / str(index)
        folder.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[0].dtype == np.int32
        assert np.isin(outputs[0], [0, 1]).all()
        batches.append(outputs)
    results = []
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        tail = getattr(data, name).shape[1:]
        value = np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
        results.append(value.astype(bool) if name == "valid" else value)
    return kernel.TaskWrenchView(*results)


def _compare(actual, expected, qvel):
    from neuron_sim.sensors.observation.task_wrench_view import kernel

    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    active = expected.valid.any(axis=1)
    scales = {"qfrc": abs(expected.task_qfrc.astype(float)).sum(axis=1),
              "generalized_power": abs(expected.qfrc.astype(float) * np.where(active[:, None], qvel, 0)).sum(axis=1)}
    for name in kernel.BINDING.writes[1:]:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        inactive = ~active if name in scales else ~expected.valid
        assert value[inactive].tobytes() == bytes(value[inactive].nbytes)
        limit = 16 * np.finfo(np.float32).eps * (scales.get(name, abs(reference.astype(float))) + 1)
        ratio = abs(value.astype(float) - reference) / limit
        assert ratio.max() <= 1, name


@pytest.mark.parametrize("device", [pytest.param("nki", marks=pytest.mark.simulator),
                                    pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("name", ["couple", "offset", "reverse", "shared", "switch", "tail", "invalid", "empty"])
def test_task_loads(device, name, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.task_wrench_view import kernel
    from tests.support import kernel_contract_checks as _testing

    inputs = _inputs(name)
    program = kernel.build(ntask=np.shape(inputs["xpos"])[1], nslot=np.shape(inputs["task_ids"])[1],
                           nv=inputs["qvel"].shape[1])
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    for run in range(2 if name == "switch" else 1):
        if run:
            inputs["local"] = ~inputs["local"]
            inputs["task_ids"] = (inputs["task_ids"] + 1) % 3
            inputs["wrench"] *= -2
            inputs["xmat"] = inputs["xmat"].swapaxes(-1, -2)
        expected = task_wrench_view(**inputs)
        if device == "nki":
            with _testing.simulator_only():
                actual = program.simulate(kernel.bind(**inputs))
        else:
            actual = _compiled(program, kernel.bind(**inputs), tmp_path / str(run))
        _compare(actual, expected, inputs["qvel"])
        if name in ("offset", "reverse", "couple"):
            np.testing.assert_array_equal(actual.wrench_world[..., 5], [[5]])
            np.testing.assert_array_equal(actual.generalized_power, [-10 if name == "reverse" else 10])
        if name == "shared":
            np.testing.assert_array_equal(actual.qfrc, [[0, -14, 21]])
            np.testing.assert_array_equal(actual.task_power, [[50, 21, 20]])
            np.testing.assert_array_equal(actual.generalized_power, [91])
