"""Scalar spatial-Jacobian replay and analytic TGS impact cases.

The kernel cases cover shared-body contact histories, closed forms and simulator execution.
The compiled cases run the trn2 instruction simulation of the full fused contact program.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step
from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step as reference


def _scene(dtype, count=1, slots=1):
    shape = (count, 3)
    contacts = (count, slots)
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    mass = np.ones(shape, dtype)
    mass[:, 0] = 0
    return dict(xpos=np.zeros((*shape, 3), dtype), xquat=quat, linear=np.zeros((*shape, 3), dtype),
                angular=np.zeros((*shape, 3), dtype), inv_mass=mass,
                inv_inertia=mass[..., None, None] * np.eye(3, dtype=dtype),
                body=np.tile(np.array([[0, 1], [1, 2], [2, 0]])[:slots], (count, 1, 1)),
                anchor=np.zeros((*contacts, 2, 3), dtype), frame=np.tile(np.eye(3, dtype=dtype), (*contacts, 1, 1)),
                gap0=np.zeros(contacts, dtype), friction=np.full(contacts, 0.5, dtype),
                restitution=np.zeros(contacts, dtype), threshold=np.full(contacts, 0.125, dtype),
                valid=np.ones(contacts, bool), timestep=0.5, substeps=4, iterations=3)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _replay(data, env):
    steps = data['substeps']
    duration = data['timestep'] / steps
    pos, quat, linear, angular, mass, inertia, anchor, frame, gap0, friction, restitution, threshold = (
        data[name][env].astype(float) for name in ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia',
                                                  'anchor', 'frame', 'gap0', 'friction', 'restitution', 'threshold')
    )
    pairs = data['body'][env]
    slots = np.flatnonzero(data['valid'][env])
    velocity = np.column_stack((linear, angular)).ravel()
    weight = np.zeros((velocity.size, velocity.size))
    for index, value in enumerate(mass):
        start = 6 * index
        weight[start:start+3, start:start+3] = value * np.eye(3)
        weight[start+3:start+6, start+3:start+6] = inertia[index]
    contact_shape = (len(pairs), steps)
    arm = np.zeros((*contact_shape, 2, 3))
    gap, bounce, target = np.zeros((3, *contact_shape))
    impulse = np.zeros((*contact_shape, 3))
    state = []
    decided = set()
    initial = {}
    for step in range(steps):
        operators = {}
        for slot in slots:
            jac = np.zeros((3, velocity.size))
            offset = np.zeros(3)
            for side, index in enumerate(pairs[slot]):
                sign = 2 * side - 1
                lever = _rotation(quat[index]) @ anchor[slot, side]
                arm[slot, step, side] = lever
                offset += sign * (pos[index] + lever)
                start = 6 * index
                jac[:, start:start+3] = sign * frame[slot]
                jac[:, start+3:start+6] = sign * np.cross(lever, frame[slot])
            initial.setdefault(slot, offset)
            distance = gap0[slot] + frame[slot, 0] @ (offset - initial[slot])
            gap[slot, step] = distance
            response = jac @ weight @ jac.T
            operators[slot] = jac, response
            speed = jac[0] @ velocity
            goal = -distance / duration
            if slot not in decided and response[0, 0] > 0 and speed < 0 and speed <= goal:
                decided.add(slot)
                if -speed > threshold[slot] and restitution[slot] > 0:
                    bounce[slot, step] = -speed * restitution[slot]
                    goal = max(goal, bounce[slot, step])
            target[slot, step] = goal
        for _ in range(data['iterations']):
            for slot, (jac, response) in operators.items():
                if not response[0, 0]:
                    continue
                total = impulse[slot, step]
                residual = target[slot, step] - jac[0] @ velocity
                change = max(-total[0], residual / response[0, 0])
                velocity += weight @ jac[0] * change
                total[0] += change
                trial = total[1:] - np.linalg.solve(response[1:, 1:], jac[1:] @ velocity)
                radius = friction[slot] * total[0]
                length = np.linalg.norm(trial)
                if length > radius:
                    trial *= radius / length
                velocity += weight @ jac[1:].T @ (trial - total[1:])
                total[1:] = trial
        linear, angular = np.split(velocity.reshape(-1, 6), 2, axis=1)
        pos += duration * linear
        for index, spin in enumerate(angular):
            local = _rotation(quat[index]).T @ spin
            mujoco.mju_quatIntegrate(quat[index], local, duration)
        state.append((pos.copy(), quat.copy(), linear.copy(), angular.copy()))
    return arm, gap, bounce, target, impulse, *(np.stack(values, axis=1) for values in zip(*state, strict=True))


def _check(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = tgs_contact_step(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    dtype = data['xpos'].dtype
    expected = [_replay(data, env) for env in range(len(data['xpos']))]
    for name, actual, values in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        reference = np.stack(values)
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratio = np.abs(actual - reference) / bound
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    fixed = data['inv_mass'] == 0
    for name in ('linear', 'angular', 'xpos', 'xquat'):
        actual = getattr(result, name)[fixed]
        np.testing.assert_array_equal(actual, np.broadcast_to(data[name][fixed, None], actual.shape))
    for field in result[:5]:
        np.testing.assert_array_equal(field[~data['valid']], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('friction,expected', [(0, [2, 0, 0]), (1.25, [2, -1.5, -2]), (3, [2, -3, -4])],
                         ids=['free', 'slide', 'stick'])
def test_disk(dtype, friction, expected):
    data = _scene(dtype)
    data['linear'][0, 1] = [-2, 3, 4]
    data['friction'][:] = friction
    result = _check(data)
    np.testing.assert_array_equal(result.impulse[0, 0, 0], expected)
    np.testing.assert_array_equal(result.impulse[:, :, 1:], 0)
    np.testing.assert_array_equal(result.linear[0, 1, -1], np.add([-2, 3, 4], expected))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('distance,speed,impulses', [(0.375, -2, [0, 3, 0, 0]), (0, 1, [0]*4),
                                                     (-0.25, -1, [3, 0, 0, 0]), (0, -0.0625, [0.0625, 0, 0, 0])])
def test_normal(dtype, distance, speed, impulses):
    data = _scene(dtype)
    data['gap0'][:] = distance
    data['linear'][0, 1, 0] = speed
    data['restitution'][:] = 0.5
    result = _check(data)
    np.testing.assert_array_equal(result.impulse[0, 0, :, 0], impulses)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_reapproach(dtype):
    data = _scene(dtype, slots=2)
    data['linear'][0, :, 0] = [0, -1, -3]
    data['gap0'][0, 1] = 0.5
    data['restitution'][0, 0] = 0.5
    data['iterations'] = 1
    result = _check(data)
    np.testing.assert_array_equal(result.bounce[0, 0], [0.5, 0, 0, 0])
    assert result.gap[0, 0, 1] > 0 and result.linear[0, 1, 1, 0] < 0
    assert result.impulse[0, 0, 2, 0] > 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('sweeps', [1, 4])
def test_reference_eccentric(dtype, sweeps):
    data = _scene(dtype)
    data['iterations'] = sweeps
    data['body'][0, 0] = [1, 0]
    data['anchor'][0, 0, 0] = [0.5, 0.75, -0.25]
    data['linear'][0, 1] = [1, -0.5, 0.25]
    data['restitution'][:] = 0.25
    result = _check(data)
    assert np.all(result.impulse[0, 0, 0] != 0)
    assert np.any(result.angular[0, 1, 0] != 0)
    assert not np.array_equal(result.arm[0, 0, 0], result.arm[0, 0, -1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count,slots,steps,sweeps', [(1, 0, 2, 1), (1, 3, 5, 4), (7, 2, 1, 2), (129, 3, 4, 3)])
def test_shared_replay(dtype, count, slots, steps, sweeps):
    data = _scene(dtype, count, slots)
    data.update(substeps=steps, iterations=sweeps)
    rng = np.random.default_rng(42)
    for name in ('xpos', 'linear', 'angular', 'anchor'):
        field = data[name]
        field[:] = rng.uniform(-0.5, 0.5, field.shape)
    for name in ('linear', 'angular'):
        data[name][:, 0] = 0
    for name in ('xquat', 'frame'):
        field = data[name]
        quat = rng.normal(size=(count, field.shape[1], 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        for index in np.ndindex(quat.shape[:-1]):
            field[index] = quat[index] if name == 'xquat' else _rotation(quat[index])
    data['inv_mass'][:, 1:] = rng.uniform(0.75, 1.5, (count, 2))
    matrix = rng.uniform(-0.5, 0.5, (count, 2, 3, 3))
    data['inv_inertia'][:, 1:] = np.eye(3) + matrix @ matrix.swapaxes(-2, -1)
    data['gap0'][:] = rng.uniform(-0.05, 0.1, (count, slots))
    data['restitution'][:] = rng.uniform(0.1, 0.8, (count, slots))
    if count > 1:
        data['valid'][1::3, 0] = False
        data['body'][~data['valid']] = -1
        for name in ('anchor', 'frame', 'gap0', 'friction', 'restitution'):
            data[name][~data['valid']] = np.nan
    _check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_double_fixed(dtype):
    data = _scene(dtype)
    data['inv_mass'][:] = data['inv_inertia'][:] = 0
    data['gap0'][:] = -0.25
    result = _check(data)
    np.testing.assert_array_equal(result.impulse, 0)


CASES = [(1, 1, 2), (7, 2, 2), (129, 3, 1)]


def scene(count, steps, sweeps):
    data = _scene(np.float32, count, 2)
    data.update(timestep=steps / 8, substeps=steps, iterations=sweeps)
    eccentric = 0 if count == 1 else 2
    data["body"][eccentric] = [[1, 0], [2, 1]]
    data["anchor"][eccentric, 0, 0] = [.5, .75, -.25]
    data["anchor"][eccentric, 1, 1] = [-.25, .25, .25]
    data["linear"][eccentric, 1:] = [[1, -.5, .25], [2, .75, -.5]]
    data["restitution"][eccentric] = [.25, .5]
    if count == 1:
        return data
    data["linear"][:2, :, 0] = [0, -1, -3]
    data["gap0"][:2, 1] = .5
    data["restitution"][0, 0] = .5
    data["linear"][1, 1, 1:] = [.375, .5]
    data["friction"][1, 1] = 0
    data["linear"][3, :, 0] = [0, 1, 2]
    data["inv_mass"][4] = data["inv_inertia"][4] = 0
    data["gap0"][4] = -.25
    data["linear"][4, 2, 0] = -.5
    data["linear"][5, 1, 0] = -.125
    data["restitution"][5] = .75
    data["valid"][6] = False
    data["angular"][6, 1] = [.25, -.125, .375]
    rng = np.random.default_rng(130)
    for name in ("xpos", "linear", "angular", "anchor"):
        field = data[name][7:]
        field[:] = rng.uniform(-.4, .4, field.shape)
    for name in ("xquat", "frame"):
        field = data[name][7:]
        quat = rng.normal(size=(*field.shape[:2], 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        for index in np.ndindex(quat.shape[:2]):
            field[index] = quat[index] if name == "xquat" else _rotation(quat[index])
    data["inv_inertia"][7:, 1] = [[1, .25, 0], [.25, 1.5, -.125], [0, -.125, .75]]
    data["inv_mass"][7:, 2] = .75
    data["body"][7::2] = [[2, 1], [0, 2]]
    data["gap0"][7:] = rng.uniform(-.05, .1, (count - 7, 2))
    data["restitution"][7:] = rng.uniform(0, .75, (count - 7, 2))
    data["valid"][8::3, 1] = False
    invalid = ~data["valid"]
    data["body"][invalid] = -1
    for name in ("anchor", "frame", "gap0", "friction", "restitution", "threshold"):
        data[name][invalid] = np.nan
    return data


def scaled(actual, expected, name):
    expected = np.asarray(expected, np.float64)
    ratio = np.abs(actual - expected) / ((1 + np.abs(expected)) * (16 * np.finfo(np.float32).eps))
    maximum = ratio.max(initial=0.)
    assert maximum <= 1, (name, maximum, np.unravel_index(ratio.argmax(), ratio.shape))


def check(data, result):
    expected = reference(**data)
    for name, actual, target in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        scaled(actual, target, name)
    for field in result[:5]:
        np.testing.assert_array_equal(field[~data["valid"]], 0)
    fixed = (data["inv_mass"] == 0) & (data["inv_inertia"] == 0).all(axis=(-1, -2))
    for field in ("linear", "angular"):
        actual = getattr(result, field)[fixed]
        original = np.broadcast_to(data[field][fixed, None], actual.shape)
        np.testing.assert_array_equal(actual.view(np.uint32), original.view(np.uint32))
    assert np.all(result.impulse[..., 0] >= 0)


def reapproach(result):
    scaled(result.bounce[0, 0], [.5, 0, 0], "one shot")
    scaled(result.impulse[0, 0, :, 0], [1.5, 0, 1.5], "reapproach")
    assert result.gap[0, 0, 1] > 0 and result.linear[0, 1, 1, 0] < 0


def slide_to_stick(result):
    scaled(result.impulse[1, 0, 0], [1, -.3, -.4], "sliding")
    scaled(result.impulse[1, 0, 2], [2, -.075, -.1], "sticking")
    scaled(result.linear[1, 1, 2, 1:], [0, 0], "stopped")


@pytest.fixture(scope="module", params=CASES)
def simulated(request):
    from neuron_sim.solver.tgs.tgs_contact_step import kernel as solver
    from tests.support import kernel_contract_checks as _testing

    data = scene(*request.param)
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    with _testing.simulator_only():
        result = solver.tgs_contact_step(**data)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    return data, result


@pytest.mark.simulator
def test_all_stages(simulated):
    check(*simulated)


@pytest.mark.simulator
def test_scalar_replay(simulated):
    data, result = simulated
    for env in {0, len(data["valid"]) - 1}:
        for name, field, target in zip(result._fields, result, _replay(data, env), strict=True):
            scaled(field[env], target, name)


@pytest.mark.simulator
def test_kernel_eccentric(simulated):
    data, result = simulated
    index = 0 if len(result.arm) == 1 else 2
    assert np.any(result.angular[index, 1, 0] != 0)
    assert np.all(result.impulse[index, 0, 0] != 0)
    if data["substeps"] > 1:
        assert not np.array_equal(result.arm[index, 0, 0], result.arm[index, 0, 1])


@pytest.mark.simulator
def test_kernel_reapproach():
    from neuron_sim.solver.tgs.tgs_contact_step import kernel as solver

    reapproach(solver.tgs_contact_step(**scene(7, 3, 1)))


@pytest.mark.simulator
def test_slide_to_stick():
    from neuron_sim.solver.tgs.tgs_contact_step import kernel as solver

    slide_to_stick(solver.tgs_contact_step(**scene(7, 3, 1)))


@pytest.mark.simulator
@pytest.mark.parametrize("slots,group", [(0, 1), (1, 2), (3, 1)])
def test_capacity_and_broadcast(slots, group):
    from neuron_sim.solver.tgs.tgs_contact_step import kernel as solver

    data = _scene(np.float32, 7, slots)
    data.update(substeps=2, iterations=1, friction=.5, restitution=.25, threshold=.125)
    data["linear"][:, 1] = [-1, .25, .125]
    data["angular"][:, 2, 2] = .5
    check(data, solver.tgs_contact_step(**data, G=group))


@pytest.mark.simulator
@pytest.mark.parametrize("field,value", [("iterations", 0), ("substeps", True), ("timestep", np.inf)])
def test_budget(field, value):
    from neuron_sim.solver.tgs.tgs_contact_step import kernel as solver

    with pytest.raises(ValueError):
        solver.build(**{field: value})


@pytest.fixture(scope="module")
def compiler():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        patch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
        from tests.support import compiled

        yield compiled


@pytest.fixture(scope="module", params=CASES[::-1])
def compiled(request, compiler, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_contact_step.kernel import ContactTrace, build

    count, steps, sweeps = request.param
    data = scene(count, steps, sweeps)
    kernel = build(nbody=3, nslot=2, timestep=data["timestep"], substeps=steps, iterations=sweeps)
    assert kernel.instructions["DMA"] == 23 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    tails = ((2, 3), (), (), (), (3,), (3,), (4,), (3,), (3,))
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        rows = np.arange(128) + 128 * index
        rows[rows >= count] = 0
        for field, value in zip(kernel.reads, args, strict=True):
            expected = data[field][rows].reshape(value.shape)
            dtype = np.int32 if field in ("body", "valid") else np.float32
            np.testing.assert_array_equal(value, expected.astype(dtype), strict=True)
        folder = tmp_path_factory.mktemp("contact_step")
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = compiler.instruction_counts(folder)
        assert size > 0 and counts["COPY_PREDICATED"] > 0 and counts["TENSOR_TENSOR"] > 0
        first_batch = batches[0] if batches else outputs
        for field, output, tail, first in zip(kernel.writes, outputs, tails, first_batch, strict=True):
            width = steps * int(np.prod(tail))
            assert output.shape == (128, 1, 3 if field in data else 2, width)
            assert output.dtype == np.float32
            np.testing.assert_array_equal(output[rows == 0], np.broadcast_to(first[0], output[rows == 0].shape))
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    result = ContactTrace(*(np.concatenate(parts).reshape(-1, parts[0].shape[2], steps, *tail)[:count]
                            for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)))
    return data, result


@pytest.mark.compiled
def test_compiled_all_stages(compiled):
    check(*compiled)


@pytest.mark.compiled
def test_last_environment(compiled):
    data, result = compiled
    for name, actual, target in zip(result._fields, result, _replay(data, len(result.arm) - 1), strict=True):
        scaled(actual[-1], target, name)


@pytest.mark.compiled
def test_shared_eccentric(compiled):
    data, result = compiled
    index = 0 if len(result.arm) == 1 else 2
    assert np.all(result.impulse[index, :, 0, 0] > 0)
    assert np.any(result.angular[index, 1, 0] != 0)
    if data["substeps"] > 1:
        assert not np.array_equal(result.arm[index, 0, 0], result.arm[index, 0, 1])


@pytest.mark.compiled
def test_impact_decision(compiled):
    data, result = compiled
    if len(result.arm) == 1:
        scaled(result.bounce[0, :, 0], [.25, .5], "pre-sweep speeds")
    else:
        np.testing.assert_array_equal(result.bounce[5], 0)
        np.testing.assert_array_equal(result.impulse[3:5], 0)
        np.testing.assert_array_equal(result.linear[4, 2, :, 0], -.5)
        if data["substeps"] == 3:
            reapproach(result)


@pytest.mark.compiled
def test_friction(compiled):
    data, result = compiled
    if data["substeps"] == 3:
        slide_to_stick(result)
    else:
        index = 0 if len(result.arm) == 1 else 2
        total = result.impulse[index, :, 0]
        radius = data["friction"][index] * total[:, 0]
        assert np.all(np.linalg.norm(total[:, 1:], axis=1) <= radius + 16 * np.finfo(np.float32).eps * (1 + radius))


@pytest.mark.compiled
def test_neff(compiler):
    from neuron_sim.solver.tgs.tgs_contact_step.kernel import build

    kernel = build(nbody=3, nslot=2, timestep=.375, substeps=3, iterations=1)
    report = kernel.compile()
    assert Path(report["neff"]).stat().st_size > 0
    assert report["compiled_opcodes"]["COPY_PREDICATED"] > 0
