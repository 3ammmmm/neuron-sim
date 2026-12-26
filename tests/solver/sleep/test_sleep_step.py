"""Independent graph traversal and closed-form sleep trajectories for the reference.

Then the same full physical batches through NKI and compiled trn2 simulation.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.solver.sleep.sleep_step import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_step import static as schema
from neuron_sim.solver.sleep.sleep_step.static import BINDING, FIELDS
from neuron_sim.types import make_data_class
from tests.support import compiled
from tests.support.chip_probe import resources

ReferenceBatch = make_data_class(spec.name for spec in schema.FIELDS)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def batch(dtype, nenv=1, nbody=5, nedge=0, nattachment=0):
    model = SimpleNamespace(nbody=nbody, nedge=nedge, nsupport=int(nattachment > 0), nattachment=nattachment,
                            dt=0.125, linear_threshold=0.5, angular_threshold=0.25, sleep_duration=0.34375)
    kinds = {'int': np.int32, 'bool': bool, 'real': dtype}
    fields = {spec.name: np.full((nenv, *field_shapes(spec, model)[0]), spec.zero, kinds[spec.kind])
              for spec in schema.FIELDS}
    data = ReferenceBatch(nenv, dtype, **fields)
    data.xquat[..., 0] = 1
    data.support_xquat[..., 0] = 1
    data.inv_mass.fill(0.5)
    data.inv_inertia[:] = np.eye(3) * 2
    data.qacc_warmstart.fill(17)
    return model, data


def test_binding(dtype):
    model, data = batch(dtype, 7, 4, 3, 2)
    assert sleep_step.BINDING is schema.BINDING
    reads, writes = map(set, (schema.BINDING.reads, schema.BINDING.writes))
    assert reads & writes == {'body_island', 'nisland', 'sleeping', 'quiet_time', 'xpos', 'xquat', 'qvel',
                              'qacc_warmstart', 'wake_request', 'xfrc_applied', 'reset', 'flags'}
    assert writes - reads == {'active', 'first_awake', 'wake', 'solver_seed'}
    assert reads | writes == {spec.name for spec in schema.FIELDS}
    assert data.edges.shape == (7, 3, 2) and data.local_anchor.shape == (7, 2, 2, 3)
    assert data.qvel.shape == (7, 4, 6) and data.quiet_time.dtype == dtype
    equal(data.body_island, -1)
    with pytest.raises(ValueError, match='valid'):
        sleep_step.run(model, data.replace(valid=data.valid[:, :1]))


def components(data, env):
    adjacent = {int(body): set() for body in np.flatnonzero(~data.fixed[env])}
    for left, right in data.edges[env, data.valid[env]]:
        if left in adjacent and right in adjacent:
            adjacent[left].add(right)
            adjacent[right].add(left)
    unseen = set(adjacent)
    while unseen:
        stack = [min(unseen)]
        group = []
        while stack:
            body = stack.pop()
            if body in unseen:
                unseen.remove(body)
                group.append(body)
                stack.extend(adjacent[body])
        yield group


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_graph(dtype, nenv):
    model, data = batch(dtype, nenv, 9, 10)
    rng = np.random.default_rng(905)
    data.edges[:] = rng.integers(9, size=data.edges.shape)
    data.valid[:] = rng.random(data.valid.shape) < 0.65
    data.valid[0] = True
    data.edges[~data.valid] = (-9, 100)
    data.body_island.fill(42)
    data.fixed[:] = rng.random(data.fixed.shape) < 0.15
    data.sleeping[:] = rng.random(data.sleeping.shape) < 0.4
    data.quiet_time[:] = rng.integers(3, size=data.quiet_time.shape) / 8
    data.wake_request[:] = rng.random(data.wake_request.shape) < 0.1
    data.qvel[..., 4] = rng.choice([0, 0.375], size=data.fixed.shape, p=[0.8, 0.2])
    data.xpos[..., 0] = np.arange(nenv)[:, None]
    data.qacc[..., 0] = np.arange(1, nenv + 1)[:, None]
    original = {name: getattr(data, name).copy() for name in schema.BINDING.reads}
    out = sleep_step.run(model, data)
    for name, previous in original.items():
        equal(getattr(data, name), previous)
    for env in range(nenv):
        groups = list(components(data, env))
        equal(out.nisland[env], len(groups))
        for label, group in enumerate(groups):
            index = env, group
            asleep = data.sleeping[index]
            wake = any(data.wake_request[index]) or (any(asleep) and not all(asleep))
            fast = any(not data.sleeping[env, body] and data.qvel[env, body, 4] > 0.25 for body in group)
            timer = min(model.sleep_duration, float(min(data.quiet_time[index])) + model.dt)
            if all(asleep):
                timer = model.sleep_duration
            if wake or fast:
                timer = 0
            moving = timer < model.sleep_duration
            equal(out.body_island[index], label)
            equal(out.wake[index], wake)
            equal(out.active[index], moving)
            equal(out.first_awake[index], asleep & moving)
            equal(out.sleeping[index], not moving)
            equal(out.quiet_time[index], timer)
            equal(out.solver_seed[index], 17 if moving and not wake else 0)
            equal(out.xpos[index][:, 0], env + moving * (env + 1) / 64)
    equal(out.body_island[data.fixed], -1)
    equal(out.active[data.fixed], False)
    for name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping'):
        equal(getattr(out, name)[data.fixed], getattr(data, name)[data.fixed])


def test_split_merge_and_repeat(dtype):
    model, data = batch(dtype, nedge=4)
    data.edges[:] = [(2, 1), (1, 0), (2, 3), (3, 4)]
    data.valid[:] = [True, True, False, True]
    data.quiet_time[:] = [0.25, 0.125, 0.25, 0, 0]
    data.sleeping[0, 3:] = True
    first = sleep_step.run(model, data)
    equal(first.body_island, [[0, 0, 0, 1, 1]])
    equal(first.quiet_time, [[0.25] * 3 + [model.sleep_duration] * 2])
    first.valid[:] = [False, True, True, True]
    second = sleep_step.run(model, first)
    equal(second.body_island, [[0, 0, 1, 1, 1]])
    equal(second.quiet_time, [[model.sleep_duration] * 2 + [0] * 3])
    equal(second.first_awake, [[False, False, False, True, True]])
    equal(second.wake, [[False, False, True, True, True]])
    for elapsed in (0.125, 0.25, model.sleep_duration, model.sleep_duration):
        second = sleep_step.run(model, second)
        equal(second.first_awake, False)
        equal(second.quiet_time[0, 2:], elapsed)
        equal(second.sleeping[0, 2:], elapsed == model.sleep_duration)


def test_wrench_first_frame(dtype):
    model, data = batch(dtype, nedge=2)
    data.edges[:] = [(1, 2), (0, 1)]
    data.valid.fill(True)
    data.sleeping.fill(True)
    data.qvel.fill(99)
    data.qacc[..., 0] = 2
    data.xfrc_applied[0, 2, 0] = 12
    data.xfrc_applied[0, 3, 5] = 4
    data.qacc[0, 4] = np.nan
    out = sleep_step.run(model, data)
    equal(out.first_awake, [[True] * 4 + [False]])
    equal(out.solver_seed, 0)
    equal(out.xfrc_applied, 0)
    equal(out.qacc_warmstart[0, :, 0], [2, 2, 8, 2, 17])
    equal(out.qvel[0, :, 0], [0.25, 0.25, 1, 0.25, 99])
    equal(out.xpos[0, :, 0], [1 / 32, 1 / 32, 1 / 8, 1 / 32, 0])
    equal(out.qvel[0, 3, 5], 1)
    expected = np.array([np.cos(1 / 16), 0, 0, np.sin(1 / 16)])
    error = np.max(abs(out.xquat[0, 3] - expected) / (abs(expected) + 1))
    assert error <= 16 * np.finfo(dtype).eps
    for name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
        equal(getattr(out, name)[0, 4], getattr(data, name)[0, 4])
    out.qacc.fill(0)
    again = sleep_step.run(model, out)
    equal(again.first_awake, False)
    equal(again.wake, False)
    equal(again.solver_seed[0, 2, 0], 8)
    equal(again.xpos[0, 2, 0], 0.25)
    equal(again.qvel[0, 3, 5], 1)


def test_support_anchor(dtype):
    model, data = batch(dtype, 3, nedge=1, nattachment=4)
    data.sleeping.fill(True)
    data.edges[:] = [(0, 1)]
    data.valid.fill(True)
    data.attachments[:, :3] = [(0, 0), (0, 2), (0, 0)]
    data.enabled[:, :3] = True
    data.local_anchor[:, 0, 0, 0] = 1
    data.support_xquat[0, 0, 1] = (0, 0, 0, 1)
    data.support_xpos[1, 0, 1, 1] = 0.125
    data.qacc[..., 2] = 8
    out = sleep_step.run(model, data)
    expected = np.array([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0] * 5], bool)
    equal(out.first_awake, expected)
    equal(out.xpos[..., 2], expected / 8)
    equal(out.body_island, [[0, 0, 1, 2, 3]] * 3)


def test_reset_and_bad_row(dtype):
    model, data = batch(dtype, 4)
    data.flags[2] = 1 << bit('BAD_STATE')
    data.reset[1] = True
    data.sleeping.fill(True)
    data.quiet_time.fill(0.25)
    data.qvel.fill(3)
    data.wake_request.fill(True)
    data.xfrc_applied[..., 1] = 16
    data.sleeping[3] = False
    data.qvel[3, 0, 0] = np.nan
    out = sleep_step.run(model, data)
    equal(out.flags, [0, 0, 1 << bit('BAD_STATE'), 1 << bit('BAD_STATE')])
    equal(out.first_awake[:, 0], [True, False, False, False])
    equal(out.xpos[:, 0, 1], [0.125, 0, 0, 0])
    equal(out.reset, False)
    equal(out.quiet_time[:, 0], [0, 0, 0.25, 0.25])
    equal(out.qvel[1], 3)
    equal(out.sleeping[1], False)
    equal(out.qacc_warmstart[1], 0)
    equal(out.wake_request[:2], False)
    equal(out.xfrc_applied[:2], 0)
    for name in ('xpos', 'qvel', 'sleeping', 'qacc_warmstart', 'body_island', 'wake_request', 'xfrc_applied'):
        equal(getattr(out, name)[2:], getattr(data, name)[2:])


def test_new_sleep_and_repeated_request(dtype):
    model, data = batch(dtype)
    data.quiet_time.fill(0.25)
    data.qvel[..., 0] = 0.125
    data.qvel[0, 2, :2] = 0.375
    data.wake_request[0, 0] = True
    data.qacc[..., 1] = 8
    out = sleep_step.run(model, data)
    equal(out.sleeping, [[False, True, False, True, True]])
    equal(out.xpos[0, 1], 0)
    equal(out.qvel[0, 1], 0)
    equal(out.qacc_warmstart[0, 1], 0)
    equal(out.qvel[0, 0, :2], [0.125, 1])
    equal(out.solver_seed[0, 0], 0)
    equal(out.first_awake, False)
    equal(out.wake_request, False)
    out.wake_request[0, 0] = True
    again = sleep_step.run(model, out)
    equal(again.qvel[0, 0, :2], [0.125, 2])
    equal(again.solver_seed[0, 0], 0)
    equal(again.first_awake, False)


def test_fixed_cut_and_zero_duration(dtype):
    model, data = batch(dtype, nedge=4)
    model.sleep_duration = 0
    data.edges[:] = [(3, 4), (1, 2), (2, 3), (0, 1)]
    data.valid.fill(True)
    data.fixed[0, 2] = True
    data.wake_request[0, 0] = True
    data.xfrc_applied[0, 2] = 4
    data.qacc[..., 0] = 8
    out = sleep_step.run(model, data)
    equal(out.body_island, [[0, 0, -1, 1, 1]])
    equal(out.wake, [[True, True, False, False, False]])
    equal(out.sleeping, [[False, False, False, True, True]])
    equal(out.xpos[0, :, 0], [0.125, 0.125, 0, 0, 0])
    equal(out.qacc_warmstart[0, 2], 17)


def test_empty_batch(dtype):
    model, data = batch(dtype, nenv=0)
    out = sleep_step.run(model, data)
    for name in schema.BINDING.writes:
        equal(getattr(out, name), getattr(data, name))


Batch = make_data_class(spec.name for spec in FIELDS)
BAD = 1 << bit('BAD_STATE')
BOUND = 16 * np.finfo(np.float32).eps


def _batch(count, bodies=5, edges=4, slots=3):
    model = SimpleNamespace(nbody=bodies, nedge=edges, nsupport=int(slots > 0), nattachment=slots,
                            dt=.125, linear_threshold=.5, angular_threshold=.25, sleep_duration=.34375)
    types = dict(bool=np.bool_, real=np.float32, int=np.int32)
    values = {spec.name: np.full((count, *field_shapes(spec, model)[0]), spec.zero, types[spec.kind])
              for spec in FIELDS}
    data = Batch(count, np.float32, **values)
    data.xquat[..., 0] = 1
    data.support_xquat[..., 0] = 1
    data.inv_mass.fill(.5)
    data.inv_inertia[:] = 2 * np.eye(3)
    data.qacc_warmstart.fill(17)
    data.body_island.fill(91)
    data.nisland.fill(92)
    data.flags.fill((1 << 29) | 4)
    return model, data


def _compare(actual, expected):
    worst = 0.
    for name in BINDING.writes:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if ref.dtype != np.float32 or name not in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
            equal(value, ref, err_msg=name)
            continue
        unchanged = ~expected.active
        equal(value[unchanged].view(np.uint32), ref[unchanged].view(np.uint32), err_msg=name)
        finite = np.isfinite(ref)
        equal(value[~finite], ref[~finite])
        error = abs(value[finite].astype(np.float64) - ref[finite]) / (abs(ref[finite].astype(np.float64)) + 1)
        ratio = error.max(initial=0.) / BOUND
        assert ratio <= 1, (name, ratio)
        worst = max(worst, ratio)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_step import kernel as sleep_step
    from tests.support import kernel_contract_checks as _testing

    def run(model, data, reference=None):
        expected = numpy_ref.run(model, data if reference is None else reference)
        original = {name: getattr(data, name).copy() for name in BINDING.reads}
        assert sleep_step.BINDING is BINDING
        kernel = sleep_step.build(model)
        assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.instructions['DMA'] == len(kernel.input_names) + len(kernel.writes)
        simulate = kernel.simulate_batch

        def launch(*args):
            if request.param == 'nki':
                outputs = simulate(*args)
            else:
                compile_trn2 = compiled.namespace()['compile_trn2']
                folder = tmp_path_factory.mktemp('sleep_step')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                stats = resources(folder)
                assert neff and stats['neff_bytes'] > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert stats['instructions']['DMA'] == kernel.instructions['DMA']
            for name, value in zip(kernel.writes, outputs, strict=True):
                dtype = getattr(data, name).dtype
                assert value.dtype == (np.float32 if dtype == np.float32 else np.int32)
                if dtype == np.bool_:
                    assert np.isin(value, (0, 1)).all(), name
            return outputs

        witness = _testing.simulator_only() if request.param == 'nki' else nullcontext()
        with witness, patch.object(kernel, 'simulate_batch', launch):
            actual = kernel.simulate(data)
        for name, value in original.items():
            equal(getattr(data, name), value)
        _compare(actual, expected)
        return actual, expected

    return run


@pytest.fixture(scope='module')
def mixed(execute):
    model, data = _batch(129)
    rng = np.random.default_rng(906)
    data.edges[:] = [(3, 4), (2, 3), (1, 2), (0, 1)]
    data.valid[:3] = True
    data.sleeping[:4] = True
    data.wake_request[0, 0] = True
    data.fixed[1, 2] = True
    data.wake_request[1, 0] = True
    data.sleeping[2, 3] = False
    data.sleeping[3:6] = True
    data.valid[3:6, 3] = True
    data.attachments[3:5] = [(0, 0), (0, 2), (0, 0)]
    data.enabled[3:5] = True
    data.local_anchor[3, 0, 0, 0] = 1
    data.support_xquat[3, 0, 1] = (0, 0, 0, 1)
    data.support_xpos[4, 0, 1, 1] = .125
    data.qvel[5] = 99
    data.qacc[5, :, 0] = 2
    data.xfrc_applied[5, 0, 0] = 12
    data.xfrc_applied[5, 3, 5] = 4
    data.qacc[5, 4] = np.nan
    data.quiet_time[6] = .25
    data.qvel[6, 0, :2] = .375
    data.qvel[6, 1, 5] = -.375
    data.qvel[6, 2, 0] = .125
    data.wake_request[7:10] = True
    data.xfrc_applied[7:10] = 1
    data.reset[7:9] = True
    data.sleeping[7:9] = True
    data.qvel[7:9] = 3
    data.flags[8] |= BAD
    data.qvel[9, 2, 0] = np.nan
    data.body_island[8:10] = (1 << 28) + 7
    data.valid[10] = True
    data.quiet_time[10] = [.25, .1875, .0625, .25, .125]
    data.attachments[11, 0] = (0, 3)
    data.enabled[11, 0] = True
    data.local_anchor[11, 0, 1, 0] = 4
    data.qvel[11, 3, 5] = .1875
    data.valid[12:128] = rng.random((116, 4)) < .6
    data.edges[12:128] = rng.integers(5, size=(116, 4, 2))
    data.edges[~data.valid] = (-8, 520)
    data.fixed[12:128] = rng.random((116, 5)) < .2
    data.sleeping[12:128] = rng.random((116, 5)) < .5
    data.wake_request[12:128] = rng.random((116, 5)) < .1
    data.qacc[12:128] = rng.normal(size=(116, 5, 6))
    data.quiet_time[12, 0] = -1
    data.fixed[12, 0] = False
    data.fixed[13] = True
    data.qvel[13] = np.inf
    data.quiet_time[13] = np.nan
    data.sleeping[128] = True
    data.valid[128] = True
    data.edges[128] = [(0, 1), (1, 2), (2, 3), (3, 4)]
    data.xfrc_applied[128, 4, 2] = -32
    return execute(model, data)[0]


@pytest.mark.parametrize(('row', 'mask'), [
    (0, '11111'), (1, '11000'), (2, '11111'), (3, '11000'), (4, '11100'), (5, '11010'),
    (6, '00000'), (7, '00000'), (8, '00000'), (9, '00000'), (10, '00000'), (11, '00010'), (128, '11111'),
])
def test_component_wake(mixed, row, mask):
    equal(mixed.wake[row], [value == '1' for value in mask])
    equal(mixed.quiet_time[row, mixed.wake[row]], 0)


def test_identity_and_clocks(mixed):
    equal(mixed.body_island[1], [0, 0, -1, 1, 1])
    equal(mixed.body_island[3], [0, 0, 1, 2, 3])
    equal(mixed.nisland[[1, 3, 8, 9]], [2, 4, 92, 92])
    equal(mixed.first_awake[2], [1, 1, 1, 0, 1])
    equal(mixed.active[6], [1, 1, 0, 0, 0])
    equal(mixed.qvel[6, 2], 0)
    equal(mixed.qacc_warmstart[6, 2], 0)
    equal(mixed.quiet_time[10], .1875)


def test_wrench_and_protection(mixed):
    equal(mixed.xpos[5, :, 0], [.125, .03125, 0, .03125, 0])
    equal(mixed.qvel[5, 3, 5], 1)
    equal(mixed.qvel[5, 4], 99)
    equal(mixed.solver_seed[5], 0)
    equal(mixed.qacc_warmstart[5, 4], 17)
    equal(mixed.xpos[128, 4, 2], -.25)
    equal(mixed.active[7:10], False)
    equal(mixed.qacc_warmstart[7], 0)
    equal(mixed.reset[7:10], [False, True, False])
    equal(mixed.flags[8:10] & BAD, BAD)
    equal(mixed.xfrc_applied[8:10], 1)


def test_split_merge(execute):
    model, data = _batch(7, bodies=3, edges=2, slots=0)
    data.valid[:] = True
    data.edges[:] = [(1, 2), (0, 1)]
    data.quiet_time[:] = [.125, .25, .25]
    joined, reference = execute(model, data)
    equal(joined.quiet_time, .25)
    for frame in (joined, reference):
        frame.valid[:, 1] = False
        frame.wake_request[:, 0] = True
        frame.qvel[:, 0, 0] = .125
    split, reference = execute(model, joined, reference)
    equal(split.sleeping[0], [0, 1, 1])
    equal(split.qvel[:, 0, 0], .125)
    for frame in (split, reference):
        frame.valid[:, 1] = True
        frame.qacc[..., 0] = 8
    merged, reference = execute(model, split, reference)
    equal(merged.first_awake[0], [0, 1, 1])
    equal(merged.qvel[0, :, 0], [1.125, 1, 1])
    equal(merged.quiet_time, 0)
    for frame in (merged, reference):
        frame.wake_request[:, 1] = True
    repeated, _ = execute(model, merged, reference)
    equal(repeated.first_awake, False)
    equal(repeated.qvel[0, :, 0], [2.125, 2, 2])
    equal(repeated.solver_seed, 0)


def test_zero_duration(execute):
    model, data = _batch(1, bodies=2, edges=0, slots=0)
    model.sleep_duration = 0
    data.wake_request[0, 0] = True
    data.qacc[..., 0] = 8
    actual, _ = execute(model, data)
    equal(actual.active, [[True, False]])
    equal(actual.xpos[0, :, 0], [.125, 0])
