"""Independent per-environment, per-slot checks for policy routing, then dynamic routing frames compared against one build per routing topology.
"""

from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.core.action_routing.reference import Route, Slot, action_routing
from neuron_sim.runtime import launcher
from neuron_sim.runtime.loader import put_model
from tests.render.export.test_render_basis_exchange import compile_replay
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_reference(action, baseline, routes, slots, bounds, disabled, reset_ids):
    real = action.dtype.type
    ctrl = np.empty_like(baseline)
    clipped = np.zeros(baseline.shape, bool)
    valid = np.zeros(baseline.shape, bool)
    for env, adr in np.ndindex(baseline.shape):
        slot = slots[adr]
        base = baseline[env, adr]
        sources = [route for route in routes if route.ctrladr == adr]
        if env in reset_ids:
            ctrl[env, adr] = base
        elif disabled[env, adr] or not sources:
            rule = slot.disabled if disabled[env, adr] else slot.unmapped
            ctrl[env, adr] = base if rule == "baseline" else 0
        else:
            total = real(0)
            saturated = False
            for route in sources:
                raw = action[env, route.source]
                if slot.merge == "last":
                    total, saturated = real(0), False
                if route.interval is None:
                    total += raw
                else:
                    low, high = map(real, route.interval)
                    if raw <= -1:
                        total += low
                        saturated |= raw < -1
                    elif raw >= 1:
                        total += high
                        saturated |= raw > 1
                    else:
                        total += ((real(1) - raw) * low + (real(1) + raw) * high) / real(2)
            if slot.mode == "position_delta":
                total += base
            low, high = bounds[adr]
            ctrl[env, adr] = min(high, max(low, total))
            clipped[env, adr] = saturated or total < low or total > high
            valid[env, adr] = True
    return ctrl, clipped, valid


@pytest.mark.parametrize("nenv,width", [(1, 4), (7, 9), (129, 4), (129, 11)])
def test_shuffled_slots(dtype, nenv, width):
    rng = np.random.default_rng(360)
    action = rng.uniform(-1.8, 1.8, (nenv, width)).astype(dtype)
    baseline = rng.uniform(-2, 2, (nenv, 6)).astype(dtype)
    routes = [Route(2, 3, (-4, 1)), Route(0, 1), Route(3, 5), Route(1, 0, (-1, 2)),
              Route(width - 1, 3, (-0.5, 3)), Route(2, 5), Route(0, 3)]
    slots = [Slot("velocity"), Slot(), Slot(unmapped="zero"), Slot("position_delta", "sum"),
             Slot(), Slot(merge="last", disabled="baseline")]
    bounds = np.array([[-1, 2], [-1, 1], [0, 0], [-2, 3], [0, 0], [-4, 2]], dtype=dtype)
    disabled = rng.random(baseline.shape) < 0.2
    reset_ids = list(range(nenv - 1, 0, -9))
    for array in (action, baseline, disabled, bounds):
        array.flags.writeable = False
    expected = reference_reference(action, baseline, routes, slots, bounds, disabled, reset_ids)
    actual = action_routing(action, baseline, routes, slots, bounds, disabled=disabled, reset_ids=reset_ids)
    for result, wanted in zip(actual, expected, strict=True):
        assert_array_equal(result, wanted, strict=True)
    assert not np.shares_memory(actual[0], baseline)


def test_interval_endpoints(dtype):
    action = np.array([[-2], [-1], [-0.5], [0], [0.5], [1], [2]], dtype=dtype)
    baseline = np.full((7, 3), 7, dtype=dtype)
    routes = [Route(0, 2, (4, 4)), Route(0, 0, (-2, 6)), Route(0, 1)]
    bounds = [[-2, 6], [-0.5, 1], [4, 4]]
    ctrl, clipped, valid = action_routing(action, baseline, routes, [Slot("velocity"), Slot(), Slot()], bounds)
    assert_array_equal(ctrl.T, [[-2, -2, 0, 2, 4, 6, 6], [-0.5, -0.5, -0.5, 0, 0.5, 1, 1], [4] * 7])
    assert_array_equal(clipped.T, [[1, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]])
    assert valid.all()


def test_sum_before_limit_and_single_baseline(dtype):
    action = np.array([[12, -10], [-11, 9], [5, 1]], dtype=dtype)
    baseline = np.array([[2], [1], [-1]], dtype=dtype)
    routes = [Route(1, 0), Route(0, 0)]
    slots = [Slot("position_delta", "sum")]
    ctrl, clipped, valid = action_routing(action, baseline, routes, slots, [[-4, 4]])
    assert_array_equal(ctrl[:, 0], [4, -1, 4])
    assert_array_equal(clipped[:, 0], [False, False, True])
    assert valid.all()


def test_sum_uses_frame_precision_in_route_order(dtype):
    action = np.array([[-2**24, 1, 2**24]], dtype=dtype)
    routes = [Route(source, 0) for source in (2, 1, 0)]
    ctrl, clipped, valid = action_routing(
        action, np.zeros((1, 1), dtype), routes, [Slot(merge="sum")], [[-np.inf, np.inf]]
    )
    assert_array_equal(ctrl, np.array([[0 if dtype == np.float32 else 1]], dtype=dtype), strict=True)
    assert valid.all() and not clipped.any()


def test_mode_switch_and_reset(dtype):
    baseline = np.array([[3], [5], [-4]], dtype=dtype)
    action = np.array([[0.5], [2], [-1]], dtype=dtype)
    for mode, interval, expected in [
        ("position_delta", (-2, 2), [4, 5, -6]),
        ("velocity", (-3, 5), [3, 5, -3]),
        ("direct", None, [0.5, 5, -1]),
        ("position_delta", (-2, 2), [4, 5, -6]),
    ]:
        ctrl, clipped, valid = action_routing(
            action, baseline, [Route(0, 0, interval)], [Slot(mode)], [[-8, 8]], reset_ids=[1, 1]
        )
        assert_array_equal(ctrl[:, 0], expected)
        assert_array_equal(valid[:, 0], [True, False, True])
        assert not clipped.any()


def test_reset_overrides_disabled_and_unmapped(dtype):
    action = np.full((3, 1), 9, dtype=dtype)
    baseline = np.arange(1, 10, dtype=dtype).reshape(3, 3)
    slots = [Slot(), Slot(disabled="baseline"), Slot(unmapped="zero")]
    routes = [Route(0, 0), Route(0, 1)]
    for off in (True, False):
        ctrl, clipped, valid = action_routing(
            action, baseline, routes, slots, [[1, 2]] * 3, disabled=[off, off, False], reset_ids=[2, 0]
        )
        assert_array_equal(ctrl, [[1, 2, 3], [0, 5, 0] if off else [2, 2, 0], [7, 8, 9]])
        assert_array_equal(valid, [[0, 0, 0], [not off, not off, False], [0, 0, 0]])
        assert_array_equal(clipped, valid)


def test_last_discards_earlier_clipping_and_bad_values(dtype):
    action = np.array([[2, 0.5], [np.nan, -1], [np.inf, 0]], dtype=dtype)
    baseline = np.full((3, 2), 3, dtype=dtype)
    routes = [Route(0, adr, (-1, 1)) for adr in (0, 1)] + [Route(1, adr) for adr in (1, 0)]
    slots = [Slot(merge="sum"), Slot(merge="last")]
    ctrl, clipped, valid = action_routing(action, baseline, routes, slots, [[-5, 5]] * 2)
    assert_array_equal(ctrl, [[1.5, 0.5], [3, -1], [3, 0]])
    assert_array_equal(clipped, [[1, 0], [0, 0], [0, 0]])
    assert_array_equal(valid, [[1, 1], [0, 1], [0, 1]])


def test_loader_control_addresses(dtype):
    model = put_model(mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><joint name="hinge"/><geom size=".1"/></body></worldbody>
        <actuator><motor joint="hinge" ctrlrange="-2 3"/><velocity joint="hinge"/></actuator></mujoco>
    """))
    bounds = np.full((model.nu, 2), [-np.inf, np.inf])
    limited = model.actuator_ctrllimited.astype(bool)
    bounds[model.actuator_ctrladr[limited]] = model.actuator_ctrlrange[limited]
    motor, velocity = model.actuator_ctrladr
    routes = [Route(0, velocity, (-6, 4)), Route(1, motor)]
    action = np.array([[-1, 4], [1, -4]], dtype=dtype)
    ctrl, clipped, valid = action_routing(action, np.zeros_like(action), routes, [Slot(), Slot("velocity")], bounds)
    assert_array_equal(ctrl, [[3, -6], [-2, 4]])
    assert_array_equal(clipped, [[True, False], [True, False]])
    assert valid.all()


@pytest.mark.parametrize("nu", [0, 2])
def test_no_sources(dtype, nu):
    baseline = np.ones((7, nu), dtype=dtype)
    ctrl, clipped, valid = action_routing(np.empty((7, 0), dtype), baseline, [], [Slot()] * nu, np.zeros((nu, 2)))
    assert_array_equal(ctrl, baseline, strict=True)
    assert not clipped.any() and not valid.any()


@pytest.mark.parametrize("routes,slot", [
    ([Route(0, 0), Route(1, 0)], Slot()),
    ([Route(-1, 0)], Slot()),
    ([Route(2, 0)], Slot()),
    ([Route(0, -1)], Slot()),
    ([Route(0, 1)], Slot()),
    ([Route(1, 0, (1, -1))], Slot()),
    ([Route(1, 0, (0, np.inf))], Slot()),
    ([], Slot("unknown")),
    ([], Slot(merge="unknown")),
    ([], Slot(unmapped="unknown")),
    ([], Slot(disabled="unknown")),
])
def test_invalid_declarations(routes, slot):
    with pytest.raises(ValueError):
        action_routing(np.zeros((1, 2)), np.zeros((1, 1)), routes, [slot], [[-1, 1]], disabled=[True])


@pytest.mark.parametrize("field,value,error", [
    ("action", np.zeros((2, 3), int), ValueError),
    ("baseline", np.zeros((1, 1)), ValueError),
    ("baseline", np.zeros((2, 1), np.float32), ValueError),
    ("ctrlrange", [[3, 2]], ValueError),
    ("ctrlrange", [[np.inf, np.inf]], ValueError),
    ("disabled", [0], ValueError),
    ("disabled", [True, False], ValueError),
    ("reset_ids", [1.5], ValueError),
    ("reset_ids", [-1], IndexError),
    ("reset_ids", [2], IndexError),
])
def test_invalid_frame(field, value, error):
    frame = dict(action=np.zeros((2, 3)), baseline=np.zeros((2, 1)), ctrlrange=[[-1, 1]])
    frame[field] = value
    with pytest.raises(error):
        action_routing(**frame, routes=[Route(1, 0)], slots=[Slot()])


def frame(nenv, version=0):
    rng = np.random.default_rng(136 + version)
    action = rng.uniform(-2, 2, (nenv, 5)).astype(np.float32)
    baseline = rng.uniform(-4, 4, (nenv, 7)).astype(np.float32)
    routes = [Route(3, 2, (-2, 3)), Route(0, 0), Route(4, 3, (-7, 9)), Route(1, 0),
              Route(2, 1, (-1, 5)), Route(3, 0), Route(0, 3), Route(1, 5)]
    slots = [Slot('position_delta', 'sum'), Slot('velocity', disabled='baseline'), Slot(),
             Slot(merge='last'), Slot(unmapped='zero', disabled='baseline'), Slot(), Slot()]
    bounds = np.full((7, 2), [-np.inf, np.inf], np.float32)
    bounds[[1, 2, 4, 5, 6]] = [[-2, 4], [-1, 2], [1, 3], [-1, 1], [-1, 1]]
    return dict(action=action, baseline=baseline, routes=routes, slots=slots, ctrlrange=bounds,
                disabled=np.zeros_like(baseline, bool), reset_ids=[])


def kernel_reference(args):
    if 'modes' not in args:
        return action_routing(**args)
    rows = []
    for index, codes in enumerate(args['modes']):
        slots = [slot._replace(mode=('direct', 'velocity', 'position_delta')[code])
                 for slot, code in zip(args['slots'], codes, strict=True)]
        rows.append(action_routing(args['action'][index:index + 1], args['baseline'][index:index + 1],
                                   args['routes'], slots, args['ctrlrange'], disabled=args['disabled'][index],
                                   reset_ids=[0] if index in args['reset_ids'] else []))
    return tuple(np.concatenate(parts) for parts in zip(*rows, strict=True))


def compare(args, batches, group=1):
    expected = kernel_reference(args)
    nenv, width = expected[0].shape
    assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
    values = []
    for index, chunks in enumerate(zip(*batches, strict=True)):
        for chunk in chunks:
            assert chunk.shape == (128, group, max(1, width), 1)
            assert chunk.dtype == (np.float32 if index == 0 else np.int32)
        values.append(np.concatenate(chunks).reshape(-1, max(1, width))[:nenv, :width])
    ctrl, clipped, valid = values
    assert_array_equal(ctrl, expected[0], strict=True)
    assert_array_equal(clipped, expected[1].astype(np.int32), strict=True)
    assert_array_equal(valid, expected[2].astype(np.int32), strict=True)
    return ctrl, clipped, valid


@pytest.fixture(scope='module', params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.actuation.core.action_routing import kernel
    from tests.support import kernel_contract_checks as _testing

    initial = frame(7)
    model = kernel.model(5, initial['routes'], initial['slots'])
    program = kernel.build(model)
    simulate = request.param == 'nki'
    launch = program.simulate_batch
    if not simulate:
        folder = tmp_path_factory.mktemp('routing')
        first, launch = compile_replay(program, kernel.bind(model, **initial), folder)
        compare(initial, [first])

    def execute(args):
        with _testing.simulator_only() if simulate else nullcontext():
            assert program is kernel.build(model)
            data = kernel.bind(model, **args)
            batches = [launch(*inputs) for inputs in program.batches(data)]
        return compare(args, batches)

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_change_frame(run, nenv):
    for step in range(3):
        args = frame(nenv, step)
        args['modes'] = (np.arange(nenv)[:, None] + np.arange(7) + step) % 3
        args['disabled'][1::4, ::2] = True
        args['routes'][0] = Route(3, 2, [None, (-3, 5), (1, 1)][step])
        args['ctrlrange'][2] = [-4 + step, 7 - step]
        args['reset_ids'] = [nenv - 1] if step == 1 else []
        run(args)


@pytest.mark.simulator
def test_mode_only(run):
    args = frame(129)
    args['baseline'][:, 0] = 4
    args['action'][:] = .25
    for step in range(3):
        args['modes'] = np.broadcast_to(((np.arange(129) + step) % 3)[:, None], (129, 7))
        ctrl, _, _ = run(args)
        assert_array_equal(ctrl[:, 0], np.where(args['modes'][:, 0] == 2, 4.75, .75))


@pytest.mark.simulator
@pytest.mark.parametrize('reset', [[], [0, 3, 3, 6], list(range(7))])
def test_all_disabled(run, reset):
    args = frame(7)
    args.update(disabled=np.ones(7, bool), reset_ids=reset)
    args['action'][:] = np.nan
    ctrl, clipped, valid = run(args)
    assert not clipped.any() and not valid.any()
    assert_array_equal(ctrl[reset], args['baseline'][reset])


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_bad_source(run, bad):
    args = frame(7)
    args['action'][0, 4] = bad
    args['action'][1, 3] = bad
    args['action'][2, 0] = bad
    args['action'][3, 2] = bad
    args['disabled'][3, 1] = True
    _, _, valid = run(args)
    assert valid[0, 3] and not valid[1, 0] and not valid[1, 2] and valid[1, 3]


@pytest.mark.simulator
def test_order_and_overflow(run):
    args = frame(7)
    args['baseline'][:, 0] = 2
    args['action'][0, [0, 1, 3]] = [2**24, 1, -(2**24)]
    args['action'][1, :2] = np.finfo(np.float32).max
    args['baseline'][2, 0] = args['action'][2, 0] = np.finfo(np.float32).max
    ctrl, _, valid = run(args)
    assert ctrl[0, 0] == 2 and not valid[1:3, 0].any()


@pytest.mark.simulator
@pytest.mark.parametrize('limit', [-1., 1.])
def test_endpoints(run, limit):
    args = frame(7)
    args['action'][:, 1:4] = limit
    args['action'][1, 1:4] = np.nextafter(np.float32(limit), np.float32(2 * limit))
    args['ctrlrange'][1:3] = [[-1, 5], [-2, 3]]
    _, clipped, _ = run(args)
    assert not clipped[0, [1, 2, 5]].any() and clipped[1, [1, 2, 5]].all()


@pytest.mark.simulator
def test_normalized_sum(run):
    args = frame(7)
    args['routes'][1] = Route(0, 0, (-2, 2))
    args['routes'][3] = Route(1, 0, (0, 4))
    args['action'][:] = [4, 0, 0, -3, 9]
    args['baseline'][:, 0] = 1
    args['ctrlrange'][0] = [-2, 2]
    ctrl, clipped, _ = run(args)
    assert (ctrl[:, 0] == 2).all() and clipped[:, 0].all() and not clipped[:, 3].any()


@pytest.mark.simulator
def test_unmapped_and_reset(run):
    args = frame(129)
    args['disabled'][::2, 4:] = True
    args['reset_ids'] = [0, 127, 128]
    ctrl, _, valid = run(args)
    assert not valid[:, [4, 6]].any()
    assert_array_equal(ctrl[args['reset_ids']], args['baseline'][args['reset_ids']])


@pytest.mark.simulator
def test_nki_dispatch():
    from neuron_sim.actuation.core.action_routing import kernel
    from tests.support import kernel_contract_checks as _testing

    args = frame(129)
    args['disabled'][::2, 1] = True
    args['reset_ids'] = [127]
    for value in args.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    model = kernel.model(5, args['routes'], args['slots'])
    with _testing.simulator_only():
        result = launcher.run_segment(model, kernel.bind(model, **args), 'action_routing', device='sim')
        assert launcher.last_run()['executed'] == 'simulator'
    with _testing.simulator_only():
        public = kernel.action_routing(**args)
    for name, value, expected in zip(kernel.BINDING.writes, public, kernel_reference(args), strict=True):
        assert_array_equal(getattr(result, name), expected, strict=True)
        assert_array_equal(value, expected, strict=True)


@pytest.mark.simulator
def test_nki_invalid_topology():
    from neuron_sim.actuation.core.action_routing import kernel

    args = frame(7)
    model = kernel.model(5, args['routes'], args['slots'])
    args['routes'][0] = Route(4, 2)
    with pytest.raises(ValueError, match='topology'):
        kernel.bind(model, **args)
    args['slots'][0] = Slot()
    with pytest.raises(ValueError, match='ambiguous'):
        kernel.model(5, args['routes'], args['slots'])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('width,nu,group', [(0, 0, 1), (0, 2, 1), (6, 2, 2)])
def test_layout(level, width, nu, group, tmp_path):
    from nki import _config

    from neuron_sim.actuation.core.action_routing import kernel
    from tests.support import kernel_contract_checks as _testing

    routes = [Route(5, 0, (-2, 3)), Route(2, 1)] if width else []
    slots = [Slot('position_delta'), Slot(unmapped='zero')][:nu]
    nenv = 129 if width else 7
    args = dict(action=np.arange(nenv * width, dtype=np.float32).reshape(nenv, width) / 10,
                baseline=np.arange(nenv * nu, dtype=np.float32).reshape(nenv, nu), routes=routes, slots=slots,
                ctrlrange=np.full((nu, 2), [-np.inf, np.inf]), reset_ids=[1, nenv - 1])
    model = kernel.model(width, routes, slots)
    program = kernel.build(model, G=group)
    data = kernel.bind(model, **args)
    if level == 'nki':
        with _testing.simulator_only():
            if group == 1:
                result = launcher.run_segment(model, data, 'action_routing', device='sim')
                assert launcher.last_run()['executed'] == 'simulator'
            else:
                result = program.simulate(data)
        for name, expected in zip(program.writes, kernel_reference(args), strict=True):
            assert_array_equal(getattr(result, name)[:, :nu], expected, strict=True)
    else:
        compile_trn2 = compiled.namespace()['compile_trn2']
        ports, = program.batches(data)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, batch = compile_trn2(program.function, *ports, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (tmp_path / 'log-neuron-cc.txt').read_text()
        stats = resources(tmp_path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
        assert stats['instructions']['DMA'] <= program.instructions['DMA']
        compare(args, [batch], group)
