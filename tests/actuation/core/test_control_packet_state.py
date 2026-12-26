"""Hand-tabulated packet traces; source is the expected winning frame index.

Runtime packet streams shared by NKI simulation and scheduled trn2 replay.
Compile once and replay each packet batch in physical-memory BIR simulation.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.core.control_packet_state.reference import control_packet_state
from neuron_sim.actuation.core.control_packet_state.reference import control_packet_state as reference
from neuron_sim.runtime import launcher
from neuron_sim.types import Model, Option
from tests.support import compiled
from tests.support.chip_probe import resources


class Event(NamedTuple):
    now: int
    arrival: int
    seq: int
    dropped: bool
    reset: bool
    source: int | None
    age: int
    timed_out: bool


REORDER = (
    Event(0, 0, 0, False, False, 0, 0, False),
    Event(1, 1, 8, False, False, 1, 0, False),
    Event(2, 2, 3, False, False, 1, 1, False),
    Event(3, 3, 8, False, False, 1, 2, False),
    Event(4, 4, 7, False, False, 1, 3, True),
    Event(6, 6, 8, False, False, 1, 5, True),
    Event(7, 6, 9, False, False, 6, 1, False),
    Event(8, 5, 10, False, False, 6, 2, False),
    Event(9, 9, 10, False, False, 8, 0, False),
)
LOSSES = (
    Event(1, 1, 90, True, False, None, 0, True),
    Event(2, 2, 5, False, False, 1, 0, False),
    Event(3, 3, 99, True, False, 1, 1, False),
    Event(4, 4, 99, True, False, 1, 2, False),
    Event(5, 5, 99, True, False, 1, 3, True),
    Event(9, 9, 99, True, False, 1, 7, True),
    Event(10, 11, 6, False, False, 1, 8, True),
    Event(11, 11, 6, False, False, 7, 0, False),
    Event(11, 11, 7, False, False, 8, 0, False),
)
RESET = (
    Event(7, 7, 11, False, False, 0, 0, False),
    Event(8, 8, 12, False, False, 1, 0, False),
    Event(0, 0, 13, True, True, None, 0, True),
    Event(2, 2, 0, False, False, 3, 0, False),
    Event(4, 4, 7, False, False, 4, 0, False),
    Event(1, 1, 0, False, True, 5, 0, False),
    Event(1, 1, 0, False, True, 6, 0, False),
    Event(4, 1, 1, False, False, 7, 3, True),
    Event(5, 5, 2, False, False, 8, 0, False),
)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("nenv,width", [(1, 2), (7, 0), (129, 5)])
@pytest.mark.parametrize("first", [REORDER, LOSSES, RESET], ids=["reorder", "losses", "reset"])
def test_event_table(dtype, nenv, width, first):
    traces = [first if env in (0, 64, 128) else (LOSSES, REORDER)[env % 2] for env in range(nenv)]
    scale = (np.arange(nenv, dtype=dtype) % 5 + 1) / 4
    frames = np.arange(len(first) * nenv * width, dtype=dtype).reshape(len(first), nenv, width) + 1
    safe = -frames[0]
    state = (np.zeros_like(safe), np.full(nenv, -1), np.zeros(nenv, dtype=dtype))
    for step, events in enumerate(zip(*traces, strict=True)):
        reset_ids = [env for env, event in enumerate(events) if event.reset]
        args = (
            frames[step], np.array([event.seq for event in events]),
            scale * np.array([event.arrival for event in events], dtype=dtype),
            np.array([event.dropped for event in events]),
            scale * np.array([event.now for event in events], dtype=dtype),
            3 * scale, safe, *state,
        )
        for value in args:
            value.flags.writeable = False
        result = control_packet_state(*args, reset_ids=reset_ids)
        history = np.zeros_like(safe)
        sequence = np.full(nenv, -1)
        stamp = np.zeros(nenv, dtype=dtype)
        effective = safe.copy()
        for env, event in enumerate(events):
            if event.source is not None:
                source = traces[env][event.source]
                history[env] = frames[event.source, env]
                sequence[env] = source.seq
                stamp[env] = source.arrival * scale[env]
                if not event.timed_out:
                    effective[env] = history[env]
        expected = (
            effective, history, sequence, stamp,
            scale * np.array([event.age for event in events], dtype=dtype),
            np.array([event.source == step for event in events]),
            np.array([event.timed_out for event in events]),
        )
        for field, actual, ref in zip(result._fields, result, expected, strict=True):
            np.testing.assert_array_equal(actual, ref, strict=True, err_msg=f"{step=} {field}")
        state = result.last_ctrl, result.last_seq, result.last_arrival


def test_zero_timeout_and_large_sequence(dtype):
    ctrl = np.array([[1], [2]], dtype=dtype)
    now = np.ones(2, dtype=dtype)
    seq = np.array([2**60 + 1, 2**60 - 1])
    result = control_packet_state(
        ctrl, seq, now, np.zeros(2, bool), now, 0, -ctrl, 3 * ctrl, np.full(2, 2**60), now
    )
    np.testing.assert_array_equal(result.accepted, [True, False])
    np.testing.assert_array_equal(result.timed_out, [True, True])
    np.testing.assert_array_equal(result.last_seq, [2**60 + 1, 2**60])
    np.testing.assert_array_equal(result.last_ctrl, [[1], [6]])
    np.testing.assert_array_equal(result.ctrl, -ctrl)


@pytest.mark.parametrize("field,value", [
    ("seq", [1.0]), ("seq", [-1]), ("last_seq", [-2]), ("arrival", [np.nan]),
    ("now", [0.5]), ("timeout", -1), ("timeout", np.inf), ("timeout", [[1]]),
    ("dropped", [1]), ("safe_ctrl", [1.0]), ("reset_ids", [0.5]),
    ("reset_ids", [-1]), ("reset_ids", [1]),
])
def test_invalid_frame(field, value):
    args = dict(
        ctrl=np.ones((1, 2)), seq=np.array([2]), arrival=np.ones(1), dropped=np.array([False]),
        now=np.ones(1), timeout=1, safe_ctrl=np.zeros((1, 2)), last_ctrl=np.zeros((1, 2)),
        last_seq=np.array([1]), last_arrival=np.ones(1),
    )
    args[field] = np.asarray(value)
    with pytest.raises(IndexError if field == "reset_ids" and args[field].dtype.kind == "i" else ValueError):
        control_packet_state(**args)


def frame(nenv, width=3):
    ctrl = np.arange(1, nenv * width + 1, dtype=np.float32).reshape(nenv, width)
    scale = (np.arange(nenv, dtype=np.float32) % 5 + 1) / 4
    return dict(ctrl=ctrl, seq=np.full(nenv, 10), arrival=scale * 4, dropped=np.zeros(nenv, bool),
                now=scale * 5, timeout=scale * 3, safe_ctrl=-ctrl, last_ctrl=ctrl + 1000,
                last_seq=np.full(nenv, 9), last_arrival=scale * 3)


def check(actual, expected):
    for name in expected._fields:
        assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)


def check_batches(program, args, data, batches):
    from neuron_sim.actuation.core.control_packet_state import kernel as packet

    expected = reference(**args)
    size = 128 * program.G
    assert len(batches) == (data.nenv + size - 1) // size
    updates = {}
    for name, chunks in zip(program.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        for chunk in chunks:
            assert chunk.shape == (128, program.G, 1, host.shape[1] if host.ndim == 2 else 1)
            assert chunk.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
        values = np.concatenate(chunks).reshape(-1, *host.shape[1:])[:data.nenv]
        if name in ('accepted', 'timed_out'):
            assert_array_equal(values, getattr(expected, name).astype(np.int32), strict=True)
        if name == 'last_seq':
            assert_array_equal(values, expected.last_seq.view('<u2').reshape(-1, 4).astype(np.int32), strict=True)
        updates[name] = values.astype(host.dtype, copy=False)
    actual = packet.result(data.replace(**updates), args['ctrl'].shape[1], expected.last_seq.dtype)
    check(actual, expected)
    return actual


def run_frame(program, launch, args):
    from neuron_sim.actuation.core.control_packet_state import kernel as packet

    data = packet.bind(**args)
    return check_batches(program, args, data, [launch(*inputs) for inputs in program.batches(data)])


@pytest.fixture(scope='module')
def run():
    from neuron_sim.actuation.core.control_packet_state import kernel as packet

    program = packet.build(3)
    return lambda args: run_frame(program, program.simulate_batch, args)


class PacketCases:
    @pytest.mark.parametrize('nenv', [1, 7, 129])
    def test_stream(self, run, nenv):
        args = frame(nenv)
        scale = args['timeout'] / 3
        args['last_seq'][:] = -1
        odd = np.arange(nenv) % 2 == 1
        for step, (seq, arrival, loss) in enumerate(((10, 4, False), (8, 5, False), (10, 6, False),
                                                    (11, 7, True), (12, 8, True), (13, 11, False),
                                                    (13, 11, False), (14, 10, False), (0, 0, False),
                                                    (1, 1, False))):
            args['ctrl'] = args['ctrl'] + 17
            args['safe_ctrl'] = args['safe_ctrl'] - 1
            args['now'] = (5 + step) * scale
            args['seq'] = np.where(odd, 100 + step, seq)
            args['arrival'] = np.where(odd, args['now'] - .125, arrival * scale)
            args['dropped'] = np.where(odd, False, loss)
            args['reset_ids'] = [nenv - 1] if step == 8 else []
            if step >= 8:
                args['now'][-1] = (step - 8) * scale[-1]
            actual = run(args)
            if step == 2:
                assert actual.timed_out[0] and actual.last_seq[0] == 10
            if step == 6:
                assert actual.accepted[0] and not actual.timed_out[0]
            if step == 8:
                assert actual.accepted[-1] and actual.last_seq[-1] == 0
            args.update(last_ctrl=actual.last_ctrl, last_seq=actual.last_seq, last_arrival=actual.last_arrival)

    @pytest.mark.parametrize('boundary', [2**16, 2**24, 2**31, 2**32, 2**48, 2**60, 2**63 - 2])
    def test_sequence(self, run, boundary):
        args = frame(7)
        args['last_seq'][:] = boundary
        args['seq'] = boundary + np.array([1, 0, -1, -2, -9, 1, 0])
        args['last_seq'][3] = boundary - 3
        args['dropped'][5] = True
        args['last_seq'][6] -= 1
        actual = run(args)
        assert_array_equal(actual.accepted, [True, False, False, True, False, False, True])

    @pytest.mark.parametrize('timeout', [0., .25, .5, 2.])
    def test_clocks(self, run, timeout):
        args = frame(7)
        args['timeout'] = timeout
        args['arrival'][:2] = args['last_arrival'][:2]
        args['arrival'][2:4] = args['now'][2:4]
        args['arrival'][4] = args['now'][4] + .125
        args['arrival'][5] = args['last_arrival'][5] - .125
        args['dropped'][6] = True
        actual = run(args)
        assert_array_equal(actual.accepted, [True] * 4 + [False] * 3)

    @pytest.mark.parametrize('loss', [False, True])
    def test_tail_reset(self, run, loss):
        args = frame(131)
        args['seq'][:] = 0
        args['dropped'][-1] = loss
        before = run(args)
        args.update(reset_ids=[130, 130])
        args['now'][-1] = args['arrival'][-1] = 0
        after = run(args)
        for old, new in zip(before, after, strict=True):
            assert_array_equal(old[:-1], new[:-1], strict=True)
        assert after.last_seq[-1] == (-1 if loss else 0)
        assert after.timed_out[-1] == loss

    def test_nonfinite_controls(self, run):
        args = frame(7)
        args['ctrl'][:3] = [np.nan, np.inf, -np.inf]
        args['last_ctrl'][3:5] = np.nan
        args['safe_ctrl'][5:] = np.inf
        args['dropped'][0] = True
        args['last_seq'][3] = -1
        args['dropped'][3] = True
        run(args)

    def test_fractional_clocks(self, run):
        rng = np.random.default_rng(151)
        args = frame(257)
        args['now'] = args['last_arrival'] + rng.random(257, dtype=np.float32)
        args['arrival'] = args['now'] + rng.uniform(-1, .1, 257).astype(np.float32)
        args['timeout'] = rng.random(257, dtype=np.float32)
        args['dropped'] = rng.random(257) < .2
        args['reset_ids'] = [0, 127, 128, 256]
        run(args)


@pytest.mark.simulator
class TestSimulator(PacketCases):
    pass


@pytest.mark.simulator
@pytest.mark.parametrize('width,group', [(0, 1), (1, 1), (5, 2)])
def test_dispatch(width, group):
    from neuron_sim.actuation.core.control_packet_state import kernel as packet
    from tests.support import kernel_contract_checks as _testing

    args = frame(259, width)
    args['seq'][::3] -= 1
    args['reset_ids'] = [128, 258]
    args['dropped'][1::4] = True
    model = Model(Option(), {'nu': width}, {}, {}, np.float32)
    with _testing.simulator_only():
        program = packet.build(model, G=group)
        assert program is packet.build(model, G=group)
        data = packet.bind(**args)
        if group == 1:
            output = launcher.run_segment(model, data, packet.BINDING.segment, device='sim')
            assert launcher.last_run()['executed'] == 'simulator'
        else:
            output = program.simulate(data)
    check(packet.result(output, width, np.int64), reference(**args))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [0, 7])
def test_public_frame(nenv):
    from neuron_sim.actuation.core.control_packet_state import kernel as packet

    args = frame(nenv)
    args['seq'] = args['seq'].astype(np.int16)
    args['last_seq'] = args['last_seq'].astype(np.int32)
    for array in args.values():
        array.flags.writeable = False
    check(packet.control_packet_state(**args), reference(**args))


def compile_frame(program, folder, initial):
    from nki import _config

    from neuron_sim.actuation.core.control_packet_state import kernel as packet
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    data = packet.bind(**initial)
    inputs, = program.batches(data)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    check_batches(program, initial, data, [first])


@pytest.mark.compiled
@pytest.mark.parametrize('width,group', [(0, 1), (5, 2)])
def test_layout(tmp_path, width, group):
    from neuron_sim.actuation.core.control_packet_state import kernel as packet

    initial = frame(127, width)
    initial['dropped'][::2] = True
    initial['seq'][::3] -= 2
    initial['reset_ids'] = [1, 4, 126]
    compile_frame(packet.build(width, G=group), tmp_path, initial)


@pytest.mark.compiled
class TestCompiled(PacketCases):
    @pytest.fixture(scope='module')
    def run(self, tmp_path_factory):
        from neuron_sim.actuation.core.control_packet_state import kernel as packet

        program = packet.build(3)
        folder = tmp_path_factory.mktemp('control_packet_state')
        compile_frame(program, folder, frame(7))

        work = folder / 'sg00'
        graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        package = Path(find_spec('neuronxcc').origin).parent
        tables = package / 'pwp/pwp_bin_trainium/act_info.json'
        command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                   '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                   f'--act-root-json={tables}']
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

        def replay(*ports):
            for name, value in zip(program.reads, ports, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run(command, cwd=work, check=True)
            return tuple(np.load(path) for path in outputs)

        return lambda args: run_frame(program, replay, args)
