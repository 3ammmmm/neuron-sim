"""Compare both device paths against independent float32 circuit solves, and check the reference with
independent loop equations, nodal balances and closed-form DC circuits.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.core.actuator_bus_network import reference as network
from neuron_sim.actuation.core.actuator_bus_network.reference import run
from tests.render.export.test_render_basis_exchange import compile_replay

CASES = [('series', 1, 1), ('parallel', 7, 3), ('regen', 7, 8), ('island', 7, 2), ('shared', 7, 1),
         ('sources', 7, 4), ('reverse', 1, 2), ('switch', 129, 3), ('repeat', 7, 3)]


def _frame(case, count, frame):
    def batch(values, dtype=np.float32):
        return np.broadcast_to(np.asarray(values, dtype), (count, *np.shape(values))).copy()

    sources = [0, 3] if case == 'sources' else [0]
    data = SimpleNamespace(nenv=count, source_node=batch(sources, np.int32),
                           source_voltage=batch([12., 11.] if case == 'sources' else [12.]),
                           line_nodes=batch([[0, 1], [1, 2], [1, 3]], np.int32),
                           line_resistance=batch([.25, .5, .75]), actuator_node=batch([2, 3], np.int32),
                           back_emf=batch([4., 6.]), actuator_resistance=batch([2., 3.]),
                           current_limit=batch([6., 5.]), line_enabled=batch([True, True, True], bool))
    env = np.arange(count)
    data.source_voltage[:, 0] += (env % 9) * .125
    data.line_resistance[:, 1] += (env % 3) * .125
    data.actuator_resistance[:, 0] += (env % 5) * .25
    data.back_emf[:, 1] += (env % 7) * .25
    if case == 'series':
        data.line_nodes[:, 2] = [2, 3]
        data.current_limit[:, 0] = 0
    elif case == 'parallel':
        data.line_nodes[:, 2] = [0, 1]
        data.actuator_node[:, 1] = 1
    elif case == 'regen':
        data.back_emf += 14
        data.current_limit[:, 0] = .75
    elif case == 'island':
        data.line_enabled[:, 0] = False
        data.line_enabled[1::2, 0] = True
        data.line_enabled[:, 2] = False
    elif case == 'shared':
        data.actuator_node[:] = 2
        data.back_emf[:, 1] = 16
    elif case == 'reverse':
        data.line_nodes = data.line_nodes[:, :, ::-1].copy()
        data.actuator_node[:, 1] = 0
        data.current_limit[:, 0] = .5
    elif case in ('switch', 'repeat'):
        parallel = (env + frame) % 2 == 0
        data.line_nodes[parallel, 2] = [1, 2]
        data.actuator_node[parallel, 1] = 2
        data.line_nodes[~parallel, 2] = [2, 3]
        data.line_enabled[(env + frame) % 5 == 2, 1] = False
        data.source_node[(env + frame) % 4 == 1] = 1
        data.back_emf[(env + frame) % 3 == 0, 0] = 15
        data.current_limit[:, 1] = .75 + frame
        data.source_voltage += frame
    return data


def _check(data, iterations, actual):
    from neuron_sim.actuation.core.actuator_bus_network import kernel as network

    references = [run(4, **{name: getattr(data, name)[env:env + 1] if name == 'source_voltage'
                            else getattr(data, name)[env] for name in network.BINDING.reads}, iterations=iterations)
                  for env in range(data.nenv)]
    assert network.BINDING.writes == references[0]._fields
    expected = {name: np.concatenate([getattr(result, name) for result in references])
                for name in network.BINDING.writes}
    for name, target in expected.items():
        result = actual[name]
        assert result.shape == target.shape
        if name == 'connected':
            np.testing.assert_array_equal(result, target)
            continue
        assert result.dtype == target.dtype == np.float32
        assert np.isfinite(result).all()
        error = abs(result.astype(float) - target)
        bound = 16 * np.finfo(np.float32).eps * (abs(target.astype(float)) + 1)
        ratio = error / bound
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
    env = np.arange(data.nenv)[:, None]
    np.testing.assert_array_equal(actual['node_voltage'][env, data.source_node], data.source_voltage)
    np.testing.assert_array_equal(actual['node_voltage'][~expected['connected']], 0)
    inactive = ~expected['connected'][env, data.actuator_node] | (data.current_limit == 0)
    np.testing.assert_array_equal(actual['actuator_current'][inactive], 0)
    np.testing.assert_array_equal(actual['actuator_power'][inactive], 0)
    np.testing.assert_array_equal(actual['line_current'][~data.line_enabled], 0)
    np.testing.assert_array_equal(actual['line_loss'][~data.line_enabled], 0)


def _exercise(case, count, iterations, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuator_bus_network import kernel as network

    kernel = network.build(nnode=4, nsource=2 if case == 'sources' else 1, nline=3, nactuator=2, iterations=iterations)
    assert kernel.instructions['DMA'] == 19
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    previous = None
    for frame in range(3 if case == 'repeat' else 1):
        data = _frame(case, count, frame % 2)
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            if folder is None:
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            elif frame == index == 0:
                outputs, replay = compile_replay(kernel, data, folder)
            else:
                outputs = replay(*args)
            assert outputs[0].dtype == np.int32
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        actual = {name: np.concatenate(parts)[:count, 0, :, 0]
                  for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)}
        _check(data, iterations, actual)
        if frame == 0:
            previous = actual
        elif frame == 1:
            assert not np.array_equal(actual['line_current'], previous['line_current'])
        else:
            for name in kernel.writes:
                np.testing.assert_array_equal(actual[name], previous[name])


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,iterations', CASES)
def test_nki(case, count, iterations):
    _exercise(case, count, iterations)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count,iterations', CASES)
def test_trn2(case, count, iterations, tmp_path):
    _exercise(case, count, iterations, tmp_path)


@pytest.mark.simulator
def test_nki_reject_missing_loss(monkeypatch):
    from neuron_sim.actuation.core.actuator_bus_network import kernel as network

    emit = network.emit

    def omit_loss(cx, *args):
        outputs = emit(cx, *args)
        loss = outputs[network.BINDING.writes.index('line_loss')]
        cx.issue('fill', loss, loss, 0.)
        return outputs

    monkeypatch.setattr(network, 'emit', omit_loss)
    with pytest.raises(AssertionError, match='line_loss'):
        _exercise('series', 1, 1)


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _reference(case, env):
    """Solve for absolute potentials and edge currents; stamp one live winding per update."""
    voltage = case['source_voltage']
    size = case['nnode']
    lines = case['line_nodes']
    drives = case['actuator_node']
    fixed = dict(zip(case['source_node'], voltage[env].astype(float), strict=True))

    def values(name, count):
        return np.broadcast_to(np.asarray(case[name], voltage.dtype), (len(voltage), count))[env].astype(float)

    enabled = np.broadcast_to(case.get('line_enabled', True), (len(voltage), len(lines)))[env]
    ohms = values('line_resistance', len(lines))
    emf, winding, limit = (values(name, len(drives)) for name in ('back_emf', 'actuator_resistance', 'current_limit'))
    live = set(fixed)
    pending = list(live)
    while pending:
        node = pending.pop()
        for edge, pair in enumerate(lines):
            if enabled[edge] and node in pair:
                for neighbor in pair:
                    if neighbor not in live:
                        pending.append(neighbor)
                        live.add(neighbor)

    matrix = np.eye(size + len(lines))
    rhs = np.zeros(len(matrix))
    for node in live:
        if node in fixed:
            rhs[node] = fixed[node]
        else:
            matrix[node, node] = 0
    for edge, (start, end) in enumerate(lines):
        if enabled[edge] and start in live:
            row = size + edge
            matrix[row, row] = ohms[edge]
            matrix[row, start] -= 1
            matrix[row, end] += 1
            if start not in fixed:
                matrix[start, row] += 1
            if end not in fixed:
                matrix[end, row] -= 1

    amps = np.zeros(len(drives))
    for _ in range(case['iterations']):
        for axis, node in enumerate(drives):
            if node not in live:
                continue
            if node in fixed:
                potential = fixed[node]
            else:
                system = matrix.copy()
                load = rhs.copy()
                system[node, node] += 1 / winding[axis]
                load[node] += amps[axis] + emf[axis] / winding[axis]
                potential = np.linalg.solve(system, load)[node]
            request = (potential - emf[axis]) / winding[axis]
            applied = min(limit[axis], max(-limit[axis], request))
            if node not in fixed:
                rhs[node] += amps[axis] - applied
            amps[axis] = applied
    state = np.linalg.solve(matrix, rhs)
    nodes, flow = state[:size], state[size:]
    balance = np.zeros(size)
    for edge, (start, end) in enumerate(lines):
        balance[start] += flow[edge]
        balance[end] -= flow[edge]
    for axis, node in enumerate(drives):
        balance[node] += amps[axis]
    supply = balance[case['source_node']]
    power = supply * voltage[env]
    return dict(connected=[node in live for node in range(size)], node_voltage=nodes, actuator_voltage=nodes[drives],
                actuator_current=amps, actuator_power=amps * nodes[drives], line_current=flow, line_loss=ohms * flow**2,
                source_current=supply, source_power=power, regen_power=np.maximum(-power, 0))


def _verify(case):
    actual = network.run(**case)
    voltage = case['source_voltage']
    refs = [_reference(case, env) for env in range(len(voltage))]
    for name, value in actual._asdict().items():
        expected = np.array([ref[name] for ref in refs])
        if name == 'connected':
            assert value.dtype == np.bool_
            np.testing.assert_array_equal(value, expected)
        else:
            assert value.dtype == voltage.dtype
            _reference_check(value, expected)
    np.testing.assert_array_equal(actual.node_voltage[:, case['source_node']], voltage)
    np.testing.assert_array_equal(actual.node_voltage[~actual.connected], 0)
    np.testing.assert_array_equal(actual.actuator_current[~actual.connected[:, case['actuator_node']]], 0)
    terms = np.concatenate((actual.source_power, -actual.actuator_power, -actual.line_loss), axis=1)
    scale = [sum(abs(ref[key]).sum() for key in ('source_power', 'actuator_power', 'line_loss')) for ref in refs]
    _reference_check(terms.sum(axis=1), np.zeros(len(voltage)), np.array(scale))
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('lines,ohms,equivalent', [([[0, 1], [1, 2]], [1, 2], 3),
                                                   ([[0, 2], [2, 0]], [3, 6], 2)])
@pytest.mark.parametrize('emf,limit', [(0, 20), (20, 20), (0, 1), (20, 1), (12, 0)])
def test_line_loss(dtype, lines, ohms, equivalent, emf, limit):
    result = _verify(dict(nnode=3, source_node=[0], source_voltage=np.array([[12]], dtype), line_nodes=lines,
                          line_resistance=ohms, actuator_node=[2], back_emf=emf, actuator_resistance=2,
                          current_limit=limit, iterations=1))
    current = min(limit, max(-limit, (12 - emf) / (2 + equivalent)))
    _reference_check(result.line_loss.sum(axis=1), [equivalent * current**2])
    _reference_check(result.source_power, [[12 * current]])
    _reference_check(result.actuator_voltage, [[12 - equivalent * current]])
    if abs(current) == limit:
        np.testing.assert_array_equal(result.actuator_current, [[current]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_linear_solution(dtype):
    result = network.run(4, [0], np.array([[16]], dtype), [[0, 1], [1, 2], [1, 3]], [1, 2, 1],
                         [2, 3], [2, 20], [3, 2], 100, iterations=16)
    currents = np.linalg.solve([[6, 1], [1, 4]], [14, -4])
    trunk = currents.sum()
    _reference_check(result.actuator_current, currents[None])
    _reference_check(result.line_current, [[trunk, *currents]])
    _reference_check(result.actuator_voltage, [16 - trunk - currents * [2, 1]])
    _reference_check(result.source_power, [[16 * trunk]])
    _reference_check(result.line_loss, [[trunk**2, 2 * currents[0]**2, currents[1]**2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [1, 2, 5])
def test_coupled_sweeps(dtype, rounds):
    case = dict(nnode=4, source_node=[3], source_voltage=np.array([[12], [10]], dtype),
                line_nodes=[[3, 1], [1, 0], [2, 1], [0, 2]], line_resistance=[2, 1, 1, 2],
                actuator_node=[0, 2, 2, 3], back_emf=[0, 16, 1, 18], actuator_resistance=[1, 2, 3, 4],
                current_limit=[4, 1, 5, 2], iterations=rounds)
    result = _verify(case)
    np.testing.assert_array_equal(result.actuator_current[:, 1], -1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_switched_islands(dtype, nenv):
    env = np.arange(nenv)
    voltage = (10 + env[:, None] / 32).astype(dtype)
    enabled = np.ones((nenv, 5), bool)
    enabled[:, 0] = env % 3 != 1
    enabled[:, 2] = env % 3 == 2
    case = dict(nnode=6, source_node=[0], source_voltage=voltage,
                line_nodes=[[0, 1], [1, 2], [2, 3], [4, 5], [0, 3]], line_enabled=enabled,
                line_resistance=[1, 1, 2, 3, 2], actuator_node=[1, 2, 3, 5], back_emf=[1, 2, 24, 32],
                actuator_resistance=[4, 3, 2, 1], current_limit=[1, 2, 1, 4], iterations=3)
    before = voltage.copy()
    result = _verify(case)
    np.testing.assert_array_equal(voltage, before)
    np.testing.assert_array_equal(result.line_current[~enabled], 0)
    np.testing.assert_array_equal(result.line_loss[~enabled], 0)
    np.testing.assert_array_equal(result.line_current[:, 3], 0)
    reverse = network.run(**(case | dict(source_voltage=voltage[::-1], line_enabled=enabled[::-1])))
    for field, flipped in zip(result, reverse, strict=True):
        np.testing.assert_array_equal(field, flipped[::-1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_multiple_feeds(dtype):
    result = _verify(dict(nnode=3, source_node=[2, 0], source_voltage=np.array([[14, 10], [14, 10]], dtype),
                          line_nodes=[[2, 1], [1, 0]], line_resistance=[[1, 1], [2, 1]],
                          actuator_node=[1, 0], back_emf=[12, 14], actuator_resistance=2,
                          current_limit=5, iterations=2))
    _reference_check(result.source_power[:1], [[28, -40]])
    _reference_check(result.regen_power[:1], [[0, 40]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_isolated_feeds(dtype):
    voltage = np.array([[48, 3.3], [96, 3.3]], dtype)
    result = network.run(4, [0, 2], voltage, [[0, 1], [1, 2], [2, 3]], [2, 1, 3], [1, 3],
                         [0, 0], 1, [2, 0], line_enabled=[True, False, True])
    np.testing.assert_array_equal(result.node_voltage[:, 3], voltage[:, 1])
    np.testing.assert_array_equal(result.line_current[:, 1:], 0)
    np.testing.assert_array_equal(result.source_power[:, 1], 0)
    np.testing.assert_array_equal(result.actuator_current[:, 0], 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_local_exchange(dtype):
    result = _verify(dict(nnode=2, source_node=[0], source_voltage=np.array([[12]], dtype),
                          line_nodes=[[0, 1]], line_resistance=1, actuator_node=[1, 1],
                          back_emf=[0, 24], actuator_resistance=1, current_limit=3, iterations=2))
    np.testing.assert_array_equal(result.actuator_power, [[36, -36]])
    np.testing.assert_array_equal(result.source_current, 0)
    np.testing.assert_array_equal(result.regen_power, 0)
    np.testing.assert_array_equal(result.line_loss, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(line_resistance=0), dict(current_limit=-1), dict(actuator_node=[-1]),
                                    dict(source_node=[2]), dict(iterations=0), dict(line_enabled=1)])
def test_invalid(dtype, change):
    case = dict(nnode=2, source_node=[0], source_voltage=np.array([[10]], dtype), line_nodes=[[0, 1]],
                line_resistance=1, actuator_node=[1], back_emf=0, actuator_resistance=1, current_limit=5)
    with pytest.raises(ValueError):
        network.run(**(case | change))
