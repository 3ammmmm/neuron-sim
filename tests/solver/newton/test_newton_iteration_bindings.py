"""Check version routing with symbolic device events, not a second solver."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.solver.newton import newton_iteration_bindings

pytestmark = pytest.mark.simulator


def _model(*, island=False, trees=1, cone='pyramidal', warm=True, iterations=2, tolerance='1e-5',
           contact=True, limit=False, solver='Newton'):
    ground = '<geom type="plane" size="1 1 .1"/>' if contact else ''
    bounds = 'range="-1 1"' if limit else ''
    collision = '' if contact else 'contype="0" conaffinity="0"'
    body = f'<body><joint type="slide" {bounds}/><geom size=".1" {collision}/></body>'
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="{solver}" iterations="{iterations}" ls_iterations="3" cone="{cone}" tolerance="{tolerance}">
        <flag island="{'enable' if island else 'disable'}" warmstart="{'enable' if warm else 'disable'}"/>
      </option>
      <worldbody>{ground}{body * trees}</worldbody>
    </mujoco>''')
    return loader.put_model(source).cast(np.float32)


@pytest.fixture(scope='module')
def pyramid():
    return newton_iteration_bindings.build(_model())


@pytest.fixture(scope='module')
def islands():
    return newton_iteration_bindings.build(_model(island=True, trees=2, cone='elliptic'))


def _event(graph, op, point, root=None):
    match, = (event for event in graph.events if event.op == op and event.writes[0].round == point
              and event.writes[0].root == root)
    return match


def _fields(versions):
    return {value.field: value for value in versions}


@pytest.mark.simulator
@pytest.mark.parametrize('island,trees', [(False, 1), (True, 1), (True, 2)])
def test_formal_segment(island, trees):
    from neuron_sim.solver.sleep.newton_islands import kernel as newton_islands
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    model = _model(island=island, trees=trees)
    segment, = (step.name for step in plan.build_plan(model).steps if 'newton' in step.name)
    kernel = (newton_islands if island else solve_newton).build(model, G=1)
    graph = newton_iteration_bindings.build(model, segment)
    assert graph.binding.segment == kernel.segment == segment
    assert graph.binding.reads == kernel.reads and graph.binding.writes == kernel.writes
    assert graph.inputs == kernel.input_names and graph.outputs == kernel.output_names
    assert graph.nv == model.nv
    graph.validate(iter(graph.events))
    live = set()
    for event in graph.events:
        edges = (*event.reads, *event.preserve, event.guard)
        for edge in edges:
            if edge is not None:
                if edge.producer == 'input':
                    assert edge.field in kernel.input_names
                else:
                    assert edge in live
        assert not live.intersection(event.writes)
        assert set(event.release) <= set(event.reads)
        live.difference_update(event.release)
        live.update(event.writes)
    assert not {'H', 'L', 'inv_diag', 'trials'} & _fields(live).keys()


@pytest.mark.parametrize('island,warm', [(False, True), (True, True), (False, False), (True, False)])
def test_start_choice(island, warm):
    graph = newton_iteration_bindings.build(_model(island=island, warm=warm))
    root = 0 if island else None
    start = _fields(_event(graph, 'select_start', 0, root).reads)
    assert 'qacc_smooth' in start
    assert ('qacc_warmstart' in start) == warm
    assert ('enabled' in start) == island
    if warm:
        assert start['take_warm'].producer == ('warm_cost_le_smooth' if island else 'warm_cost_lt_smooth')
    else:
        assert all('qacc_warmstart' not in _fields(event.reads) for event in graph.events)
    assert _fields(_event(graph, 'init_context', 0, root).reads)['qacc'].producer == 'select_start'


@pytest.mark.parametrize('rounds,tolerance,initial,stop,reject', [
    (0, '1e-5', True, False, False), (1, '1e-5', False, True, False),
    (2, '0', False, False, False), (2, '1e-5', True, True, True),
])
def test_device_controls(rounds, tolerance, initial, stop, reject):
    graph = newton_iteration_bindings.build(_model(iterations=rounds, tolerance=tolerance))
    assert bool(_event(graph, 'initial_done', 0).reads) == initial
    assert sum(event.op == 'factor' for event in graph.events) == rounds + 1
    assert sum(event.op == 'commit' for event in graph.events) == rounds
    assert sum(event.op == 'stop' for event in graph.events) == (rounds if stop else 0)
    for point in range(1, rounds + 1):
        assert ('alpha' in _fields(_event(graph, 'count', point).reads)) == reject
        assert ('done' in _fields(_event(graph, 'commit', point).writes)) == stop
        if stop:
            assert set(_fields(_event(graph, 'stop', point).reads)) == {'alpha', 'improvement', 'M', 'grad', 'Mgrad'}


def test_empty_capacity():
    graph = newton_iteration_bindings.build(_model(contact=False))
    assert graph.rows == graph.cones == ()
    assert 'efc_J' not in graph.inputs and 'efc_force' not in graph.outputs
    for point in range(3):
        assert tuple(_fields(_event(graph, 'curvature', point).reads)) == ('M',)


def test_limits_without_contact():
    graph = newton_iteration_bindings.build(_model(contact=False, limit=True, island=True, trees=2))
    assert len(graph.rows) == 4 and graph.rows[0] == graph.rows[1] != graph.rows[2]
    assert 'contact_geom' not in _fields(_event(graph, 'component', 0, 0).reads)


def test_cone_blocks(islands):
    assert islands.cones == ((0, (0, 1, 2)), (1, (3, 4, 5)), (2, (6, 7, 8)))
    for root in (0, 1):
        for point in range(3):
            update = _event(islands, 'update_constraint', point, root)
            assert _fields(update.reads)['fri'].producer == 'friction'
            curve = _fields(_event(islands, 'curvature', point, root).reads)
            for name in ('active', 'h'):
                assert curve[name] == _fields(update.writes)[name]
            if point:
                probe = _fields(_event(islands, 'probe', point, root).reads)
                for name in ('dm', 'u'):
                    assert probe[name].round == point - 1
                    assert probe[name].producer == ('commit' if point == 2 else 'update_constraint')


def test_island_order_and_padding(islands):
    for root in (0, 1):
        layout = _fields(_event(islands, 'component', 0, root).writes)
        assert _fields(_event(islands, 'initial_done', 0, root).reads)['enabled'] == layout['enabled']
        for point in range(3):
            curve = _fields(_event(islands, 'curvature', point, root).reads)
            assert curve['M'].producer == 'input'
            assert curve['rows'] == layout['rows'] and curve['efc_J'].producer == 'mask'
            for op in ('curvature', 'factor', 'solve'):
                assert _fields(_event(islands, op, point, root).reads)['dofs'] == layout['dofs']
            if point:
                assert _fields(_event(islands, 'probe', point, root).reads)['M'].producer == 'mask'
                assert _event(islands, 'all_done', point, root).reads == (
                    _fields(_event(islands, 'commit', point, root).writes)['done'],)
        assert _fields(_event(islands, 'running', 2, root).reads)['exit_loop'].round == 1


def _replay(graph, lane, root=None, dofs=(0,)):
    values = {}
    trace = []
    for event in graph.events:
        target = event.writes[0]
        if target.root != root:
            continue
        point = target.round
        read = {edge.field: values.get(edge) for edge in event.reads}
        result = {}
        if event.op == 'component':
            result['dofs'] = dofs
        elif event.op in ('select_start', 'init_context'):
            result = dict.fromkeys(('qacc', 'Jaref', 'Ma'), 0)
        elif event.op == 'initial_done':
            result['done'] = lane == 0
        elif event.op == 'running':
            result['running'] = not read['done']
        elif event.op == 'probe':
            trace.append(read['search'])
            result['trials'] = ('discard', point)
        elif event.op == 'choose_step':
            rejected = (lane == 1 and point == 1) or (lane == 3 and point == 2)
            result['alpha'] = 0 if rejected else read['trials'][1]
        elif event.op == 'adopt':
            result = {name: read['alpha'] or read[name] for name in ('qacc', 'Ma', 'Jaref')}
        elif event.op == 'update_constraint':
            assert read['qacc'] == read['Ma'] == read['Jaref']
            result.update(active=((0, 2), (1, 3), ())[read['Jaref']], qfrc_constraint=read['qacc'])
        elif event.op == 'curvature':
            result['H'] = (read['active'], read.get('dofs', (0,)))
        elif event.op == 'factor':
            result.update(L=read['H'], inv_diag=read['H'])
        elif event.op == 'gradient':
            assert read['Ma'] == read['qfrc_constraint']
            result['grad'] = read['Ma']
        elif event.op == 'solve':
            assert read['L'] == read['inv_diag']
            result['Mgrad'] = (read['grad'], *read['L'])
        elif event.op == 'direction':
            result['search'] = read['Mgrad']
        elif event.op == 'stop':
            result['done'] = read['alpha'] == 0 or lane == 2
        elif event.op == 'commit':
            selected = event.reads if values[event.guard] else event.preserve
            result = {dst.field: values.get(src) for dst, src in zip(event.writes, selected, strict=True)}
            trace.append((result['qacc'], result['search'], result['done']))
        for edge in event.writes:
            values[edge] = result.get(edge.field)
        for edge in event.release:
            del values[edge]
    return trace


@pytest.mark.parametrize('lane', [0, 1, 2, 3, 128])
def test_two_round_reference(pyramid, lane):
    assert len(pyramid.rows) == 4 and len(set(pyramid.rows)) == 1
    start = (0, (0, 2), (0,))
    swapped = (1, (1, 3), (0,))
    frozen = (0, start, True)
    if lane in (0, 1):
        expected = [start, frozen, start, frozen]
    elif lane == 128:
        expected = [start, (1, swapped, False), swapped, (2, (2, (), (0,)), False)]
    else:
        expected = [start, (1, swapped, lane == 2), swapped, (1, swapped, True)]
    assert _replay(pyramid, lane) == expected


def test_effective_order_changes(islands):
    for dofs in ((0,), (0, 1), (1,)):
        trace = _replay(islands, 3, root=0, dofs=dofs)
        assert trace[0] == (0, (0, 2), dofs)
        assert trace[2] == (1, (1, 3), dofs)


@pytest.mark.parametrize('point', [0, 1, 2])
def test_point_lifetime(pyramid, point):
    def stage(op):
        return _event(pyramid, op, point)

    curve, factor, solve = stage('curvature'), stage('factor'), stage('solve')
    assert _fields(curve.reads)['active'] == _fields(stage('update_constraint').writes)['active']
    assert set(_fields(curve.reads)) == {'M', 'efc_J', 'efc_D', 'active'}
    assert factor.reads == factor.release == curve.writes
    assert solve.release == factor.writes[:2]
    assert solve.reads == (*factor.writes[:2], *stage('gradient').writes)
    assert stage('direction').reads == solve.writes
    if not point:
        return
    assert _fields(stage('adopt').reads)['alpha'] == _fields(stage('choose_step').writes)['alpha']
    assert stage('choose_step').release == stage('probe').writes
    for name in ('qacc', 'Jaref', 'Ma'):
        assert _fields(stage('update_constraint').reads)[name] == _fields(stage('adopt').writes)[name]
    assert _fields(stage('gradient').reads)['Ma'] == _fields(stage('adopt').writes)['Ma']
    commit = stage('commit')
    assert commit.guard == stage('running').writes[0]
    assert _fields(commit.reads)['search'] == stage('direction').writes[0]
    for new, old in zip(commit.writes, commit.preserve, strict=True):
        if old is None:
            assert point == 1 and new.field in ('alpha', 'improvement', 'prev_cost')
        else:
            assert old.round == point - 1 and old.field == new.field
    if point == 2:
        prior = _fields(_event(pyramid, 'commit', 1).writes)
        for name in ('qacc', 'Ma', 'Jaref', 'cost', 'search', 'gauss'):
            assert _fields(stage('probe').reads)[name] == prior[name]
        assert stage('running').reads == (prior['done'],)


@pytest.mark.parametrize('consumer,field,producer,source_round', [
    ('factor', 'H', 'curvature', 1), ('solve', 'L', 'factor', 1), ('solve', 'inv_diag', 'factor', 1),
    ('gradient', 'Ma', 'probe', 2), ('update_constraint', 'Jaref', 'probe', 2),
    ('curvature', 'active', 'update_constraint', 1), ('probe', 'search', 'direction', 1),
])
def test_reject_wrong_point(pyramid, consumer, field, producer, source_round):
    event = _event(pyramid, consumer, 2)
    wrong = _fields(_event(pyramid, producer, source_round).writes)
    source = wrong['trials' if producer == 'probe' else field]
    _reject(pyramid, event, field, source)


def _reject(graph, event, field, source):
    bad = list(graph.events)
    reads = tuple(source if edge.field == field else edge for edge in event.reads)
    bad[bad.index(event)] = replace(event, reads=reads)
    with pytest.raises(ValueError, match=event.op):
        graph.validate(bad)


@pytest.mark.parametrize('op,field', [('solve', 'L'), ('factor', 'dofs'), ('curvature', 'h'), ('probe', 'search')])
def test_reject_other_island(islands, op, field):
    source = _fields(_event(islands, op, 2, 0).reads)[field]
    _reject(islands, _event(islands, op, 2, 1), field, source)


def test_reject_cached_solve():
    model = _model()
    first, second = (newton_iteration_bindings.build(model) for _ in range(2))
    assert first.binding == second.binding
    _reject(second, _event(second, 'solve', 0), 'L', _fields(_event(first, 'factor', 0).writes)['L'])


def test_reject_other_solver():
    with pytest.raises(NotImplementedError, match='Newton'):
        newton_iteration_bindings.build(_model(solver='CG'))
