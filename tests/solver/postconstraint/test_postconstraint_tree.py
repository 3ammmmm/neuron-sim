"""Check both edge streams against an independent walk of the MuJoCo model."""

from collections import Counter

import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime.loader import compile_source, put_model
from neuron_sim.solver.postconstraint.postconstraint_tree import make_postconstraint_tree


def _body(*children, joint=''):
    return f'<body>{joint}<geom size=".05"/>{"".join(children)}</body>'


def _hinge(*children):
    return _body(*children, joint='<joint/>')


def _check(source, dtype):
    mjm = compile_source(source)
    model = put_model(mjm).cast(dtype)
    tree = make_postconstraint_tree(model)
    assert make_postconstraint_tree(model) is tree

    children = [[] for _ in range(mjm.nbody)]
    for body, parent in enumerate(mjm.body_parentid[1:], start=1):
        children[parent].append(body)
    moving = set(mjm.jnt_bodyid)
    paths = {}
    descendants = {}
    edges = []

    def visit(body, path):
        paths[body] = (*path, body)
        members = {body}
        for child in children[body]:
            edges.append((body, child))
            members.update(visit(child, paths[body]))
        descendants[body] = members
        return members

    def reduce_edges(parent):
        for child in reversed(children[parent]):
            yield from reduce_edges(child)
            yield child, parent

    visit(0, ())
    assert tree.forward == tuple(edges)
    assert tree.reverse == tuple(reduce_edges(0))
    assert tree.fixed == tuple(body not in moving for body in range(mjm.nbody))
    assert len(tree.subtree) == len(tree.root) == len(tree.movable_ancestor) == mjm.nbody
    for body, path in paths.items():
        assert tree.root[body] == (path[1] if body else 0)
        assert tree.movable_ancestor[body] == next((node for node in reversed(path[:-1]) if node in moving), 0)
        assert set(tree.subtree[body]) == descendants[body]

    reached = {0: (0,)}
    for parent, child in tree.forward:
        assert child not in reached
        reached[child] = (*reached[parent], child)
    assert reached == paths

    tokens = [Counter([body]) for body in range(mjm.nbody)]
    for child, parent in tree.reverse:
        assert tokens[child] == Counter(descendants[child])
        tokens[parent].update(tokens[child])
    for body, members in descendants.items():
        assert tokens[body] == Counter(members)


@pytest.mark.parametrize('forest', [
    pytest.param('', id='world'),
    pytest.param(_body(), id='fixed-root'),
    pytest.param(_hinge(_hinge(_hinge())), id='chain'),
    pytest.param(_body(_body(_body())), id='all-fixed'),
    pytest.param(_hinge(_body(_body(_body()))), id='fixed-tail'),
    pytest.param(_body(_body(_hinge(_body()))), id='fixed-base'),
    pytest.param(_hinge(_body(_body(_hinge(_body())))), id='fixed-bridge'),
    pytest.param(_hinge(_body(), _body(), _hinge()), id='siblings'),
    pytest.param(_hinge(_body(_body(_body()), _hinge()), _body()), id='nested-fork'),
    pytest.param(_hinge(_body()) + _body() + _hinge(_hinge()), id='multi-root'),
    pytest.param(_body(_hinge(_body()), _hinge(_body())), id='shared-fixed-base'),
    pytest.param(_body(_body(), joint='<freejoint/>') + _body(_body(), joint='<joint type="ball"/>'), id='multi-dof'),
])
def test_topology(forest):
    _check(f'<mujoco><compiler fusestatic="false"/><worldbody>{forest}</worldbody></mujoco>', np.float64)


@pytest.mark.parametrize('name', ['pendula', 'arm', 'humanoid'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_loaded_model(name, dtype):
    _check(neuron_sim.asset(f'{name}/{name}.xml'), dtype)
