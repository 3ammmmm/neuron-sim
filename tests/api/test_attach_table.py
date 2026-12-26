"""``runtime.attach.table`` returns a solver topic's operator table and refuses any other name clearly."""

import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.runtime import attach


def test_solver_topic_returns_its_table():
    rows = attach.table('rigid')
    assert len(rows) > 0
    assert all(isinstance(name, str) for name in rows)


@pytest.mark.parametrize('topic', ['io', 'envs', 'runtime', 'primitives', 'terrain', 'robotics', 'deformables'])
def test_package_without_a_solver_is_refused(topic):
    with pytest.raises(OptionsError, match='has no Solver') as error:
        attach.table(topic)
    assert isinstance(error.value, ValueError)
    assert 'ns.ops.run' in str(error.value)


@pytest.mark.parametrize('topic', ['not_a_topic', '', 'rigid..x', 3])
def test_unknown_topic_is_refused(topic):
    with pytest.raises(OptionsError, match='unknown topic'):
        attach.table(topic)
