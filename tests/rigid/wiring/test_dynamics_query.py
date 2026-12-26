"""dynamics_query as a query: ``sim.query`` returns the operator's host query on the stepped state and changes nothing."""

import numpy as np
import pytest

from neuron_sim import ops, rigid
from neuron_sim.rigid.core.dynamics_query.host import query
from tests.rigid.core.test_dynamics_query import check, reference, scene

FIELDS = ('qpos', 'qvel', 'qacc', 'xpos', 'cdof', 'M', 'qfrc_bias')


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_dynamics_query_query(device):
    model, sim, args = scene(7, device)
    sim.attach(rigid.Options())
    sim.step(2)
    before = sim.read(*FIELDS)
    result = sim.query('dynamics_query', **args)
    direct = query(sim._model, sim._data, args['body_ids'], args['points'], env_ids=args['env_ids'], device=device)
    for name, got, want in zip(result._fields, result, direct, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)
    check(result, *reference(model, sim, **args), np.float32)
    for name, value in sim.read(*FIELDS).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_dynamics_query_is_not_a_term():
    _, sim, _ = scene(1)
    with pytest.raises(ValueError, match="sim.query"):
        sim.attach(rigid.Options(terms=(ops.Use('dynamics_query'),)))
