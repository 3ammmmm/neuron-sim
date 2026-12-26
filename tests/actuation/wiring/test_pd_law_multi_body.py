"""Multi-body task-space PD laws take ``bodies`` as a one-dimensional sequence of body indices.

A two-dimensional or scalar ``bodies`` used to pass the check (which flattened it); it is now refused when
the law is declared, naming the constant.
"""

import importlib

import numpy as np
import pytest

from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, XML

EXTRA = {'pd_hybrid_force': {}, 'pd_modal_gain': {'basis': np.eye(3 * HANDS.size)[:, :2]}, 'pd_nullspace': {},
         'pd_rank_adaptation': {}, 'pd_task_priority': {'priority': np.array([0])}}


def model():
    return Sim(XML, NENV, 'reference')._model


def law(name):
    return importlib.import_module(f'neuron_sim.actuation.wiring.{name}')


@pytest.mark.parametrize('name', sorted(EXTRA))
def test_multi_body_laws_accept_a_sequence_of_bodies(name):
    law(name).check(model(), {'bodies': HANDS, **EXTRA[name]})
    law(name).check(model(), {'bodies': [int(value) for value in HANDS], **EXTRA[name]})


@pytest.mark.parametrize('name', sorted(EXTRA))
@pytest.mark.parametrize('bodies', [HANDS[None], HANDS.reshape(-1, 1), int(HANDS[0])])
def test_multi_body_laws_refuse_bodies_that_are_not_one_dimensional(name, bodies):
    with pytest.raises(ValueError, match=rf'pd_law {name} needs bodies, a one-dimensional sequence'):
        law(name).check(model(), {'bodies': bodies, **EXTRA[name]})


def test_multi_endpoint_and_bimanual_refuse_a_two_dimensional_bodies():
    with pytest.raises(ValueError, match='pd_multi_endpoint needs body indices'):
        law('pd_multi_endpoint').check(model(), {'bodies': HANDS[None]})
    with pytest.raises(ValueError, match='pd_bimanual needs 2 distinct body indices'):
        law('pd_bimanual').check(model(), {'bodies': HANDS[None]})
