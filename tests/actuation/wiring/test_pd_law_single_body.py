"""Single-body task-space PD laws take ``body`` (and ``reference``) as one scalar body index.

A one-element sequence used to pass the check and then fail at the first step with a shape error that
named no constant; it is now refused when the law is declared, naming the constant.
"""

import importlib

import numpy as np
import pytest

from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, XML

SINGLE = ('pose_implicit_pd', 'pd_moving_reference', 'pd_target_fusion', 'pd_path_follow', 'pd_target_region',
          'pd_task_subspace', 'pd_payload')
EXTRA = {'pd_target_fusion': {'sources': 2}, 'pd_path_follow': {'points': 3}}


def model():
    return Sim(XML, NENV, 'reference')._model


def law(name):
    return importlib.import_module(f'neuron_sim.actuation.wiring.{name}')


@pytest.mark.parametrize('name', SINGLE)
def test_single_body_laws_accept_a_scalar_body(name):
    body = int(HANDS[0])
    law(name).check(model(), {'body': body, **EXTRA.get(name, {})})
    law(name).check(model(), {'body': np.int32(body), **EXTRA.get(name, {})})


@pytest.mark.parametrize('name', SINGLE)
@pytest.mark.parametrize('body', [[int(HANDS[0])], np.array([int(HANDS[0])])])
def test_single_body_laws_refuse_a_sequence_body(name, body):
    with pytest.raises(ValueError, match=rf'pd_law {name} needs body, one body index'):
        law(name).check(model(), {'body': body, **EXTRA.get(name, {})})


def test_single_body_laws_refuse_the_world_and_a_float():
    for body in (0, 1.0):
        with pytest.raises(ValueError, match='pose_implicit_pd needs 1 distinct body indices'):
            law('pose_implicit_pd').check(model(), {'body': body})


def test_pd_relative_frame_refuses_sequence_body_or_reference():
    first, second = (int(value) for value in HANDS)
    law('pd_relative_frame').check(model(), {'body': first, 'reference': second})
    with pytest.raises(ValueError, match='pd_relative_frame needs body, one body index'):
        law('pd_relative_frame').check(model(), {'body': [first], 'reference': second})
    with pytest.raises(ValueError, match='pd_relative_frame needs reference, one body index'):
        law('pd_relative_frame').check(model(), {'body': first, 'reference': [second]})
    with pytest.raises(ValueError, match='pd_relative_frame needs 2 distinct body indices'):
        law('pd_relative_frame').check(model(), {'body': first, 'reference': first})
