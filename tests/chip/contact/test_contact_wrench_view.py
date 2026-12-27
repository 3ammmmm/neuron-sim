"""Trainium: directed contact wrench queries between bodies, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.core import test_contact_wrench_view as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name,envs', [('twist', 1), ('swapped', 1), ('couple', 1), ('filters', 7),
                                       ('empty', 7), ('no_slots', 1), ('shift', 7), ('dynamic', 7), ('dynamic', 129)])
def test_loads_on_trainium(name, envs):
    from neuron_sim.contact.core.contact_wrench_view import kernel as device
    from tests.support import kernel_contract_checks as _testing

    args = simulated._case(name, envs, 9, 5) if envs == 129 else simulated._case(name, envs)
    for array in args.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    model, data = device.bind(**args)
    program = device.build(model)
    idle = program.idle(data)
    with _testing.trainium_only(launch=not idle) as scope:
        result = program.simulate(data)
    assert scope.launches == (0 if idle else (envs + 127) // 128)
    simulated._check(args, {field: getattr(result, field) for field in program.writes}, name)
