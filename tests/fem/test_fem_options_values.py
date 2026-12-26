"""FEM Options partitions is checked on every device, so a value refused on simulator and trainium is refused
on cpu too; the fem-rigid link does the same."""

from types import SimpleNamespace

import pytest

import neuron_sim as ns
from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.errors import OptionsError
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


@pytest.mark.parametrize('bad', [3, -1, 0, 'wide', 2.0, True, 256])
def test_bad_partitions_are_refused_on_cpu(bad):
    model, data = _case(2)
    with pytest.raises(OptionsError,
                       match=f'fem Options.partitions: partitions must be None or a divisor of 128, got {bad!r}'):
        Sim(XML, 2, 'reference').attach(ns.fem.Options(model, data, partitions=bad))


@pytest.mark.parametrize('good', [None, 1, 128])
def test_valid_partitions_still_attach_on_cpu(good):
    model, data = _case(2)
    Sim(XML, 2, 'reference').attach(ns.fem.Options(model, data, partitions=good))


@pytest.mark.parametrize('bad', [3, 'wide', 2.0, True, 64])
def test_bad_link_partitions_are_refused_on_cpu(bad):
    with pytest.raises(ValueError, match='fem-rigid link: partitions per environment is 1 or 128'):
        fem_rigid_step._link_partitions(SimpleNamespace(_device='reference'), bad, False)


def test_link_partitions_keep_one_partition_on_cpu():
    cpu = SimpleNamespace(_device='reference')
    assert fem_rigid_step._link_partitions(cpu, None, False) == 1
    assert fem_rigid_step._link_partitions(cpu, 1, True) == 1
    assert fem_rigid_step._link_partitions(cpu, 128, True) == 1
