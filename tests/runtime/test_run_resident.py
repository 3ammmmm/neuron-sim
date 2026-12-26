"""A resident unit called by name (``ns.ops.run(name, model, data, device='trainium')``) finds the declared
step item that owns its root, expands the root against that item's declared state, and reads and commits
the item's ports through the batch fields that hold them, also when ``Sim.attach`` qualified them."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core import cloth_step_state
from neuron_sim.ops import adapters
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.runtime.test_compose_fields import NENV, XML, _topics

# the unit's own segment name over the ports of the cloth advance it replaces, as cloth_resident declares it
CLOTH_RESIDENT = replace(cloth_step_state.BINDING, segment='cloth_resident')
SHARED = ('position', 'velocity', 'fixed', 'env_id')


def _together():
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*_topics())
    return sim


def _cloth_item(sim):
    return adapters.resident_owner(sim._model, cloth_step_state.BINDING.reads, CLOTH_RESIDENT)


def test_owner_of_a_qualified_topic_maps_ports_to_its_fields():
    sim = _together()
    item = _cloth_item(sim)
    assert item is not None and item.binding.segment == 'cloth_step_entry'
    assert (item.binding.reads, item.binding.writes) == (CLOTH_RESIDENT.reads, CLOTH_RESIDENT.writes)
    stored = launcher._stored(sim._model, item.binding)
    fields = launcher.resident_fields(sim._model, item.binding)
    for port in SHARED:
        assert stored[port] == f'cloth_{port}'
        assert hasattr(sim._data, f'cloth_{port}')
        assert fields[port] is fields[f'cloth_{port}']
        assert fields[port].name == f'cloth_{port}'
    declared = {spec.name for spec in item.state}
    for port in item.binding.reads:
        if stored.get(port, port) in declared:
            assert port in fields


def test_owner_of_a_topic_alone_keeps_declared_names():
    from tests.cloth.wiring.case import attached, panel

    sim = attached(*panel(NENV))
    item = _cloth_item(sim)
    assert item is not None and launcher._stored(sim._model, item.binding) == {}
    fields = launcher.resident_fields(sim._model, item.binding)
    for port in SHARED:
        assert fields[port].name == port


def test_two_possible_owners_are_refused():
    sim = _together()
    with pytest.raises(ValueError, match='more than one declared step item'):
        adapters.resident_owner(sim._model, {'position'})


def test_base_fields_have_no_owner():
    sim = _together()
    assert adapters.resident_owner(sim._model, {'qpos', 'qvel'}) is None


@pytest.mark.simulator
def test_run_by_name_commits_into_qualified_fields():
    """The program runs on the port view; its commits land in the qualified batch fields, not in the view."""
    from neuron_sim.runtime import device, resident_plan

    sim = _together()
    item = _cloth_item(sim)
    stored = launcher._stored(sim._model, item.binding)
    fields = {field: ((1,), np.float32) for field in stored.values()}
    tensors = {field: [f'old {field}'] for field in stored.values()}
    data = device.DeviceData(NENV, np.float32, fields, tensors, {})
    tensor = resident_plan.Tensor((1,))
    program = resident_plan.Program((), {'position': tensor, 'velocity': tensor, 'next_position': tensor},
                                    {'next_position': 'next_position'}, {'position': 'next_position'})
    seen = []

    class Bound:
        def __init__(self, program, data):
            self.program, self.data = program, data
            seen.append(data)

        def run(self):
            for name in self.program.commits:
                self.data.tensors[name] = [f'new {name}']
                self.data.written.add(name)
            return ['launch']

    with patch.object(resident_plan, 'Bound', Bound):
        launches = adapters.run_resident(sim._model, data, program, CLOTH_RESIDENT)
    assert launches == ['launch']
    (view,) = seen
    assert view.fields['position'] == data.fields['cloth_position']
    assert view.tensors['velocity'] is data.tensors['cloth_velocity']
    assert data.tensors['cloth_position'] == ['new position']
    assert data.tensors['cloth_velocity'] == ['old cloth_velocity']
    assert 'position' not in data.tensors and 'position' not in data.fields
    assert data.written == {'cloth_position'}


@pytest.mark.simulator
@pytest.mark.parametrize('together', [False, True])
def test_cloth_resident_plan_expands_from_a_sim_model(together):
    """``cloth_resident.build(sim._model)`` expands on the host (nothing launched) against the cloth state,
    alone and next to FEM, where the cloth fields are stored as ``cloth_*``."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.runtime import resident_plan
    from tests.cloth.wiring.case import attached, panel

    sim = _together() if together else attached(*panel(NENV))
    root = cloth_resident.build(sim._model)
    program, item = adapters.resident_program(sim._model, root, cloth_resident.BINDING)
    assert isinstance(program, resident_plan.Program)
    assert item is not None and item.binding.segment == 'cloth_step_entry'
    assert root.inputs.keys() <= program.specs.keys()
    assert program.commits == dict(root.outputs)
    direct = resident_plan.build(launcher.resident_scope(sim._model, item.binding), root)
    assert direct.specs == program.specs and direct.commits == program.commits
    stored = launcher._stored(sim._model, item.binding)
    for port in root.inputs.keys() | root.outputs.keys():
        field = stored.get(port, port)
        assert hasattr(sim._data, field)
        if together and port in SHARED:
            assert field == f'cloth_{port}'


@pytest.mark.simulator
def test_run_by_name_refuses_a_packed_batch():
    """A batch placed with ``envs_per_partition`` above 1 is refused before any input is staged."""
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.runtime import device, resident_plan

    sim = _together()
    stored = launcher._stored(sim._model, _cloth_item(sim).binding)
    fields = {field: ((1,), np.float32) for field in stored.values()}
    tensors = {field: [f'old {field}'] for field in stored.values()}
    data = device.DeviceData(NENV, np.float32, fields, tensors, {}, envs_per_partition=2)
    tensor = resident_plan.Tensor((1,))
    program = resident_plan.Program((), {'position': tensor, 'velocity': tensor, 'next_position': tensor},
                                    {'next_position': 'next_position'}, {'position': 'next_position'})

    def never(*args, **kwargs):
        raise AssertionError('nothing is staged or run for a packed batch')

    with patch.object(device, '_stage_inputs', never), patch.object(resident_plan, 'Bound', never):
        with pytest.raises(UnsupportedSettingError, match='envs_per_partition 1') as info:
            adapters.run_resident(sim._model, data, program, CLOTH_RESIDENT)
    assert isinstance(info.value, NotImplementedError)
    assert data.tensors == tensors and data.written == set()
