"""The render TERM_STATE, CALL_ARGUMENTS, CALL_STATE and CALL_DEVICE tables (read by the docs catalogue) agree with
the options checks and the query and tool signatures."""

import inspect

import numpy as np
import pytest

from neuron_sim.render import solver
from neuron_sim.runtime import attach

# An example value for each Options field the tables name, and for the options of step rows without a value.
EXAMPLES = {
    'shadows': True,
    'lighting': True,
    'texture': np.zeros((1, 1, 4, 4, 2), np.float32),
    'texture_tables': {},
    'cascade': {'splits': (.1, 1., 10.)},
    'shadow_map': 'filter',
    'light_profiles': {},
    'layers': {},
    'decals': {},
    'two_sided': {},
    'samples': 2,
    'clip': np.array([[.1, 10.]]),
    'materials': np.zeros((1, 1), np.int32),
}

# Step rows whose option needs a particular value of another field to select them.
SELECTED = {
    'shadow_camera_union': {'cascade': {'splits': (.1, 1., 10.), 'fit': 'union'}, 'shadow_map': 'cascade'},
    'shadow_stable_cascades': {'cascade': {'splits': (.1, 1., 10.), 'fit': 'stable'}, 'shadow_map': 'cascade'},
    'shadow_receiver': {'shadow_bias': (0., .1, 0.), 'shadow_map': 'filter'},
}


def _fields(name):
    """The Options fields that select the step row ``name`` with every field TERM_STATE lists."""
    stage = solver.OPERATORS[name]
    fields = {field: EXAMPLES[field] for field in solver.TERM_STATE[name]}
    fields[stage.option] = stage.value if stage.value is not None else EXAMPLES.get(stage.option)
    fields.update(SELECTED.get(name, {}))
    return fields


def test_term_state_names_step_rows_and_options_fields():
    for name, fields in solver.TERM_STATE.items():
        stage = solver.OPERATORS[name]
        assert stage.mode == 'step' and stage.option is not None
        for field in fields:
            assert field in solver.Options.__dataclass_fields__


@pytest.mark.parametrize('name', sorted(solver.TERM_STATE))
def test_term_state_fields_are_needed(name):
    fields = _fields(name)
    solver.Options(**fields)
    for missing in solver.TERM_STATE[name]:
        with pytest.raises(ValueError):
            solver.Options(**{field: value for field, value in fields.items() if field != missing})


def test_step_fields_are_term_state():
    assert dict(solver.Solver.STEP_FIELDS) == solver.TERM_STATE


@pytest.mark.parametrize('name', sorted(solver.TERM_STATE))
def test_step_row_in_terms_names_every_needed_field(name):
    stage = solver.OPERATORS[name]
    with pytest.raises(ValueError, match='runs inside the step') as error:
        attach.resolve('render', solver.OPERATORS, (name,), getattr(solver.Solver, 'OPTION_GLUE', {}),
                       solver.Solver.STEP_FIELDS)
    message = str(error.value)
    assert f'Options({stage.option}' in message
    for field in solver.TERM_STATE[name]:
        if field != stage.option:
            assert f', {field}=' in message


def test_call_arguments_are_optional_keywords_of_the_entry():
    for name, keywords in solver.CALL_ARGUMENTS.items():
        stage = solver.OPERATORS[name]
        assert stage.mode in ('query', 'tool')
        parameters = inspect.signature(stage.entry).parameters
        for keyword in keywords:
            assert keyword in parameters and parameters[keyword].default is None


def test_call_state_names_query_and_tool_rows_and_options_fields():
    for name, fields in solver.CALL_STATE.items():
        assert solver.OPERATORS[name].mode in ('query', 'tool')
        for field in fields:
            assert field in solver.Options.__dataclass_fields__
            solver.Options(**{field: EXAMPLES.get(field, True)})


def test_call_device_names_query_and_tool_rows_and_kernel_devices():
    for name, device in solver.CALL_DEVICE.items():
        assert solver.OPERATORS[name].mode in ('query', 'tool')
        assert device in ('simulator', 'trainium')
