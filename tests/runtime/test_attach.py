"""The refusals of ``runtime.attach.resolve`` name a call that works.

A standalone row is reached by the call its invocation pattern allows (host code through ``ns.ops.locate``,
``ports`` kernels through ``ns.ops.build`` and ``ns.ops.launch``, an ``entry`` or ``prepared`` unit without a cpu
reference through ``ns.ops.run(..., device="simulator")``), a step row that the plan adds from the model
says so by its reason, a step value that holds source (``"Plan(mode='frame') or Plan(mode='batch')"``) is printed
as that source, and a field of ``Solver.STEP_FIELDS`` that holds ``=`` (``"method='pgs'"``) is printed as it is.
"""

import pytest

from neuron_sim import ops
from neuron_sim.runtime import attach


def _refusal(topic, name):
    with pytest.raises(ValueError) as error:
        attach.resolve(topic, attach.table(topic), (name,))
    return str(error.value)


def _standalone(topic, kind, with_reference):
    for name, stage in attach.table(topic).items():
        operator = ops.get(name)
        if (stage.mode == 'standalone' and operator.invocation == kind
                and (operator.default_reference is not None) == with_reference):
            return name
    pytest.skip(f'no standalone {kind} row in {topic}')


def test_host_unit_refusal_names_locate():
    name = _standalone('sensors', 'host', False)
    text = _refusal('sensors', name)
    assert f'ns.ops.locate({name!r}, "host")' in text
    assert 'call it by name through ns.ops.run' not in text


def test_ports_unit_without_a_reference_names_build_and_launch():
    name = _standalone('sensors', 'ports', False)
    text = _refusal('sensors', name)
    assert f'ns.ops.build({name!r}, ...) then ns.ops.launch(k, device=..., **ports)' in text
    assert 'no cpu reference' in text


def test_ports_unit_with_a_reference_names_run_on_cpu():
    name = _standalone('constraint', 'ports', True)
    text = _refusal('constraint', name)
    assert f'ns.ops.run({name!r}, ...) on cpu' in text and f'ns.ops.build({name!r}, ...)' in text


def test_prepared_unit_without_a_reference_names_the_simulator():
    name = _standalone('render', 'prepared', False)
    text = _refusal('render', name)
    assert f'ns.ops.run({name!r}, ..., device="simulator")' in text and 'no cpu reference' in text


def test_entry_unit_refusal_names_run():
    name = _standalone('actuation', 'entry', True)
    assert f'call it by name through ns.ops.run({name!r}, ...)' in _refusal('actuation', name)


def test_step_row_reason_follows_the_selecting_call():
    text = _refusal('sph', 'sph_periodic_multires')
    assert "select it with Options(advance='periodic'); with Options(support='particle')" in text


def test_step_row_refusal_names_the_other_fields_its_option_needs():
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', attach.table('solver'), ('pgs_anisotropic',),
                       fields={'pgs_anisotropic': ('method',)})
    assert "select it with Options(pgs_contact='anisotropic', method=...)" in str(error.value)


def test_step_field_with_a_value_is_printed_as_written():
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', attach.table('solver'), ('pgs_anisotropic',),
                       fields={'pgs_anisotropic': ("method='pgs'",)})
    assert "select it with Options(pgs_contact='anisotropic', method='pgs')" in str(error.value)
    assert "method='pgs'=" not in str(error.value)


def test_valueless_step_option_is_printed_as_a_keyword():
    with pytest.raises(ValueError) as error:
        attach.resolve('solver', attach.table('solver'), ('noslip_conveyor',),
                       fields={'noslip_conveyor': ('noslip_iterations',)})
    assert 'select it with Options(conveyor=..., noslip_iterations=...)' in str(error.value)


def test_solver_step_fields_are_its_step_rows():
    from neuron_sim.solver import solver
    assert solver.Solver.STEP_FIELDS['pgs_anisotropic'] == ("method='pgs'",)
    assert solver.Solver.STEP_FIELDS['tgs_stick'] == ("method='tgs'",)
    assert all(solver.OPERATORS[name].mode == 'step' for name in solver.Solver.STEP_FIELDS)
    assert 'island_impulse_wake' not in solver.Solver.STEP_FIELDS


def test_glue_example_constants_are_printed():
    from neuron_sim.actuation import solver
    from neuron_sim.actuation.wiring import drive_irregular_clock
    text = _refusal_with_glue('actuation', 'drive_irregular_clock', solver.Solver.OPTION_GLUE)
    assert all(f'{name}=...' in text for name in (*drive_irregular_clock.CONSTANTS, *drive_irregular_clock.EXAMPLE))


def _refusal_with_glue(topic, name, glue):
    with pytest.raises(ValueError) as error:
        attach.resolve(topic, attach.table(topic), (name,), glue)
    return str(error.value)


def test_step_row_with_a_reason_says_when_it_runs():
    text = _refusal('solver', 'rne_postconstraint')
    assert 'runs inside the step; the step plan adds it only when the model has an accelerometer' in text
    assert 'nothing selects it' not in text


def test_step_value_that_holds_source_is_printed_as_source():
    assert "select it with Options(plan=Plan(mode='frame') or Plan(mode='batch'))" in _refusal(
        'pbd', 'pbd_frame_history')


def test_pgs_and_tgs_step_rows_name_both_calls():
    text = _refusal('solver', 'friction_disk_projection')
    assert "Options(method='pgs')" in text and "Options(method='tgs')" in text
    assert "'pgs' or 'tgs'" not in text


def test_default_solve_rows_name_the_model_condition():
    text = _refusal('solver', 'solve_newton')
    assert 'runs inside the step;' in text and 'island="disable"' in text and 'newton_islands' in text
    assert "select it with Options(method='newton')" not in text
    assert 'CG with islands on is refused' in _refusal('solver', 'solve_cg')


def test_resident_composition_refusal_names_run_on_trainium():
    text = _refusal('constraint', 'maximal_joint_resident')
    assert 'ns.ops.run(\'maximal_joint_resident\', model, data, ..., device="trainium")' in text
    assert 'ns.ops.launch' not in text


def test_resident_newton_plan_refusal_names_its_option():
    text = _refusal('solver', 'newton_resident_plan')
    assert 'runs inside the step; select it with Options(newton_resident=True)' in text
    assert 'device "trainium" only' in text and 'replaces solve_newton' in text
    assert 'ns.ops.launch' not in text


def test_is_source():
    assert attach._is_source("'pgs' or 'tgs'") and attach._is_source("Plan(mode='batch')")
    assert not attach._is_source('pgs') and not attach._is_source(('pgs',)) and not attach._is_source('a b')
