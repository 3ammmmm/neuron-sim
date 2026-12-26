"""The coupling tables the docs catalogue and the refusals read agree with what Options.attach checks."""

import pytest

import neuron_sim as ns
from neuron_sim.coupling import solver
from neuron_sim.coupling.wiring import cloth_wet_anchor
from neuron_sim.runtime import attach


def test_heat_terms_name_temperature():
    """Every term that needs temperatures lists ``temperature``, and no other term does."""
    needs = {name for name, (_, keys) in solver._TERMS.items() if keys}
    listed = {name for name, fields in solver.TERM_STATE.items() if 'temperature' in fields}
    assert listed == needs


def test_term_state_names_rows_of_the_table():
    for name, fields in solver.TERM_STATE.items():
        assert name in solver.OPERATORS
        assert set(fields) <= {'temperature', 'moisture'}


def test_wet_anchor_needs_moisture():
    assert solver.TERM_STATE['cloth_wet_anchor'] == ('moisture',)
    assert solver.OPERATORS['cloth_wet_anchor'].option == 'variant'


def test_variant_glue_matches_the_variant_table():
    """A variant listed as glue is a variant row, and its glue declares the constants the variant takes."""
    glue = ns.coupling.Solver.OPTION_GLUE
    assert set(glue) == {'variant'}
    for name, module in glue['variant'].items():
        assert solver.OPERATORS[name].option == 'variant'
        assert tuple(module.CONSTANTS) == tuple(solver._VARIANTS[name][1])
    with_constants = {name for name, (_, constants) in solver._VARIANTS.items() if constants}
    assert set(glue['variant']) == with_constants


@pytest.mark.parametrize('term', ['cloth_wet_anchor', ns.ops.Use('cloth_wet_anchor')])
def test_wet_anchor_refusal_names_its_constants(term):
    """Naming the variant as a term is refused with the variant call that selects it, constants and the
    moisture state included."""
    constants = ', '.join(f'{name}=...' for name in cloth_wet_anchor.CONSTANTS)
    expected = f"select it with Options(variant=ns.ops.Use('cloth_wet_anchor', {constants}), moisture=...)"
    with pytest.raises(ValueError) as caught:
        attach.resolve('coupling', ns.coupling.Solver.OPERATORS, (term,), ns.coupling.Solver.OPTION_GLUE)
    assert expected in str(caught.value)


def test_plain_variant_refusal_is_unchanged():
    with pytest.raises(ValueError, match=r"Options\(variant='cloth_rigid_coupling'\)"):
        attach.resolve('coupling', ns.coupling.Solver.OPERATORS, ('cloth_rigid_coupling',),
                       ns.coupling.Solver.OPTION_GLUE)
