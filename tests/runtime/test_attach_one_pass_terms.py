"""Terms given as a one-pass iterator are refused, not used up, and a stage name is refused by its own field.

``attach.check_terms`` runs before a topic reads its terms (``Sim.attach`` checks every Options first), so a
generator, ``map`` or ``iter`` would be empty by the time the topic reads it. The check refuses it with the
``tuple(...)`` hint. A list is a sequence and is kept. An unknown operator name in an mpm stage field names that
field, not ``terms``.
"""

import pytest

import neuron_sim as ns
from neuron_sim.errors import OptionsError
from neuron_sim.runtime import attach


@pytest.mark.parametrize('make', [
    lambda: (name for name in ['pathtrace_frames']),
    lambda: map(str, ['pathtrace_frames']),
    lambda: iter(['pathtrace_frames']),
], ids=['generator', 'map', 'iter'])
def test_check_terms_refuses_a_one_pass_iterator(make):
    with pytest.raises(OptionsError, match=r'render Options\.terms: .*one-pass .*write terms=tuple\(\.\.\.\)'):
        attach.check_terms('render', make())


def test_check_terms_keeps_a_list():
    assert attach.check_terms('render', ['pathtrace_frames']) == ('pathtrace_frames',)


def test_coupling_options_refuse_a_generator_instead_of_dropping_it():
    with pytest.raises(OptionsError, match=r'coupling Options\.terms: .*one-pass'):
        ns.coupling.Options(terms=(name for name in ['fem_pbd_binding']))


def test_coupling_options_keep_the_checked_terms():
    use = ns.ops.Use('fem_pbd_binding')
    assert ns.coupling.Options(terms=['fem_pbd_binding', use]).terms == ('fem_pbd_binding', use)


def test_mpm_stage_sequence_refuses_a_generator_by_its_field():
    from neuron_sim.mpm import solver

    with pytest.raises(OptionsError, match=r'mpm Options\.force_terms: .*write force_terms=tuple\(\.\.\.\)'):
        solver._sequence('force_terms', (name for name in ['mpm_no_such']))


@pytest.mark.parametrize('field', ['stress', 'force_terms'])
def test_unknown_mpm_stage_name_names_its_field(field):
    from neuron_sim.mpm import solver

    with pytest.raises(OptionsError, match=rf"mpm Options\.{field}: no operator named 'mpm_no_such'"):
        solver._insert(field, 'mpm_no_such')
