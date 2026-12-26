"""Term constants that only seed term state are listed, so ``Sim.configure`` can refuse them."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.fem import solver


def test_seed_table_names_real_constants_and_term_fields():
    fields = {spec.name for spec in solver.TERM_FIELDS}
    assert solver.Solver.TERM_SEEDS is solver.TERM_SEEDS
    for term, seeds in solver.TERM_SEEDS.items():
        stage = solver.OPERATORS[term]
        assert set(seeds) <= set(stage.constants), term
        assert set(seeds.values()) <= fields, term
        assert {f'state.{field}' for field in seeds.values()} <= set(stage.reads.values()), term


def test_seed_table_matches_the_attach_seeds():
    marker = {'ctrl': np.float32(.25), 'internal_energy': np.float32(3.), 'previous_volume': np.float32(2.),
              'opening': np.float32(.5), 'damage': np.float32(.125)}
    terms = ('fem_active_fiber', 'fem_chamber_heat', 'fem_open_interface_heat')
    selected = [(term, solver.OPERATORS[term], {name: marker[name] for name in solver.TERM_SEEDS[term]})
                for term in terms]
    values = solver._term_initial(selected, None, SimpleNamespace(position=np.zeros((1, 1, 3), np.float32)))
    for term in terms:
        for constant, field in solver.TERM_SEEDS[term].items():
            assert values[field] is marker[constant], (term, constant)


def test_options_say_configure_refuses_the_seeds():
    text = ' '.join(solver.Options.__doc__.split())
    assert 'sim.configure`` refuses them' in text
    for seeds in solver.TERM_SEEDS.values():
        for constant, field in seeds.items():
            assert constant in text and f'``{field}``' in text
