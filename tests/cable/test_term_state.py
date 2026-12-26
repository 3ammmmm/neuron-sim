"""The cable TERM_STATE table (read by the docs catalogue) agrees with what the cable options check at attach."""

from neuron_sim.cable import solver


def _needs_state(name):
    """True when the row reads an added step field that ``Options.state`` must give: one with no default, one
    sized by its own array (``given``) or one counted by another field's array (slider, wrap, attachment)."""
    for added in solver._STATE.values():
        if name not in added.users:
            continue
        if added.default == solver._REQUIRED or added.axes == 'given' or added.axes in solver._COUNTED:
            return True
    return False


def test_term_state_names_rows_and_options():
    for name, fields in solver.TERM_STATE.items():
        assert name in solver.OPERATORS
        assert solver.OPERATORS[name].mode in ('before', 'after', 'reset')
        assert fields == ('state',)


def test_term_state_matches_the_options():
    """Every term row that needs Options(state=...) at attach is listed, and no other row is."""
    needed = {name for name, stage in solver.OPERATORS.items()
              if stage.mode in ('before', 'after', 'reset') and _needs_state(name)}
    assert set(solver.TERM_STATE) == needed


def test_term_state_options_are_options_fields():
    for fields in solver.TERM_STATE.values():
        for field in fields:
            assert field in solver.Options.__dataclass_fields__
