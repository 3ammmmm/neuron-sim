"""The cloth TERM_STATE table (read by the docs catalogue) agrees with what the cloth glue checks at attach, and\na step variant given in terms is refused with the whole Options call that selects it. A timestep the selected\noperators cannot take is refused at attach, and Solver.write refuses an optional field of the wrong shape or\noutside its range. A term that keeps state is listed once, and a free-axis field matches its constant."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.cloth import solver
from neuron_sim.cloth.wiring import _glue
from tests.cloth.wiring import case

_OPTIONS = {'uv', 'fields', 'parameters', 'stitch'}


def _no_default_fields(name, stage):
    """The optional state fields with no default that a row reads, or its step selection needs."""
    sources = (*stage.reads.values(), *stage.writes.values())
    fields = {source.partition('.')[2] for source in sources if source.startswith('state.')}
    if stage.mode == 'step' and stage.option is not None:
        fields |= set(_glue.NEEDS.get((stage.option, stage.value), ()))
    return {field for field in fields if field in _glue.OPTIONAL and _glue.OPTIONAL[field][2] is None}


def _needed(name, stage):
    needed = set()
    if name in _glue.UV:
        needed.add('uv')
    if _no_default_fields(name, stage):
        needed.add('fields')
    if stage.mode == 'step' and stage.option is not None and stage.entry.__globals__['REQUIRED']:
        needed.add('parameters')
    if stage.mode == 'step' and stage.option == 'friction_heat':
        needed.add('stitch')
    return needed


def test_term_state_names_rows_and_options():
    for name, fields in solver.TERM_STATE.items():
        assert name in solver.OPERATORS
        assert set(fields) <= _OPTIONS
        assert len(set(fields)) == len(fields)


def test_term_state_matches_the_glue():
    """Every row that needs uv=, fields=, parameters= or stitch= at attach lists exactly those, and no other row
    is listed."""
    needed = {}
    for name, stage in solver.OPERATORS.items():
        if stage.mode in ('before', 'after', 'reset') or (stage.mode == 'step' and stage.option is not None):
            needs = _needed(name, stage)
            if needs:
                needed[name] = needs
    assert {name: set(fields) for name, fields in solver.TERM_STATE.items()} == needed


def test_term_state_options_are_options_fields():
    for fields in solver.TERM_STATE.values():
        for field in fields:
            assert field in solver.Options.__dataclass_fields__


def test_step_row_refusal_names_every_needed_options_field():
    """Each selectable step row is refused with its own option and the TERM_STATE fields it needs."""
    for name, stage in solver.OPERATORS.items():
        if stage.mode != 'step' or stage.option in (None, 'links'):
            assert solver._step_call(name) is None
            continue
        message = solver._step_call(ops.Use(name))
        assert f'select it with Options({stage.option}={stage.value!r}' in message
        for field in solver.TERM_STATE.get(name, ()):
            assert f'{field}=' in message


def test_friction_heat_refusal_selects_sliding_stitches():
    """Following the refusal of cloth_seam_friction_heat in terms gives stitch='sliding' too."""
    model, snapshot = case.panel()
    with pytest.raises(ValueError) as refused:
        case.attached(model, snapshot, terms=['cloth_seam_friction_heat'])
    assert ("select it with Options(friction_heat=True, stitch='sliding', parameters=..., fields=...)"
            in str(refused.value))


def test_membrane_refusal_names_uv_and_parameters():
    model, snapshot = case.panel()
    with pytest.raises(ValueError, match=r"Options\(membrane='hygrostrain', uv=\.\.\., parameters=\.\.\.\)"):
        case.attached(model, snapshot, terms=[ops.Use('cloth_hygrostrain')])


def test_other_refusals_unchanged():
    model, snapshot = case.panel()
    with pytest.raises(ValueError, match="is a tool; call sim.tool"):
        case.attached(model, snapshot, terms=['cloth_restart'])
    with pytest.raises(ValueError, match="runs inside every cloth step; nothing selects it"):
        case.attached(model, snapshot, terms=['cloth_node_step'])


STRAIN_LIMIT = ops.Use('cloth_strain_limit', lower=.875, upper=1., iterations=4)
IMPLICIT = dict(integrator='implicit', parameters={'cloth_membrane_implicit': dict(
    warp=2., weft=1.5, shear=.5, stretch_damping=.125, shear_damping=.0625)})


def _attach(model, snapshot, dt, **options):
    from neuron_sim import cloth
    from neuron_sim.sim import Sim

    sim = Sim(case.XML, snapshot.nenv, 'reference')
    sim.attach(cloth.Options(model, snapshot, dt=dt, **options))
    return sim


def test_zero_timestep_refused_at_attach():
    """dt = 0 is a valid cloth step, but cloth_strain_limit and integrator='implicit' need a positive one: the
    refusal comes at attach, naming the operator."""
    model, snapshot = case.panel()
    _attach(model, snapshot, 0.)
    with pytest.raises(ValueError, match='cloth Options.material: cloth_strain_limit needs a positive finite timestep'):
        _attach(model, snapshot, 0., uv=case.PANEL_UV, terms=(STRAIN_LIMIT,))
    with pytest.raises(ValueError,
                       match='cloth Options.material: cloth_membrane_implicit needs a positive finite timestep'):
        _attach(model, snapshot, 0., uv=case.PANEL_UV, **IMPLICIT)
    _attach(model, snapshot, case.DT, uv=case.PANEL_UV, terms=(STRAIN_LIMIT,))


def test_timestep_per_node_refused_at_attach_for_one_timestep_operators():
    """A dt with one value per node is a valid cloth step; the operators that take one timestep refuse it at
    attach, not in the middle of the first step."""
    model, snapshot = case.panel()
    dt = np.full(model.nnode, case.DT, np.float32)
    dt[-1] = 2 * case.DT
    _attach(model, snapshot, dt)
    with pytest.raises(ValueError, match='cloth_strain_limit takes one timestep for every node; dt has 2'):
        _attach(model, snapshot, dt, uv=case.PANEL_UV, terms=(STRAIN_LIMIT,))
    with pytest.raises(ValueError, match='cloth_membrane_implicit takes one timestep for every node'):
        _attach(model, snapshot, dt, uv=case.PANEL_UV, **IMPLICIT)
    _attach(model, snapshot, np.full(model.nnode, case.DT, np.float32), uv=case.PANEL_UV, terms=(STRAIN_LIMIT,))


def test_one_timestep_operators_are_rows():
    for name in (*solver._ONE_TIMESTEP, *solver._POSITIVE_TIMESTEP):
        assert name in solver.OPERATORS, name
    assert solver._POSITIVE_TIMESTEP <= solver._ONE_TIMESTEP


def test_write_refuses_a_wrong_shaped_optional_field():
    """With env_ids an optional field takes one row per selected environment; a value that would broadcast is
    refused and nothing is written. Without env_ids it takes every environment."""
    from numpy.testing import assert_array_equal

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, uv=case.PANEL_UV,
                        terms=(ops.Use('cloth_membrane_damping', stretch=.5, shear=.25),))
    cloth_solver = sim.solver('cloth')
    tail = cloth_solver.fields['cloth_applied_force'][0]
    before = cloth_solver.read('cloth_applied_force')['cloth_applied_force'].copy()
    for value in (np.float32(1), np.ones(tail, np.float32), np.ones((1, *tail), np.float32)):
        with pytest.raises(ValueError, match=r'cloth solver: cloth_applied_force: expected shape \(2, '):
            cloth_solver.write(env_ids=[0, 2], cloth_applied_force=value)
    with pytest.raises(ValueError, match=r'cloth solver: cloth_applied_force: expected shape \(3, '):
        cloth_solver.write(cloth_applied_force=np.ones((1, *tail), np.float32))
    assert_array_equal(cloth_solver.read('cloth_applied_force')['cloth_applied_force'], before)
    given = np.arange(2 * int(np.prod(tail)), dtype=np.float32).reshape(2, *tail)
    cloth_solver.write(env_ids=[0, 2], cloth_applied_force=given)
    after = cloth_solver.read('cloth_applied_force')['cloth_applied_force']
    assert_array_equal(after[[0, 2]], given)
    assert_array_equal(after[1], before[1])


def test_write_cast_refuses_values_an_integer_or_boolean_field_cannot_hold():
    """Solver.write casts each optional field to its dtype; a real value with a fraction, a non-finite value, an
    integer out of range or a boolean other than 0 or 1 is refused instead of being cut or wrapped."""
    from numpy.testing import assert_array_equal

    assert_array_equal(solver._cast('f', np.array([1., -2., 0.]), np.int32), np.array([1, -2, 0], np.int32))
    assert solver._cast('f', np.array([1., -2.]), np.int32).dtype == np.int32
    for value in (np.array([1.5]), np.array([np.nan]), np.array([np.inf]), np.array([1 + 1j])):
        with pytest.raises(ValueError, match=r'cloth solver: f: expected int32 values'):
            solver._cast('f', value, np.int32)
    for value in (np.array([2 ** 40]), np.array([-2. ** 40])):
        with pytest.raises(ValueError, match=r'cloth solver: f: values outside the range of int32'):
            solver._cast('f', value, np.int32)
    assert_array_equal(solver._cast('f', np.array([0., 1.]), np.bool_), np.array([False, True]))
    for value in (np.array([2]), np.array([.5])):
        with pytest.raises(ValueError, match=r'cloth solver: f: expected'):
            solver._cast('f', value, np.bool_)
    # Real fields keep today's cast.
    assert solver._cast('f', np.array([1.25], np.float64), np.float32).dtype == np.float32


ZIP = dict(lines=(np.array([0, 2]), np.array([1, 3])), lengths=(np.array([0., 1.]), np.array([0., 1.])),
           samples=np.array([[.25, .25], [.75, .75]]), bounds=np.array([0., .5, 1.]), stiffness=2., damping=.5)
SEAM_WATER = dict(pairs=np.array([[1, 3]]), density=.5, capacity=.1, conductance=.2, damage_rate=.5, alpha_warp=.1,
                  alpha_weft=.05, warp=4., weft=3., shear=1.)


def test_a_term_that_keeps_state_is_refused_twice():
    """Two zippers in one Options would share cloth_zip_closure and cloth_zip_progress: refused at attach. A term
    that only adds a load may be listed twice."""
    model, snapshot = case.panel()
    other = dict(ZIP, samples=np.array([[.5, .5]]), bounds=np.array([0., 1.]))
    for second in (ZIP, other):
        with pytest.raises(ValueError, match='cloth Options.terms: cloth_zip_seam is listed more than once in terms'):
            case.attached(model, snapshot, terms=(ops.Use('cloth_zip_seam', **ZIP), ops.Use('cloth_zip_seam',
                                                                                             **second)))
    damping = ops.Use('cloth_membrane_damping', stretch=.5, shear=.25)
    case.attached(model, snapshot, uv=case.PANEL_UV, terms=(damping, damping))


def test_free_axis_field_length_must_match_its_constant():
    """A cloth_stitch_damage or cloth_zip_closure whose length differs from the stitches of its term is refused at
    attach, naming the constant, not at the first step."""
    model, snapshot = case.panel()
    seam_water = ops.Use('cloth_seam_water', **SEAM_WATER)
    with pytest.raises(ValueError, match=r"cloth_stitch_damage: expected 1 values along its pair axis \(one per row "
                                         r"of cloth_seam_water 'pairs'\), got 3"):
        case.attached(model, snapshot, uv=case.PANEL_UV, terms=(seam_water,),
                      fields={'cloth_stitch_damage': np.zeros(3, np.float32)})
    with pytest.raises(ValueError, match=r"cloth_zip_closure: expected 2 values along its zip axis \(one per row "
                                         r"of cloth_zip_seam 'samples'\), got 1"):
        case.attached(model, snapshot, terms=(ops.Use('cloth_zip_seam', **ZIP),),
                      fields={'cloth_zip_closure': np.zeros((snapshot.nenv, 1), np.float32)})
    sim = case.attached(model, snapshot, terms=(ops.Use('cloth_zip_seam', **ZIP),),
                        fields={'cloth_zip_closure': np.zeros(2, np.float32)})
    assert sim.solver('cloth').fields['cloth_zip_closure'][0] == (2,)


def test_optional_field_values_outside_their_range_are_refused():
    """cloth_zip_progress outside [0, 1] (or NaN) in one environment is refused by Solver.write, naming the field
    and the environments, and nothing is written; at attach the same holds for Options(fields=...)."""
    from numpy.testing import assert_array_equal

    model, snapshot = case.panel()
    use = ops.Use('cloth_zip_seam', **ZIP)
    with pytest.raises(ValueError, match=r'cloth Options\.fields: cloth_zip_progress: values must be in \[0, 1\]; bad '
                                         r'environments \[1\]'):
        case.attached(model, snapshot, terms=(use,), fields={'cloth_zip_progress': np.float32([.5, 1.5, .5])})
    sim = case.attached(model, snapshot, terms=(use,))
    cloth_solver = sim.solver('cloth')
    before = cloth_solver.read('cloth_zip_progress')['cloth_zip_progress'].copy()
    with pytest.raises(ValueError, match=r'cloth solver: cloth_zip_progress: values must be in \[0, 1\]; bad '
                                         r'environments \[0, 2\]'):
        cloth_solver.write(cloth_zip_progress=np.float32([1.25, .5, np.nan]))
    with pytest.raises(ValueError, match=r'bad environments \[2\]'):
        cloth_solver.write(env_ids=[0, 2], cloth_zip_progress=np.float32([.5, -.25]))
    assert_array_equal(cloth_solver.read('cloth_zip_progress')['cloth_zip_progress'], before)
    cloth_solver.write(env_ids=[1], cloth_zip_progress=np.float32([1.]))
    assert cloth_solver.read('cloth_zip_progress')['cloth_zip_progress'][1] == 1.
    assert _glue.range_text('cloth_gas') == 'finite and >= 0'
    assert _glue.out_of_range('cloth_gas', np.float32([[.1, -.1], [.1, .2]])).tolist() == [0]
    assert _glue.out_of_range('cloth_applied_force', np.full((2, 3), np.nan)).size == 0
