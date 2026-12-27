"""Constraint assembly against fixed-slot MuJoCo rows and closed-form impedance curves.

Check fixed-slot reference accelerations against MuJoCo's velocity-stage rows.
Full-row assembly checks, including compiled trn2 instruction simulation.
Velocity-stage checks for assembled connect and weld rows.
Per-build and per-batch trn2 allocation checks for resident assembly.
"""

from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble import reference as assembly
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.core.constraint_assemble import reference as numpy_ref
from neuron_sim.constraint.core.constraint_assemble.static import BINDING, STAGES
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout_constraint, loader
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType, DisableBit
from tests.constraint.core import test_friction_joint_tendon_limits_finish as friction
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import fixtures as testing
from tests.support.cases import cases
from tests.support.chip_probe import resources

_CONNECT_MODEL = '''<mujoco>
  <option jacobian="dense"/>
  <worldbody>
    <body name="carriage">
      <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      <joint name="drive" type="slide" axis="1 0 0"/>
      <joint name="stop" type="slide" axis="0 1 0" limited="true" range="-.5 .5"/>
      <joint type="slide" axis="0 0 1"/>
    </body>
  </worldbody>
  <equality><connect body1="carriage" anchor="0 0 0" solref="-128 -8"/></equality>
  <tendon>
    <fixed name="cable" limited="true" range="-1 1" solreflimit="-64 -4">
      <joint joint="drive" coef="2"/>
    </fixed>
  </tendon>
</mujoco>'''
_CONNECT_CASES = ((0, 0), (1, 0), (0, -1), (1, -1), (-1, 0), (0, 1), (-1, 1), (1, 1), (-1, -1))
FIELDS = ('efc_active', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')
SEGMENT = BINDING.segment
MODELS = ('humanoid', 'boxstack', 'quadratic_frictionloss')
INTERMEDIATE = ('efc_pos_imp', 'efc_invweight', 'efc_solref', 'efc_solimp')
LAYOUTS = ('constraints', 'humanoid', 'boxstack', 'connect', 'friction')
ROW_FIELDS = ('J', 'pos', 'margin', 'frictionloss', 'D', 'aref')


def _model(kind, sites):
    ends = 'site1="p" site2="q"' if sites else 'body1="left" body2="right" anchor=".3 -.2 .4"'
    connect = f'<connect {ends} solref="-2 -1"/>' if kind != 'weld' else ''
    weld = f'<weld {ends} solref="-2 -1" torquescale="1.7"/>' if kind != 'connect' else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag contact="disable"/></option>
      <worldbody>
        <body><joint/><geom size=".12"/>
          <body name="left" pos=".5 .1 0"><joint axis="0 1 0"/><geom size=".1"/>
            <site name="p" pos=".3 -.2 .4" quat=".5 .5 -.5 .5"/></body>
        </body>
        <body name="right" pos="0 1 .2"><joint axis="1 0 0"/><geom size=".1"/>
          <site name="q" pos="-.2 .3 .1" quat=".5 -.5 .5 .5"/></body>
      </worldbody><equality>{weld}{connect}</equality></mujoco>''')


def _inputs(raw, model, scales, toggle=False):
    sources = testing.states(raw, len(scales), seed=73)
    velocity = sources[0].qvel.copy() * 3
    for index, (source, scale) in enumerate(zip(sources, scales, strict=True)):
        source.qpos[:] = sources[0].qpos
        source.qvel[:] = scale * velocity
        if toggle:
            source.eq_active[:] = (index >> np.arange(raw.neq)) & 1
    states = testing.staged(raw, sources, *STAGES, 'mj_comVel')
    return loader.put_data(raw, states, model, np.float32)


def _check(model, data, name='*', group=1, path=None):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in FIELDS}
    built = kernel.build(model, G=group)
    with _testing.simulator_only():
        result = built.simulate(data)
    outputs = [{key: getattr(result, key) for key in FIELDS}]
    if path is not None:
        outputs.append(_compiled(built, data, path))
    for got in outputs:
        testing.assert_fields(got, want, SEGMENT, name, np.float32)
        _testing.assert_kernel_fields(SEGMENT, name, got, want)
    return expected.efc_aref


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['connect', 'weld', 'mixed'])
@pytest.mark.parametrize('sites', [False, True])
def test_quadratic(kind, sites):
    raw = _model(kind, sites)
    model = loader.put_model(raw)
    data = _inputs(raw, model, [0., 1., -1., 2., -2.])
    assert data.cvel[1].any() and data.cdof_dot[1].any()
    aref = _check(model, data)
    for family in make_constraint_layout(model).families:
        for start in range(family.rows.start, family.rows.stop, 3):
            zero, plus, minus, fast, reverse = aref[:, start:start + 3]
            even = (plus + minus) * .5 - zero
            odd = (plus - minus) * .5
            assert odd.any()
            for incorrect in (zero + odd, zero + odd + 2 * even):
                with pytest.raises(AssertionError, match='efc_aref'):
                    testing.assert_fields({'efc_aref': incorrect}, {'efc_aref': plus}, SEGMENT, '*', np.float32)
            testing.assert_fields({'efc_aref': (fast + reverse) * .5 - zero}, {'efc_aref': 4 * even},
                                  SEGMENT, '*', np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(1, 1), (7, 2), (129, 1)])
def test_new_frame(size, group):
    raw = _model('mixed', True)
    model = loader.put_model(raw)
    scales = np.linspace(.3, 2., size)
    _check(model, _inputs(raw, model, scales), group=group)
    _check(model, _inputs(raw, model, -2 * scales[::-1]), group=group)


@pytest.mark.simulator
@pytest.mark.parametrize('official', [False, True])
def test_activation(official):
    raw = testing.model('constraints') if official else _model('mixed', False)
    model = loader.put_model(raw)
    data = _inputs(raw, model, np.linspace(.5, 2., 7), toggle=True)
    _check(model, data, 'constraints' if official else '*')


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_constraints(tmp_path):
    raw = testing.model('constraints/constraints.xml')
    model = loader.put_model(raw)
    data = _inputs(raw, model, [0., 1., -1., 2., -2.])
    _check(model, data, 'constraints', path=tmp_path)


def _compare(segment, model, got, want, *, assert_kernel_fields=None):
    """Assembly tolerances cover final fields only; require exact intermediate rows here."""
    if assert_kernel_fields is None:
        from tests.support.kernel_contract_checks import assert_kernel_fields

    assert set(got) == set(want) == set(BINDING.writes)
    for name in INTERMEDIATE:
        np.testing.assert_array_equal(got[name], want[name], strict=True, err_msg=name)
    assert_kernel_fields(segment, model, got, {key: value for key, value in want.items() if key not in INTERMEDIATE})


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_against_reference(name):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing

    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    with patch.object(_testing, 'assert_kernel_fields',
                      partial(_compare, assert_kernel_fields=_testing.assert_kernel_fields)):
        for size in (1, 7, 129):
            _testing.check_against_reference(SEGMENT, name, size, 1, 42)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_capacity_and_compile(name):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, 1) > 0
    if name == 'boxstack':
        with pytest.raises(_conv.CapacityError, match='W=229120'):
            _testing.check_capacity(SEGMENT, name, 4)
    else:
        assert _testing.check_capacity(SEGMENT, name, 4) > 0
    assert _testing.check_compiles(SEGMENT, name) > 0


def _compiled(built, data, path):
    args, = built.batches(data)
    outputs, seconds, counts = compile_program(built, args, path)
    result = {}
    for field, array in zip(built.output_names, outputs, strict=True):
        reference = getattr(data, field)
        values = array.reshape(128 * built.G, *reference.shape[1:])[:data.nenv]
        if field == 'efc_active':
            assert np.isin(values, (0, 1)).all()
        result[field] = values.astype(reference.dtype, copy=False)
    return result


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_rows(name, tmp_path):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 42)
    built = kernel.build(model)
    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in BINDING.writes}
    got = _compiled(built, data, tmp_path)
    _compare(SEGMENT, name, got, want)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('refsafe', [True, False])
def test_contact_kbi(refsafe, tmp_path):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing

    raw = testing.model('humanoid')
    if not refsafe:
        raw.opt.disableflags |= DisableBit.REFSAFE
    model = loader.put_model(raw)
    states = testing.staged(raw, testing.states(raw, 7, 42), *STAGES)
    data = loader.put_data(raw, states, model, np.float32)
    assert (data.contact_cand[3] >= 0).all()
    data.contact_solref[3] = [(.001, 2), (-4, -3), (-1, 2), (.1, -2), (0, 0), (.03, 1), (.02, 1), (.04, 2)]
    data.contact_solimp[3] = (.2, .8, 1., .375, 1.75)
    data.contact_solimp[3, 0, 4] = 1
    data.contact_solimp[3, 3, 2] = 0
    data.contact_solimp[3, 4] = (-1., 2., 1., 1.2, .5)
    data.contact_solimp[3, 5, 3] = -1.
    data.contact_dist[3] = data.contact_includemargin[3] - [.1, .25, .6, .5, .75, 1.5, 1., 0.]
    expected = numpy_ref.run(model, data)
    assert expected.efc_active[3, -32:-4].all()
    assert not expected.efc_active[3, -4:].any()
    built = kernel.build(model, G=4)
    with _testing.simulator_only():
        actual = built.simulate(data)
    want = {name: getattr(expected, name) for name in BINDING.writes}
    for got in ({name: getattr(actual, name) for name in BINDING.writes}, _compiled(built, data, tmp_path)):
        _compare(SEGMENT, 'humanoid', got, want)
        np.testing.assert_array_equal(got['efc_aref'][~expected.efc_active], 0.)


@pytest.mark.simulator
def test_pendula_capacity():
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from neuron_sim.runtime import conv as _conv

    raw = testing.model('pendula')
    model = loader.put_model(raw)
    assert make_constraint_layout(model).nefc_max == 29
    assert kernel.build(model) is kernel.build(model)
    raw.opt.disableflags &= ~int(DisableBit.CONTACT)
    with pytest.raises(_conv.CapacityError, match=r'nv=36.*nefc_max=4817.*W=1139720.*212984.*max_contact_points'):
        kernel.build(loader.put_model(raw))


@pytest.mark.simulator
def test_slot_capacity_error_names_the_rows(monkeypatch):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.layout_contact import make_contact_layout
    from neuron_sim.solver.newton import hessian_matrix_engine

    def refuse(cx):
        raise _conv.CapacityError('x')

    monkeypatch.setattr(hessian_matrix_engine, 'slot_allocation', refuse)
    model = loader.put_model(testing.model('humanoid'))
    layout = make_constraint_layout(model)
    assert layout.families
    with pytest.raises(_conv.CapacityError) as caught:
        kernel.build(model)
    message = str(caught.value)
    assert message.startswith('constraint_assemble: x; ')
    assert f'nv={model.nv}, nefc_max={layout.nefc_max} constraint rows (' in message
    for family in layout.families:
        assert f'{family.name} {family.rows.stop - family.rows.start}' in message
    assert f'{make_contact_layout(model).ncon_max} contact slots, G=1; ' in message
    assert message.endswith('use max_contact_points to reduce contact slots')
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


@pytest.mark.simulator
def test_build_places_slots_with_the_shared_allocation(monkeypatch):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import hessian_matrix_engine

    real = hessian_matrix_engine.slot_allocation
    calls = []

    def spy(cx):
        result = real(cx)
        calls.append((cx, result))
        return result

    monkeypatch.setattr(hessian_matrix_engine, 'slot_allocation', spy)
    model = loader.put_model(testing.model('humanoid'))
    built = kernel.build(model)
    assert len(calls) == 1
    cx, (size, _offsets, identity) = calls[0]
    assert identity == (hessian_matrix_engine.IDENTITY_BYTES if cx.instructions['Tensor'] else 0)
    assert size + identity <= _conv.CAPACITY
    assert built.sbuf_peak == size
    assert kernel.build(model) is built
    assert len(calls) == 1


@pytest.mark.simulator
def test_kernel_missing_family():
    from neuron_sim.constraint.core.constraint_assemble import kernel

    model = loader.put_model(testing.model('humanoid'))
    key = ('kernel', 'constraint_contact_pyramidal')
    with patch.dict(registry._PROVIDED, {key: None}), pytest.raises(MissingSegment, match='contact_pyramidal'):
        kernel.build(model)


@pytest.mark.simulator
@pytest.mark.parametrize('contacts', [False, True])
def test_mixed_families(contacts):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.kernel_contract_checks import assert_kernel_fields

    raw = testing.model('constraints')
    if not contacts:
        raw.opt.disableflags |= DisableBit.CONTACT
    model = loader.put_model(raw)
    data = loader.put_data(raw, testing.staged(raw, testing.states(raw, 7), *STAGES), model, np.float32)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    for family in make_constraint_layout(model).families:
        name = 'friction' if family.name.startswith('friction_') else family.name
        for segment, fields in ((f'constraint_{name}', BINDING.writes[:-2]), (SEGMENT, BINDING.writes[-2:])):
            got = {key: getattr(actual, key)[:, family.rows] for key in fields}
            want = {key: getattr(expected, key)[:, family.rows] for key in fields}
            assert_kernel_fields(segment, 'constraints', got, want)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('capped', [False, True])
def test_frictionless_after_friction(capped, tmp_path):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.constraint.contact_rows.test_constraint_contact_frictionless import _slides
    from tests.support import kernel_contract_checks as _testing

    model, data = _slides(capped)
    expected = numpy_ref.run(model, data)
    built = kernel.build(model, G=2)
    with _testing.simulator_only():
        actual = built.simulate(data)
    want = {name: getattr(expected, name) for name in BINDING.writes}
    _compare(SEGMENT, 'constraints', {name: getattr(actual, name) for name in BINDING.writes}, want)
    _compare(SEGMENT, 'constraints', _compiled(built, data, tmp_path), want)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['boxstack/boxstack_elliptic.xml', 'tendon'])
def test_elliptic_and_empty(name):
    from neuron_sim.constraint.core.constraint_assemble import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 42)
    expected = numpy_ref.run(model, data)
    empty = name == 'tendon'            # the tendon scene has no constraint rows: every efc field is empty
    assert (data.efc_J.shape[1] == 0) == empty
    with _testing.simulator_only(launch=not empty):
        actual = kernel.build(model).simulate(data)
    got = {key: getattr(actual, key) for key in BINDING.writes}
    want = {key: getattr(expected, key) for key in BINDING.writes}
    _compare(SEGMENT, 'boxstack' if name.endswith('.xml') else name, got, want)


def _sources(name):
    if name == 'constraints':
        raw = testing.model('constraints/constraints.xml')
        return raw, testing.states(raw, 7, seed=42)
    if name in ('humanoid', 'boxstack'):
        recipe, = [case for case in cases.CASES if case.xml.startswith(name + '/')
                   and case.solver == mujoco.mjtSolver.mjSOL_CG]
        raw, warm = cases.rebuild(recipe)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(raw, spec))
        mujoco.mj_getState(raw, warm, state, spec)
        source = mujoco.MjData(raw)
        mujoco.mj_setState(raw, source, state, spec)
        return raw, [source]
    raw = mujoco.MjModel.from_xml_string(_CONNECT_MODEL if name == 'connect' else friction.XML)
    sources = []
    for index in range(len(_CONNECT_CASES) if name == 'connect' else 129):
        source = mujoco.MjData(raw)
        if name == 'connect':
            joint, tendon = _CONNECT_CASES[index]
            source.qpos[:] = (.75 * tendon if tendon else .125, .625 * joint if joint else .25, -.0625)
            source.qvel[:] = (-.25, .5, -.125) if joint < 0 or tendon > 0 else (.375, -.125, .25)
        else:
            joint, tendon = friction.CASES[index % len(friction.CASES)]
            source.qpos[:] = (-.75 if tendon else .125, .625 if joint else .25)
            source.qvel[:] = (.375, -.25)
        sources.append(source)
    return raw, sources


def _prepare(raw, sources, dtype):
    from tests.support.mujoco_reference.kernel_compare import mjref

    if dtype == np.float32:
        raw = mjref.round_model_f32(raw)
        for source in sources:
            mjref.round_data_f32(source)
    model = loader.put_model(raw).cast(dtype)
    prepared = testing.staged(raw, sources, *STAGES, 'mj_comVel')
    data = loader.put_data(raw, prepared, model, dtype)
    refs = testing.staged(raw, sources, 'mj_fwdPosition', 'mj_comVel', 'mj_referenceConstraint')
    return raw, model, data, refs


@pytest.fixture(scope='module', params=('forward', 'reverse'))
def builds(request):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    records = {}
    for name in LAYOUTS if request.param == 'forward' else reversed(LAYOUTS):
        raw, sources = _sources(name)
        double = _prepare(raw, sources, np.float64)
        single = _prepare(raw, sources, np.float32)
        kernel = constraint_assemble.build(single[1], G=1)
        records[name] = double, single, kernel
    assert len({id(kernel.function) for _, _, kernel in records.values()}) == len(LAYOUTS)
    yield records


def _check_bound(kernel, used):
    from neuron_sim.runtime import conv as _conv

    assert 0 < used <= kernel.sbuf_peak <= _conv.CAPACITY, 'physical SBUF bound'


def _compile(kernel, args, folder):
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        assert Path(options.artifacts_dir) == folder and options.enable_simulation
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == 'trn2' and Path(compiled.neff_path) == folder / 'kernel.neff'
        assert [(tuple(spec.shape), str(spec.dtype)) for spec in compiled.input_specs] == [
            (arg.shape, str(arg.dtype)) for arg in args]
        return compiled

    folder.mkdir()
    with patch.object(driver, '_compile_bir_to_neff', side_effect=observe) as capture:
        outputs, seconds, _ = compile_program(kernel, args, folder)
    capture.assert_called_once()
    stats = resources(folder)
    used = stats['sbuf_bytes_per_partition']
    _check_bound(kernel, used)
    with pytest.raises(AssertionError, match='physical SBUF bound'):
        _check_bound(replace(kernel, sbuf_peak=used - 1), used)
    return outputs


def _launch(model, data, kernel, folder=None):
    import nki

    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    simulate = nki.simulate
    batches = list(kernel.batches(data))
    calls = []

    def dispatch(function):
        assert function is kernel.function

        def run(*args):
            index = len(calls)
            for actual, expected in zip(args, batches[index], strict=True):
                np.testing.assert_array_equal(actual, expected, strict=True)
            calls.append(function)
            if folder is None:
                return simulate(function)(*args)
            return _compile(kernel, args, folder / f'{folder.name}-{index}')

        return run

    with patch.object(nki, 'simulate', dispatch):
        result = launcher.run_segment(model, data, SEGMENT, device='sim')
    assert len(calls) == len(batches) == (data.nenv + 127) // 128
    assert launcher.last_run()['sbuf_peak'] == kernel.sbuf_peak == constraint_assemble.sbuf_bytes(model)
    return result


def _check_rows(name, packet, result, level):
    from tests.support.mujoco_reference.kernel_compare import metrics, mjref

    raw, model, data, refs = packet
    got = loader.get_data(model, result)
    tols = metrics.Tolerances.load().for_model(name)
    contacts = [mjref.contacts(raw, ref) for ref in refs]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(raw, ref.geom_xpos, ref.geom_xmat, contact)
                  for ref, contact in zip(refs, contacts, strict=True)]
    match = metrics.match_contacts(raw, contacts, got, 'contact_assemble', tols, level, data.dtype,
                                   params=True, pointwise=data.dtype == np.float64, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    rows = metrics.match_rows(raw, [mjref.efc(raw, ref) for ref in refs], contacts, got, match, SEGMENT,
                              tols, level, data.dtype, fields=ROW_FIELDS)
    for check in rows:
        assert check.ok, check.line()
    if any(match.loose_mj):
        _check_imported_rows(name, packet, result)


def _check_imported_rows(name, packet, result):
    """Manifold matching leaves rows unpaired; assembly consumes the very slots imported from C."""
    raw, model, data, refs = packet
    imported = loader.put_data(raw, refs, model, np.float64)
    active = imported.efc_active
    assert active.sum() == sum(ref.nefc for ref in refs) > 0
    np.testing.assert_array_equal(result.efc_active, active)
    fields = ['efc_' + field for field in ROW_FIELDS]
    got = {key: getattr(result, key)[active] for key in fields}
    want = {key: getattr(imported, key)[active] for key in fields}
    testing.assert_fields(got, want, SEGMENT, name, data.dtype)


def _check_noncontact(name, model, actual, numpy_ref):
    from tests.support import kernel_contract_checks as _testing

    for family in make_constraint_layout(model).families:
        if family.name.startswith('contact_'):
            continue
        writer = 'constraint_friction' if family.name.startswith('friction_') else 'constraint_' + family.name
        for segment, fields in ((writer, BINDING.writes[:-2]), (SEGMENT, BINDING.writes[-2:])):
            got = {key: getattr(actual, key)[:, family.rows] for key in fields}
            want = {key: getattr(numpy_ref, key)[:, family.rows] for key in fields}
            testing.assert_fields(got, want, segment, name, np.float32)
            _testing.assert_kernel_fields(segment, name, got, want)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', LAYOUTS)
def test_physical_bound(builds, name, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    double, single, kernel = builds[name]
    reference = launcher.run_segment(double[1], double[2], SEGMENT, device='reference')
    _check_rows(name, double, reference, 'float64')
    _, model, data, _ = single
    numpy_ref = launcher.run_segment(model, data, SEGMENT, device='reference')
    with _testing.simulator_only():
        actual = _launch(model, data, kernel)
    for result in (actual, _launch(model, data, kernel, tmp_path)):
        _check_rows(name, single, result, 'float32')
        _check_noncontact(name, model, result, numpy_ref)


def _reference_compare(mjm, sources, dtype, name):
    model = loader.put_model(mjm).cast(dtype)
    staged = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_comVel')
    data = loader.put_data(mjm, staged, model, dtype)
    actual = constraint_assemble.run(model, data)
    solved = testing.staged(mjm, staged, 'mj_referenceConstraint')
    expected = loader.put_data(mjm, solved, model, np.float64)
    np.testing.assert_array_equal(actual.efc_active, expected.efc_active)
    np.testing.assert_array_equal(actual.efc_aref[~expected.efc_active], 0)
    testing.assert_fields({'efc_aref': actual.efc_aref}, {'efc_aref': expected.efc_aref},
                          'constraint_assemble', name, dtype)
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode', ['dense', 'sparse', 'mixed', 'disabled'])
def test_constraints(dtype, mode):
    mjm = testing.model('constraints/constraints.xml')
    mjm.opt.jacobian = (mujoco.mjtJacobian.mjJAC_SPARSE if mode == 'sparse' else mujoco.mjtJacobian.mjJAC_DENSE)
    if mode == 'disabled':
        mjm.opt.disableflags |= DisableBit.EQUALITY
    sources = testing.states(mjm, 7, seed=73)
    sources[0].qvel.fill(0)
    if mode == 'mixed':
        for env, source in enumerate(sources):
            source.eq_active[:] = (np.arange(mjm.neq) + env) % 2
        sources[-1].eq_active.fill(0)
    _reference_compare(mjm, sources, dtype, 'constraints')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotating_sites(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><joint/><geom size=".1"/><body pos=".4 0 0"><joint axis="0 1 0"/><geom size=".1"/>
        <site name="first" pos=".2 .3 .1" quat=".5 .5 -.5 .5"/></body></body>
      <body pos="0 1 0"><joint axis="1 0 0"/><geom size=".1"/>
        <site name="second" pos=".1 -.3 .2" quat=".5 -.5 .5 .5"/></body>
      </worldbody><equality><weld site1="first" site2="second" torquescale="2.5" solref=".2 1"/>
      </equality></mujoco>''')
    sources = testing.states(mjm, 3, seed=17)
    for source in sources:
        source.qpos[:] = [.4, -.6, .7]
        source.qvel[:] *= 3
    _reference_compare(mjm, sources, dtype, '*')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_joint_only_bitwise(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide" solref="-4 -2" solimp=".5 .5 .1 .5 2"/></equality></mujoco>''')
    sources = testing.states(mjm, 3, seed=53)
    result = _reference_compare(mjm, sources, dtype, '*')
    position = np.array([source.qpos for source in sources], dtype=dtype)
    velocity = np.array([source.qvel for source in sources], dtype=dtype)
    original = -4 * velocity - 8 * position
    assert result.efc_aref.shape == original.shape
    assert result.efc_aref.tobytes() == original.tobytes()
    assert result.efc_D.tobytes() == np.ones_like(original).tobytes()


def _slide(dof, tendon):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body>
      <joint name="slide" type="slide" range="-1 1" margin=".125" frictionloss="{dof}"/>
      <geom size=".2" mass="1"/></body></worldbody><tendon>
      <fixed name="cable" frictionloss="{tendon}" solreffriction="-20 -8">
      <joint joint="slide" coef="2"/></fixed></tendon>
      <equality><joint joint1="slide"/></equality></mujoco>''')


def _constraint_assemble_compare(mjm, sources, dtype, name='*'):
    model = loader.put_model(mjm).cast(dtype)
    stages = ('mj_kinematics', 'mj_comPos', 'mj_tendon', 'mj_collision')
    data = loader.put_data(mjm, testing.staged(mjm, sources, *stages), model, dtype)
    for field in assembly.BINDING.writes:
        getattr(data, field).fill(True if field == 'efc_active' else -37)
    result = assembly.run(model, data)
    solved = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_referenceConstraint')
    expected = loader.put_data(mjm, solved, model, np.float64)
    active = expected.efc_active
    np.testing.assert_array_equal(result.efc_active.sum(axis=1), [source.nefc for source in solved])
    np.testing.assert_array_equal(result.efc_active, active)
    fields = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')
    testing.assert_fields({key: getattr(result, key)[active] for key in fields},
                          {key: getattr(expected, key)[active] for key in fields}, 'constraint_assemble', name, dtype)
    np.testing.assert_array_equal(result.efc_aref[~active], 0)
    np.testing.assert_array_equal(result.efc_D[~active], 1 / dtype(1e-15))
    for field in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(getattr(result, field), getattr(expected, field))
    for field in assembly.BINDING.writes:
        np.testing.assert_array_equal(getattr(data, field), True if field == 'efc_active' else -37)
    return result, expected


@pytest.mark.parametrize('dof,tendon,calls', [(.25, 0, 1), (0, .5, 1), (.25, .5, 1), (0, 0, 0)])
def test_friction_dispatch(dof, tendon, calls):
    mjm = _slide(dof, tendon)
    sources = testing.states(mjm, 4, seed=21)
    for source, position in zip(sources, (-1.125, 1.25, .25, -.875), strict=True):
        source.qpos[0] = position
    with patch.object(constraint_friction, 'run', wraps=constraint_friction.run) as spy:
        result, expected = _constraint_assemble_compare(mjm, sources, np.float64)
    assert spy.call_count == calls
    np.testing.assert_array_equal(result.efc_pos_imp, expected.efc_pos - expected.efc_margin)
    params = {ConstraintType.EQUALITY: (mjm.dof_invweight0, mjm.eq_solref, mjm.eq_solimp),
              ConstraintType.LIMIT_JOINT: (mjm.dof_invweight0, mjm.jnt_solref, mjm.jnt_solimp),
              ConstraintType.FRICTION_DOF: (mjm.dof_invweight0, mjm.dof_solref, mjm.dof_solimp),
              ConstraintType.FRICTION_TENDON: (mjm.tendon_invweight0, mjm.tendon_solref_fri, mjm.tendon_solimp_fri)}
    for kind, constants in params.items():
        mask = expected.efc_type == kind
        for field, values in zip(('efc_invweight', 'efc_solref', 'efc_solimp'), constants, strict=True):
            active = expected.efc_active[mask].reshape((-1,) + (1,) * (values.ndim - 1))
            np.testing.assert_array_equal(getattr(result, field)[mask], values[expected.efc_id[mask]] * active)


@pytest.mark.parametrize('cone,dtype', [(mujoco.mjtCone.mjCONE_PYRAMIDAL, np.float32),
                                        (mujoco.mjtCone.mjCONE_ELLIPTIC, np.float64)])
def test_contact_cones(cone, dtype):
    mjm = testing.model('quadratic_frictionloss')
    mjm.opt.cone = cone
    sources = testing.states(mjm, 4, seed=11)
    for source, height in zip(sources, (.004, .008, 1, .002), strict=True):
        source.qpos[2] = height
    result, _ = _constraint_assemble_compare(mjm, sources, dtype, 'quadratic_frictionloss')
    assert np.any(result.efc_active[0] & ~result.efc_active[2])


@pytest.mark.parametrize('disabled', [True, False])
def test_kbi(disabled):
    mjm = _slide(0, 0)
    mjm.opt.timestep = .125
    if disabled:
        mjm.opt.disableflags |= DisableBit.REFSAFE
    model = loader.put_model(mjm)
    ref = np.array([[.125, 2], [-4, -3]], dtype=np.float32)
    imp = np.array([.25, .5, 2, .5, 2], dtype=np.float32)
    pos = np.array([[0, -.5], [1, 1.5], [2, -3]], dtype=np.float32)
    stiffness, damping, impedance = assembly.kbi(model, ref, imp, pos)
    np.testing.assert_array_equal(stiffness, [64 if disabled else 16, 16])
    np.testing.assert_array_equal(damping, [32 if disabled else 16, 6])
    np.testing.assert_array_equal(impedance, [[.25, .28125], [.375, .46875], [.5, .5]])
    assert all(value.dtype == np.float32 for value in (stiffness, damping, impedance))


def test_solimp_clamps():
    model = loader.put_model(_slide(0, 0))
    ref = np.array([0., 0.])
    imp = np.array([[-1., 2., -1., 2., 0.], [1., 0., 2., -2., -1.]])
    _, _, impedance = assembly.kbi(model, ref, imp, np.array([0., 1.]))
    np.testing.assert_array_max_ulp(impedance, [.5, .5], maxulp=1)


def test_finish_preserves_rows_and_weights_inactive():
    model = loader.put_model(_slide(0, 0))
    data = loader.make_data(model, 1, dtype=np.float32)
    data.qvel.fill(3)
    data.efc_J.fill(2)
    data.efc_pos.fill(4)
    data.efc_margin.fill(1)
    data.efc_invweight.fill(.25)
    data.efc_solimp[:] = (.5, .5, 1, .5, 2)
    data.efc_solref[:] = (-2, -1)
    data.efc_active[:, 0] = True
    result = assembly.finish(model, data)
    np.testing.assert_array_equal(result.efc_D, 4)
    np.testing.assert_array_equal(result.efc_aref, np.where(data.efc_active, -24, 0))
    for field in constraint_friction.BINDING.writes:
        assert getattr(result, field) is getattr(data, field)


def test_constraint_disabled():
    mjm = _slide(.25, .5)
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    model = loader.put_model(mjm)
    with patch.object(assembly.ops, 'locate', side_effect=AssertionError):
        result = assembly.run(model, loader.make_data(model, 1))
    assert result.efc_D.shape == result.efc_aref.shape == (1, 0)


def test_reference_missing_family():
    mjm = testing.model('constraints')
    model = loader.put_model(mjm)
    assert 'contact_frictionless' in layout_constraint.families(model)
    data = loader.make_data(model, 1)
    assert assembly.run(model, data).efc_J.shape == data.efc_J.shape
    with patch.dict(registry._PROVIDED, {('reference', 'constraint_contact_frictionless'): None}):
        with pytest.raises(MissingSegment, match='constraint_contact_frictionless'):
            assembly.run(model, data)


def test_internal_import_error():
    model = loader.put_model(_slide(.25, .5))
    error = ModuleNotFoundError(name='internal_dependency')
    with patch.object(assembly.ops, 'locate', side_effect=error), pytest.raises(ModuleNotFoundError) as caught:
        assembly.run(model, loader.make_data(model, 1))
    assert caught.value is error
