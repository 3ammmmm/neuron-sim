"""Check friction rows against MuJoCo, independently of other row families.

Replay the isolated friction segment, including the rows it must preserve.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_friction import reference as numpy_ref
from neuron_sim.constraint.core.constraint_friction import static
from neuron_sim.constraint.core.constraint_friction.reference import run
from neuron_sim.constraint.core.constraint_friction.static import BINDING, STAGES
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType, DisableBit
from tests.constraint.core.test_constraint_assemble import _slide
from tests.support import fixtures as testing
from tests.support.compiled import fresh

FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_active',
          'efc_pos_imp', 'efc_invweight', 'efc_solref', 'efc_solimp')
CASES = {'both': (.25, .5, 129), 'dof': (.25, 0, 1), 'tendon': (0, .5, 7)}
KINDS = {'dof': ConstraintType.FRICTION_DOF, 'tendon': ConstraintType.FRICTION_TENDON}
SEGMENT = 'constraint_friction'
MODELS = ('constraints', 'quadratic_frictionloss')


def row_map(model, case):
    info = layout_constraint.make_constraint_layout(model)
    rows = {family: np.flatnonzero(info.efc_type == kind) for family, kind in KINDS.items()}
    fixed = {'both': ([1], [2]), 'dof': ([1], []), 'tendon': ([], [1])}
    for (family, indices), slots in zip(rows.items(), fixed[case], strict=True):
        np.testing.assert_array_equal(indices, slots, err_msg=family)
        np.testing.assert_array_equal(info.efc_id[indices], np.zeros(len(indices), np.int32))
    return rows


def freeze(path, case):
    dof, tendon, nenv = CASES[case]
    mjm = _slide(dof, tendon)
    model = loader.put_model(mjm).cast(np.float32)
    rows = row_map(model, case)
    sources = testing.states(mjm, 4, seed=21)
    for source, position in zip(sources, (-1.125, 1.25, .25, -.875), strict=True):
        source.qpos[0] = position
    staged = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, [staged[index % 4] for index in range(nenv)], model, np.float32)
    assert set(BINDING.writes) == set(FIELDS) and set(BINDING.reads) == {'ten_J', *FIELDS}
    for number, name in enumerate(FIELDS):
        array = getattr(data, name)
        if name == 'efc_active':
            array.fill(False)
        else:
            array[:] = -100 * (number + 1) - np.arange(array.size).reshape(array.shape)
    inputs = {name: getattr(data, name).copy() for name in BINDING.reads}
    expected = {name: inputs[name].copy() for name in FIELDS}
    for family, indices in rows.items():
        for row in indices:
            is_dof = family == 'dof'
            expected['efc_J'][:, row] = 1 if is_dof else mjm.wrap_prm[0]
            expected['efc_active'][:, row] = True
            expected['efc_frictionloss'][:, row] = dof if is_dof else tendon
            expected['efc_invweight'][:, row] = (mjm.dof_invweight0 if is_dof else mjm.tendon_invweight0)[0]
            expected['efc_solref'][:, row] = (mjm.dof_solref if is_dof else mjm.tendon_solref_fri)[0]
            expected['efc_solimp'][:, row] = (mjm.dof_solimp if is_dof else mjm.tendon_solimp_fri)[0]
            for name in ('efc_pos', 'efc_margin', 'efc_pos_imp'):
                expected[name][:, row] = 0
    reference = numpy_ref.run(model, data)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(reference, name), expected[name], strict=True, err_msg=name)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    np.savez_compressed(path, case=case, model=binary, **{f'rows_{key}': value for key, value in rows.items()},
                        **{f'in_{key}': value for key, value in inputs.items()},
                        **{f'out_{key}': value for key, value in expected.items()})


def restore(path):
    with np.load(path, allow_pickle=False) as packet:
        case = packet['case'].item()
        mjm = mujoco.MjModel.from_binary_path('slide.mjb', assets={'slide.mjb': packet['model'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        for family, rows in row_map(model, case).items():
            np.testing.assert_array_equal(packet[f'rows_{family}'], rows, strict=True)
        inputs = {name: packet[f'in_{name}'] for name in BINDING.reads}
        data = loader.make_data(model, len(inputs['ten_J']), np.float32).replace(**inputs)
        return model, data, {name: packet[f'out_{name}'] for name in FIELDS}


def compiled(kernel, data, folder):
    compiler = fresh()
    chunks = {name: [] for name in FIELDS}
    for index, batch in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder / f'batch{index}'),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            host = getattr(data, name)
            assert tile.shape == (128, 1, host.shape[1], host.shape[2] if host.ndim == 3 else 1)
            assert tile.dtype == np.float32
            if name == 'efc_active':
                assert np.isin(tile, (0, 1)).all()
            chunks[name].append(tile.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


@pytest.fixture(scope='module', params=CASES)
def packet(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('friction') / f'{request.param}.npz'
    freeze(path, request.param)
    return path


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(packet, backend, tmp_path):
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction
    from tests.support import kernel_contract_checks as _testing

    model, data, expected = restore(packet)
    kernel = constraint_friction.build(model, G=1)
    assert kernel.segment == BINDING.segment == 'constraint_friction'
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    if backend == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in kernel.writes}
    else:
        actual = compiled(kernel, data, tmp_path)
    _testing.assert_kernel_fields(kernel.segment, 'slide', actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('family', KINDS)
@pytest.mark.parametrize('fault', ['omit', 'move'])
def test_reject_wrong_row(tmp_path, family, fault):
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / 'both.npz'
    freeze(path, 'both')
    model, data, expected = restore(path)
    rows = row_map(model, 'both')
    source, = rows[family]
    destination, = rows['tendon' if family == 'dof' else 'dof']
    wrong = {name: value.copy() for name, value in expected.items()}
    for name, value in wrong.items():
        if fault == 'move':
            value[:, destination] = value[:, source]
        value[:, source] = getattr(data, name)[:, source]
    with pytest.raises(AssertionError, match='efc_J:'):
        _testing.assert_kernel_fields(BINDING.segment, 'slide', wrong, expected)


@pytest.mark.simulator
def test_binding():
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction

    assert constraint_friction.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 1), (7, 4)])
def test_against_reference(model, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, model, nenv, group, 42)


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
def test_padding(model):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, model)


def _populate(data):
    rng = np.random.default_rng(19)
    for name in static.BINDING.reads:
        field = getattr(data, name)
        if name == 'efc_active':
            field[:] = rng.integers(2, size=field.shape)
        else:
            field[:] = rng.standard_normal(field.shape, dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('mode,nenv', [('tendon', 128), ('tendon', 256), ('disabled', 129), ('empty', 1)])
def test_family_selection(mode, nenv):
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('<mujoco/>') if mode == 'empty' else testing.model('constraints')
    if mode != 'empty':
        mjm.dof_frictionloss[:] = 0
        mjm.tendon_frictionloss[:] = [0, .25] if mode == 'tendon' else 0
    model = loader.put_model(mjm)
    data = loader.make_data(model, nenv, dtype=np.float32)
    _populate(data)
    original = {name: getattr(data, name).copy() for name in static.BINDING.reads}
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only(launch=mode != 'empty'):  # <mujoco/>: no rows and no dofs, no work
        actual = constraint_friction.build(model).simulate(data)
    for name in original:
        np.testing.assert_array_equal(getattr(data, name), original[name])
    for name in static.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.simulator
@pytest.mark.parametrize('model', MODELS)
def test_capacity(model):
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    peak = _testing.check_capacity(SEGMENT, model, 1)
    assert _testing.check_capacity(SEGMENT, model, 4) == 4 * peak
    with pytest.raises(_conv.CapacityError, match=r'nv=.*212984'):
        constraint_friction.build(loader.put_model(testing.model(model)), _conv.CAPACITY // peak + 1)


@pytest.mark.compiled
@pytest.mark.parametrize('model', MODELS)
def test_compiles(model):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, model) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_compiled_fields(name, group, tmp_path):
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 51)
    _populate(data)
    expected = numpy_ref.run(model, data)
    kernel = constraint_friction.build(model, group)
    compiler = fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    with _testing.simulator_only():
        simulated = kernel.simulate(data)
    for field, physical in zip(kernel.output_names, outputs, strict=True):
        reference = getattr(expected, field)
        actual = physical.reshape(128 * group, *physical.shape[2:])[:data.nenv].reshape(reference.shape)
        np.testing.assert_array_equal(actual, reference, err_msg=field)
        np.testing.assert_array_equal(getattr(simulated, field), reference, err_msg=field)


@pytest.mark.parametrize("name,mode,nenv,dtype", [
    ("constraints", "both", 7, np.float64),
    ("constraints", "tendon", 7, np.float32),
    ("quadratic_frictionloss", "dof", 1, np.float32),
])
def test_constraints(name, mode, nenv, dtype):
    mjm = testing.model(name)
    if mode == "tendon":
        mjm.dof_frictionloss[:] = 0
        mjm.tendon_frictionloss[:] = [0, .25]
    if mjm.ntendon:
        mjm.tendon_solref_fri[:, 0] = .037
        mjm.tendon_solimp_fri[:, 0] = .77
    m = loader.put_model(mjm).cast(dtype)
    sources = testing.states(mjm, nenv, seed=6)
    sources[0].qvel[:] = 0
    ref = loader.put_data(mjm, testing.staged(mjm, sources, "mj_fwdPosition"), m, dtype)
    layout = make_constraint_layout(m)
    rows = np.isin(layout.efc_type, (ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON))
    assert rows.sum() == np.count_nonzero(mjm.dof_frictionloss) + np.count_nonzero(mjm.tendon_frictionloss) > 0
    initial = {key: np.full_like(getattr(ref, key), False if key == "efc_active" else -3) for key in BINDING.writes}
    data = ref.replace(**initial)
    result = run(m, data)
    for key, value in initial.items():
        np.testing.assert_array_equal(value, False if key == "efc_active" else -3)
        np.testing.assert_array_equal(getattr(result, key)[:, ~rows], value[:, ~rows])
    keys = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({key: getattr(result, key)[:, rows] for key in keys},
                          {key: getattr(ref, key)[:, rows] for key in keys}, BINDING.segment, name, dtype)
    np.testing.assert_array_equal(result.efc_pos_imp[:, rows], 0)
    for kind, constants in ((ConstraintType.FRICTION_DOF, (mjm.dof_invweight0, mjm.dof_solref, mjm.dof_solimp)),
                            (ConstraintType.FRICTION_TENDON, (mjm.tendon_invweight0, mjm.tendon_solref_fri,
                                                              mjm.tendon_solimp_fri))):
        mask = layout.efc_type == kind
        for field, constant in zip(("efc_invweight", "efc_solref", "efc_solimp"), constants, strict=True):
            actual = getattr(result, field)[:, mask]
            expected = constant[layout.efc_id[mask]].astype(dtype)
            np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
    if mode == "tendon":
        ten_J = np.arange(data.ten_J.size, dtype=dtype).reshape(data.ten_J.shape)
        changed = run(m, data.replace(ten_J=ten_J))
        np.testing.assert_array_equal(changed.efc_J[:, rows], ten_J[:, 1:2])


@pytest.mark.parametrize("flag", [DisableBit.FRICTIONLOSS, DisableBit.CONSTRAINT, 0])
def test_disable_frictionloss(flag):
    mjm = testing.model("constraints")
    mjm.opt.disableflags |= flag
    if not flag:
        mjm.dof_frictionloss[:] = 0
        mjm.tendon_frictionloss[:] = 0
    m = loader.put_model(mjm)
    data = loader.make_data(m, 1)
    assert make_constraint_layout(m).nf == 0
    assert run(m, data) is data
