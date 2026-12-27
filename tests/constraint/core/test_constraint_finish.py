"""Replay pre-finish packets through the standalone constraint-finish binding."""

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble.reference import finish as reference_finish
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.types import ConstraintType, DisableBit
from tests.constraint.core import test_constraint_finish_replay as replay
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import fixtures as testing


def compiled_result(kernel, data, path):
    args, = kernel.batches(data)
    outputs, _, _ = compile_program(kernel, args, path)
    return data.replace(**{name: output.reshape(128 * kernel.G, -1)[:data.nenv]
                           for name, output in zip(replay.OUTPUTS, outputs, strict=True)})


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('freeze') / 'rows.npz'
    replay.freeze(path, np.float32)
    return replay.rebuild(path)


@pytest.fixture(scope='module', params=[pytest.param('sim', marks=pytest.mark.simulator),
                                        pytest.param('compiled', marks=pytest.mark.compiled)])
def result(packet, request, tmp_path_factory):
    from neuron_sim.constraint.core import constraint_finish as finish
    from tests.support import kernel_contract_checks as _testing

    model, data, reference = packet
    kernel = finish.build(model)
    if request.param == 'sim':
        with _testing.simulator_only():
            actual = kernel.simulate(data)
    else:
        actual = compiled_result(kernel, data, tmp_path_factory.mktemp('trn2'))
    numpy_ref = reference_finish(model, data)
    _testing.assert_kernel_fields('constraint_assemble', '*', {name: getattr(actual, name) for name in replay.OUTPUTS},
                                  {name: getattr(numpy_ref, name) for name in replay.OUTPUTS})
    return actual


@pytest.mark.parametrize('kind', [ConstraintType.EQUALITY, ConstraintType.FRICTION_DOF,
                                  ConstraintType.FRICTION_TENDON, ConstraintType.LIMIT_JOINT])
def test_active_rows(packet, result, kind):
    _, data, reference = packet
    active = data.efc_active & (data.efc_type == kind)
    assert active.any()
    replay.check(result, reference, active)


def test_padding(packet, result):
    _, data, _ = packet
    inactive = ~data.efc_active
    assert inactive.any() and np.any(inactive[0] != inactive[1])
    np.testing.assert_array_equal(result.efc_D[inactive], 1 / np.float32(1e-15))
    np.testing.assert_array_equal(result.efc_aref[inactive], 0)


@pytest.mark.parametrize('field', replay.OUTPUTS)
def test_swapped_friction(packet, result, field):
    _, data, reference = packet
    slots = []
    for kind in (ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON):
        slot, = np.flatnonzero(data.efc_active[0] & (data.efc_type[0] == kind))
        slots.append(slot)
    replay.check(result, reference, data.efc_active)
    wrong = getattr(result, field).copy()
    wrong[0, slots] = wrong[0, slots[::-1]]
    with pytest.raises(AssertionError, match=f'^{field}: '):
        replay.check(result.replace(**{field: wrong}), reference, data.efc_active)


@pytest.mark.simulator
@pytest.mark.parametrize('size,group', [(1, 1), (129, 2)])
def test_batch_sizes(packet, size, group):
    from neuron_sim.constraint.core import constraint_finish as finish
    from tests.support import kernel_contract_checks as _testing

    model, source, reference = packet
    indices = np.arange(size) % source.nenv
    data = loader.make_data(model, size, np.float32).replace(**{
        name: getattr(source, name)[indices] for name in replay.INPUTS})
    kernel = finish.build(model, group)
    with _testing.simulator_only():
        actual = kernel.simulate(data)
    replay.check(actual, {name: value[indices] for name, value in reference.items()}, data.efc_active)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('refsafe', [True, False])
def test_supplied_row_parameters(refsafe, tmp_path):
    from neuron_sim.constraint.core import constraint_finish as finish
    from tests.support import kernel_contract_checks as _testing

    source = testing.model('pendula')
    if not refsafe:
        source.opt.disableflags |= DisableBit.REFSAFE
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, 4, np.float32)
    rng = np.random.default_rng(133)
    for name in ('qvel', 'efc_J', 'efc_pos', 'efc_margin'):
        value = getattr(data, name)
        value[:] = rng.normal(size=value.shape)
    data.efc_solref[:] = np.array([(.001, 2), (-4, -3), (-.5, 2), (.1, -.2)])[:, None, :]
    data.efc_solimp[:] = (.25, .8, 2., .375, 1.75)
    data.efc_solimp[:, ::4, 2] = 0
    data.efc_solimp[:, 1::4] = (-1., 2., 2., 1.2, .5)
    data.efc_pos_imp[:] = rng.uniform(-3., 3., size=data.efc_pos_imp.shape)
    data.efc_active[:, ::2] = True
    data.efc_invweight[:] = 2.
    expected = reference_finish(model, data)
    kernel = finish.build(model, G=2)
    with _testing.simulator_only():
        simulated = kernel.simulate(data)
    for actual in (simulated, compiled_result(kernel, data, tmp_path)):
        _testing.assert_kernel_fields('constraint_assemble', 'pendula',
                                      {name: getattr(actual, name) for name in replay.OUTPUTS},
                                      {name: getattr(expected, name) for name in replay.OUTPUTS})


@pytest.mark.simulator
def test_no_rows():
    from neuron_sim.constraint.core import constraint_finish as finish
    from tests.support import kernel_contract_checks as _testing

    source = testing.model('pendula')
    source.opt.disableflags |= DisableBit.CONSTRAINT
    model = loader.put_model(source)
    data = loader.make_data(model, 3, np.float32)
    with _testing.simulator_only(launch=False):  # constraints disabled: every efc output is empty, no work
        actual = finish.build(model).simulate(data)
    for name in replay.OUTPUTS:
        assert getattr(actual, name).shape == (3, 0)


@pytest.fixture(scope='module', params=[1, 7, 129], ids=lambda size: f'env{size}')
def packets(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp('finish')
    source = folder / 'rows.npz'
    replay.freeze(source, np.float32)
    cases = []
    with np.load(source, allow_pickle=False) as rows:
        for offset in (0, 2):
            indices = (np.arange(request.param) + offset) % len(rows['qvel'])
            inputs = folder / f'call{offset}.npz'
            answers = folder / f'c{offset}.npz'
            np.savez(inputs, mjb=rows['mjb'], **{name: rows[name][indices] for name in replay.INPUTS})
            np.savez(answers, **{name: rows[name][indices] for name in replay.OUTPUTS})
            cases.append((inputs, answers))
    return cases


def load_call(path):
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'mjb', *replay.INPUTS}
        mjm = mujoco.MjModel.from_binary_path('slide.mjb', assets={'slide.mjb': packet['mjb'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        data = loader.make_data(model, len(packet['qvel']), np.float32).replace(
            **{name: packet[name] for name in replay.INPUTS})
    slots = layout_constraint.make_constraint_layout(model)
    for name in ('efc_type', 'efc_id'):
        identity = getattr(data, name)
        np.testing.assert_array_equal(identity, np.broadcast_to(getattr(slots, name), identity.shape))
    data.efc_D.fill(-701)
    data.efc_aref.fill(903)
    return model, data


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_finish_replay(packets, level, tmp_path):
    from neuron_sim.constraint.core import constraint_finish as finish
    from tests.support import kernel_contract_checks as _testing

    previous = None
    for index, (inputs, answers) in enumerate(packets):
        model, data = load_call(inputs)
        kernel = finish.build(model, G=(data.nenv + 127) // 128)
        if level == 'nki':
            with _testing.simulator_only():
                actual = kernel.simulate(data)
        else:
            actual = compiled_result(kernel, data, tmp_path / f'case{index}')

        with np.load(answers, allow_pickle=False) as reference:
            active = data.efc_active
            witness = active[0] & (data.efc_type[0] == ConstraintType.EQUALITY)
            assert witness.sum() == 1
            for field in replay.OUTPUTS:
                assert np.all(reference[field][0, witness] != 0)
            replay.check(actual, reference, active)
            np.testing.assert_array_equal(actual.efc_D[~active], 1 / np.float32(1e-15))
            np.testing.assert_array_equal(actual.efc_aref[~active], 0)

            for field in replay.OUTPUTS:
                with pytest.raises(AssertionError, match=f'^{field}: '):
                    replay.check(actual.replace(**{field: getattr(data, field)}), reference, active)
                if previous is not None:
                    witness_mask = np.zeros_like(active)
                    witness_mask[0] = witness
                    with pytest.raises(AssertionError, match=f'^{field}: '):
                        replay.check(actual.replace(**{field: getattr(previous, field)}), reference, witness_mask)
        previous = actual
