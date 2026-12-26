"""Compare fixed pre-finish rows against independent C constraint outputs.

Replay the reference finish rows and compare both executions of the fixed-slot finish.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_efc_jac import compile_program

OUTPUTS = ('efc_D', 'efc_aref')


def _model(dtype):
    bodies = ''.join(f'<body pos="{slot} 0 .125"><joint type="slide" axis="0 0 1" range="-1 1"/>'
                     f'<geom name="ball{slot}" size=".125" mass="1"/></body>' for slot in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" condim="1" margin=".00390625"/>' for slot in range(4))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense" timestep=".001953125"/>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="floor" type="plane" size="4 1 .125"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    mjm.pair_solref[:] = np.array([[.021, .7], [.026, .8], [.031, .9], [.036, 1.1]], dtype=dtype)
    mjm.pair_solimp[:] = np.array([[.51 + slot*.06, .85 + slot*.02, .04, .45, 2] for slot in range(4)], dtype=dtype)
    return mjm


def _solve(mjm, dtype, layouts, stationary=False):
    sources = []
    for slots in layouts:
        source = mujoco.MjData(mjm)
        source.qpos[:] = .25
        source.qpos[list(slots)] = -np.arange(1, len(slots) + 1, dtype=dtype) / 128
        if not stationary:
            source.qvel[:] = np.array([.13, -.24, .32, -.41], dtype=dtype)
        mujoco.mj_forward(mjm, source)
        assert source.nefc == source.ncon == len(slots)
        np.testing.assert_array_equal(source.contact.geom[:, 1], mjm.pair_geom2[list(slots)])
        sources.append(source)
    return sources


def _check(actual, sources, layouts, dtype):
    for env, slots in enumerate(layouts):
        source = sources[env]
        for record, slot in enumerate(slots):
            row, = np.flatnonzero(actual.efc_active[env] & (actual.efc_type[env] == ConstraintType.CONTACT_FRICTIONLESS)
                                  & (actual.efc_id[env] == slot))
            address = source.contact[record].efc_address
            assert source.efc_id[address] == record and source.efc_type[address] == ConstraintType.CONTACT_FRICTIONLESS
            testing.assert_fields({key: getattr(actual, key)[env, row] for key in OUTPUTS},
                                  {key: getattr(source, key)[address] for key in OUTPUTS},
                                  'constraint_assemble', dtype=dtype)


def _freeze(model, sources, layouts, dtype):
    rows = loader.make_data(model, len(sources), dtype)
    layout = layout_constraint.make_constraint_layout(model)
    rows.efc_type[:] = layout.efc_type
    rows.efc_id[:] = layout.efc_id
    for env, (source, slots) in enumerate(zip(sources, layouts, strict=True)):
        dest = layout.contact_efc_address[list(slots)]
        address = source.contact.efc_address
        rows.qvel[env] = source.qvel
        rows.efc_active[env, dest] = True
        rows.efc_J[env, dest] = source.efc_J.reshape(-1, model.nv)[address]
        rows.efc_pos[env, dest] = source.efc_pos[address]
        rows.efc_margin[env, dest] = source.efc_margin[address]
        rows.efc_pos_imp[env, dest] = source.efc_pos[address] - source.efc_margin[address]
        rows.efc_invweight[env, dest] = model.body_invweight0[model.geom_bodyid[source.contact.geom], 0].sum(axis=1)
        rows.contact_cand[env, list(slots)] = slots
    packed = [np.array([getattr(source.contact, field) for source in sources], dtype=dtype)
              for field in ('solref', 'solimp')]
    solref, solimp = scatter_contact_solver_params(*packed, np.asarray(layouts, dtype=np.int32),
                                                   rows.contact_solref, rows.contact_solimp)
    return rows.replace(contact_solref=solref, contact_solimp=solimp)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('layouts', [((0, 2),), ((1, 3),), ((0, 2), (1, 3))], ids=['first', 'second', 'mixed'])
@pytest.mark.parametrize('changed', ['solref', 'solimp'])
def test_slot_finish(dtype, layouts, changed):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = _solve(mjm, dtype, layouts)
    rows = _freeze(model, sources, layouts, dtype)
    before = frictionless_slot_finish(model, rows)
    _check(before, sources, layouts, dtype)

    slots = [last for _, last in layouts]
    value = np.array([.059, 1.3] if changed == 'solref' else [.42, .78, .055, .6, 3], dtype=dtype)
    getattr(mjm, 'pair_' + changed)[slots] = value
    field = 'contact_' + changed
    params = getattr(rows, field).copy()
    params[np.arange(rows.nenv), slots] = value
    after = frictionless_slot_finish(model, rows.replace(**{field: params}))
    _check(after, _solve(mjm, dtype, layouts), layouts, dtype)

    target = rows.efc_active & (rows.efc_id == np.asarray(slots)[:, None])
    for key in OUTPUTS:
        old, new = getattr(before, key), getattr(after, key)
        np.testing.assert_array_equal(old[~target], new[~target])
        if changed == 'solref' and key == 'efc_D':
            np.testing.assert_array_equal(old[target], new[target])
        else:
            assert np.all(old[target] != new[target]), key


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slots', [(), (0, 1, 2, 3)], ids=['empty', 'full'])
def test_stationary_slots(dtype, slots):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layouts = (slots,)
    sources = _solve(mjm, dtype, layouts, stationary=True)
    rows = _freeze(model, sources, layouts, dtype)
    actual = frictionless_slot_finish(model, rows)
    _check(actual, sources, layouts, dtype)
    np.testing.assert_array_equal(actual.efc_aref[~rows.efc_active], 0)
    np.testing.assert_array_equal(actual.efc_D[~rows.efc_active], 1 / dtype(1e-15))


def _execute(kernel, rows, backend, path):
    from tests.support import kernel_contract_checks as _testing

    if backend == 'sim':
        with _testing.simulator_only():
            return kernel.simulate(rows)
    batches = [compile_program(kernel, args, path / str(index))[0]
               for index, args in enumerate(kernel.batches(rows))]
    outputs = {name: np.concatenate([batch[col].reshape(128 * kernel.G, -1) for batch in batches])
               for col, name in enumerate(kernel.writes)}
    return rows.replace(**{name: values[:rows.nenv] for name, values in outputs.items()})


def _kernel_check(kernel, model, rows, sources, layouts, backend, path):
    from tests.support import kernel_contract_checks as _testing

    actual = _execute(kernel, rows, backend, path)
    numpy_ref = frictionless_slot_finish(model, rows)
    _testing.assert_kernel_fields('constraint_assemble', '*', {key: getattr(actual, key) for key in kernel.writes},
                                  {key: getattr(numpy_ref, key) for key in kernel.writes})
    _check(actual, sources, layouts, np.float32)
    return actual


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('size', 'changed'), [(1, 'solref'), (2, 'solimp'), (129, 'both')])
def test_runtime_slot_finish(backend, size, changed, tmp_path):
    from neuron_sim.constraint.contact_rows.frictionless_slot_finish import kernel as kernel_module

    dtype = np.float32
    layouts = tuple(((0, 2), (1, 3))[env % 2] for env in range(size)) if size != 1 else ((0, 1, 2),)
    swaps = tuple(slots[-2:] for slots in layouts)
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = _solve(mjm, dtype, layouts)
    rows = _freeze(model, sources, layouts, dtype)
    rows.efc_id[~rows.efc_active] = -100
    rows.efc_type[:, 0] = ConstraintType.LIMIT_JOINT
    rows.efc_active[:, 0] = True
    rows.efc_invweight[:, 0] = .75
    rows.efc_solimp[:, 0] = [.4, .8, .03, .5, 2]
    rows.efc_solref[:, 0] = [.03, 1.2]
    rows.efc_pos[:, 0] = -.02
    for field in (*kernel_module.BINDING.reads, *kernel_module.BINDING.writes):
        if field.startswith('efc_'):
            array = getattr(rows, field)
            array[1::2] = np.roll(array[1::2], -1, axis=1)
    kernel = kernel_module.build(model, G=2 if size > 128 else 1)
    target = (rows.efc_active & (rows.efc_type == ConstraintType.CONTACT_FRICTIONLESS)
              & (rows.efc_id[:, :, None] == np.asarray(swaps)[:, None, :]).any(axis=2))

    before = _kernel_check(kernel, model, rows, sources, layouts, backend, tmp_path / 'original')
    updates = {}
    for param in ('solref', 'solimp') if changed == 'both' else (changed,):
        pair_table = getattr(mjm, 'pair_' + param)
        for first, second in set(swaps):
            pair_table[[first, second]] = pair_table[[second, first]]
        name = 'contact_' + param
        table = getattr(rows, name).copy()
        for env, (first, second) in enumerate(swaps):
            table[env, [first, second]] = table[env, [second, first]]
        updates[name] = table
    after = _kernel_check(kernel, model, rows.replace(**updates), _solve(mjm, dtype, layouts), layouts, backend,
                          tmp_path / 'swapped')
    for key in kernel.writes:
        old, new = getattr(before, key), getattr(after, key)
        np.testing.assert_array_equal(old[~target], new[~target])
        if key == 'efc_D' and changed == 'solref':
            np.testing.assert_array_equal(old[target], new[target])
        else:
            assert np.all(old[target] != new[target]), key


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_empty_and_full(backend, tmp_path):
    from neuron_sim.constraint.contact_rows.frictionless_slot_finish import kernel as kernel_module

    mjm = _model(np.float32)
    model = loader.put_model(mjm).cast(np.float32)
    full = tuple(range(4))
    sources = _solve(mjm, np.float32, (full, full), stationary=True)
    rows = _freeze(model, sources, (full, full), np.float32)
    sources[:1] = _solve(mjm, np.float32, ((),), stationary=True)
    for name in kernel_module.BINDING.reads:
        getattr(rows, name)[0] = 0
    actual = _kernel_check(kernel_module.build(model), model, rows, sources, ((), full), backend, tmp_path)
    np.testing.assert_array_equal(actual.efc_aref[0], 0)
    np.testing.assert_array_equal(actual.efc_D[0], 1 / np.float32(1e-15))
