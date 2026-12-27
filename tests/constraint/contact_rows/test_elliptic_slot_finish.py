"""Compare complete fixed-slot fields to compact, geom-identified MuJoCo rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from neuron_sim.constraint.contact_rows.elliptic_slot_finish.reference import elliptic_slot_finish

OUTPUTS = ('efc_D', 'efc_aref')


def _model(dtype):
    bodies = ''.join(f'<body pos="{slot} 0 1"><freejoint/><geom name="ball{slot}" size=".25" mass="1"/></body>'
                     for slot in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" condim="{dim}" margin=".015625" '
                    'friction="1 .5 .25 .125 .0625"/>' for slot, dim in enumerate((3, 4, 6, 6)))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic" jacobian="dense" impratio="4"
      timestep=".001953125"/><default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="floor" type="plane" size="5 2 .25"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    mjm.pair_solref[:] = np.array([[.021 + .01 * slot, .8 + slot / 8] for slot in range(4)], dtype=dtype)
    mjm.pair_solimp[:] = np.array([[.48 + .07 * slot, .87, .052, .45, 2] for slot in range(4)], dtype=dtype)
    mjm.pair_solreffriction[:2] = np.array([.082, .72], dtype=dtype)
    return mjm


def _solve(mjm, layouts, dtype, stationary=False):
    sources = []
    for slots in layouts:
        source = mujoco.MjData(mjm)
        source.qpos.reshape(-1, 7)[list(slots), 2] = .2421875
        if not stationary:
            source.qvel[:] = np.linspace(-.63, .92, mjm.nv).astype(dtype)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == len(slots) and source.nefc == sum(source.contact.dim)
        sources.append(source)
    return sources


def _contacts(mjm, source, layout):
    for record, contact in enumerate(source.contact):
        slot, = np.flatnonzero((mjm.pair_geom1 == contact.geom[0]) & (mjm.pair_geom2 == contact.geom[1]))
        axes = np.arange(contact.dim)
        src = contact.efc_address + axes
        np.testing.assert_array_equal(source.efc_id[src], record)
        yield slot, contact, src, layout.contact_efc_address[slot] + axes


def _freeze(mjm, model, sources, dtype):
    data = loader.make_data(model, len(sources), dtype)
    layout = layout_constraint.make_constraint_layout(model)
    data.efc_id[:], data.efc_type[:] = layout.efc_id, layout.efc_type
    mapping = []
    for env, source in enumerate(sources):
        slots = []
        data.qvel[env] = source.qvel
        for slot, contact, src, dest in _contacts(mjm, source, layout):
            slots.append(slot)
            data.contact_cand[env, slot] = slot
            data.contact_solreffriction[env, slot] = contact.solreffriction
            data.efc_active[env, dest] = True
            data.efc_J[env, dest] = source.efc_J.reshape(-1, model.nv)[src]
            data.efc_pos[env, dest] = source.efc_pos[src]
            data.efc_margin[env, dest] = source.efc_margin[src]
            data.efc_pos_imp[env, dest] = contact.dist - contact.includemargin
            weight = model.body_invweight0[model.geom_bodyid[contact.geom], 0].sum()
            data.efc_invweight[env, dest[0]] = weight
            friction = contact.friction[:contact.dim - 1]
            data.efc_invweight[env, dest[1:]] = weight / mjm.opt.impratio * (friction[0] / friction)**2
        mapping.append(slots)
    compact = [np.stack([getattr(source.contact, key) for source in sources]).astype(dtype)
               for key in ('solref', 'solimp')]
    ref, imp = scatter_contact_solver_params(*compact, np.array(mapping, dtype=int),
                                             data.contact_solref, data.contact_solimp)
    return data.replace(contact_solref=ref, contact_solimp=imp)


def _check(mjm, model, actual, sources, dtype):
    expected = {key: np.full(actual.efc_active.shape, 1 / dtype(1e-15) if key == 'efc_D' else 0, np.float64)
                for key in OUTPUTS}
    for env, source in enumerate(sources):
        for _, _, src, dest in _contacts(mjm, source, layout_constraint.make_constraint_layout(model)):
            for key in OUTPUTS:
                expected[key][env, dest] = getattr(source, key)[src]
    testing.assert_fields({key: getattr(actual, key) for key in OUTPUTS}, expected, 'constraint_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('layouts', [((0, 2),), ((0, 2), (1, 3))], ids=['single', 'batched'])
@pytest.mark.parametrize('change', ['baseline', 'solref', 'solimp'])
def test_slot_finish(dtype, layouts, change):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = _solve(mjm, layouts, dtype)
    rows = _freeze(mjm, model, sources, dtype)
    before = elliptic_slot_finish(model, rows)
    _check(mjm, model, before, sources, dtype)
    if change == 'baseline':
        return

    slots = np.array([second for _, second in layouts])
    value = np.array([.081, 1.35] if change == 'solref' else [.32, .78, .064, .56, 3], dtype=dtype)
    getattr(mjm, 'pair_' + change)[slots] = value
    field = 'contact_' + change
    params = getattr(rows, field).copy()
    params[np.arange(rows.nenv), slots] = value
    after = elliptic_slot_finish(model, rows.replace(**{field: params}))
    _check(mjm, model, after, _solve(mjm, layouts, dtype), dtype)
    target = rows.efc_active & (rows.efc_id == slots[:, None])
    for key in OUTPUTS:
        old, new = getattr(before, key), getattr(after, key)
        np.testing.assert_array_equal(old[~target], new[~target])
        if change == 'solref' and key == 'efc_D':
            np.testing.assert_array_equal(old[target], new[target])
        else:
            assert np.all(old[target] != new[target]), key


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slots', [(), (0, 1, 2, 3)], ids=['empty', 'full'])
def test_stationary(dtype, slots):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = _solve(mjm, (slots,), dtype, stationary=True)
    _check(mjm, model, elliptic_slot_finish(model, _freeze(mjm, model, sources, dtype)), sources, dtype)


def _kernel_check(kernel, mjm, model, rows, sources):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        actual = kernel.simulate(rows)
    numpy_ref = elliptic_slot_finish(model, rows)
    _testing.assert_kernel_fields('constraint_assemble', '*', {key: getattr(actual, key) for key in kernel.writes},
                                  {key: getattr(numpy_ref, key) for key in kernel.writes})
    _check(mjm, model, actual, sources, np.float32)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize(('size', 'change'), [(1, 'solref'), (2, 'solimp'), (129, 'solreffriction')])
def test_kernel_slot_finish(size, change):
    """The kernel against the reference finish and MuJoCo, before and after the second slot's parameters change."""
    from neuron_sim.constraint.contact_rows.elliptic_slot_finish import kernel as kernel_module

    dtype = np.float32
    layouts = tuple(((0, 2), (1, 3))[env % 2] for env in range(size))
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = _solve(mjm, layouts, dtype)
    rows = _freeze(mjm, model, sources, dtype)
    kernel = kernel_module.build(model, G=2 if size > 128 else 1)
    before = _kernel_check(kernel, mjm, model, rows, sources)

    slots = np.array([second for _, second in layouts])
    value = {'solref': [.081, 1.35], 'solimp': [.32, .78, .064, .56, 3], 'solreffriction': [.093, .61]}[change]
    value = np.array(value, dtype=dtype)
    getattr(mjm, 'pair_' + change)[slots] = value
    field = 'contact_' + change
    params = getattr(rows, field).copy()
    params[np.arange(rows.nenv), slots] = value
    after = _kernel_check(kernel, mjm, model, rows.replace(**{field: params}), _solve(mjm, layouts, dtype))
    target = rows.efc_active & (rows.efc_id == slots[:, None])
    if change == 'solreffriction':
        layout = layout_constraint.make_constraint_layout(model)
        target &= np.arange(rows.efc_active.shape[1]) != layout.contact_efc_address[slots][:, None]
    for key in OUTPUTS:
        old, new = getattr(before, key), getattr(after, key)
        np.testing.assert_array_equal(old[~target], new[~target])
        if change != 'solimp' and key == 'efc_D':
            np.testing.assert_array_equal(old[target], new[target])
        else:
            assert np.all(old[target] != new[target]), key


@pytest.mark.simulator
@pytest.mark.parametrize('slots', [(), (0, 1, 2, 3)], ids=['empty', 'full'])
def test_kernel_stationary(slots):
    from neuron_sim.constraint.contact_rows.elliptic_slot_finish import kernel as kernel_module

    mjm = _model(np.float32)
    model = loader.put_model(mjm).cast(np.float32)
    sources = _solve(mjm, (slots,), np.float32, stationary=True)
    rows = _freeze(mjm, model, sources, np.float32)
    _kernel_check(kernel_module.build(model), mjm, model, rows, sources)
