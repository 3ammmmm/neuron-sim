"""Exercise random-material observations through the actual draw, override and row adapters."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.contact.material.material_response_step import static as contract
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.material.material_override_step import reference as material_override_step
from neuron_sim.contact.material.material_response_step import reference as material_response_step
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.support.cases.random_material import FIELDS, SPAN, check_frame, frames, initialize


def _draw(model, source, selected, current, dtype):
    fixed = np.zeros((1, 3), dtype)
    bounds = np.column_stack((np.zeros(10, dtype), np.array(SPAN, dtype)))
    material = {field: getattr(model, field) for field in FIELDS}
    return randomize_step(
        **source, selected=selected, current=current, material=dict(**material, group=np.arange(3)),
        inertia=dict(body_mass=np.zeros(1, dtype), body_ipos=fixed, reference=fixed,
                     body_inertia=np.zeros((1, 3, 3), dtype)),
        ranges=dict(material_offset=np.tile(bounds, (3, 1, 1)), mass_scale=np.ones((1, 2), dtype),
                    shape_scale=np.ones((1, 3, 2), dtype), com_offset=np.zeros((1, 3, 2), dtype)))


def _install(model, record, slots, previous, dtype):
    order = np.arange(len(slots))[::-1]
    shuffled = {key: value[order] for key, value in record.items()}
    bits = 24 if dtype == np.float32 else 32
    unit = (shuffled['words'][:, 30:36] >> (32 - bits)).astype(dtype) * dtype(2**-bits)
    return material_override_step.run(
        model, shuffled, env_ids=record['env_ids'], geom_source=np.arange(3), group=np.arange(3),
        geom_material=np.zeros((3, 2), dtype), slot_material=.25 + unit.reshape(-1, 3, 2) / 2,
        slot_selected=slots[order], current=previous)


def _output(scene, model, frame, tables, alternate=False):
    states = []
    for position, velocity in zip(frame.qpos, frame.qvel, strict=True):
        state = mujoco.MjData(scene)
        state.qpos[:], state.qvel[:] = position, velocity
        mujoco.mj_forward(scene, state)
        states.append(state)
    data = loader.put_data(scene, states, model, frame.qpos.dtype)
    data = contact_assemble.run(model, data)
    if alternate:
        data = data.replace(contact_cand=np.ones_like(data.contact_cand),
                            contact_geom=np.full_like(data.contact_geom, [0, 2]), contact_pos=data.cand_pos[:, 1:])
    params = []
    for env, (slot,) in enumerate(data.contact_cand):
        arrays = {key: tables[key][env] for key in FIELDS}
        mixed = make_contact_params(replace(model, arrays={**model.arrays, **arrays}))
        params.append({field: getattr(mixed, field)[[max(slot, 0)]] for field in ('friction', 'solref', 'solimp')})
    data = data.replace(**{'contact_' + key: np.stack([row[key] for row in params]) for key in params[0]})
    configured = step_extension.with_extensions(model, contract.extension('product'))
    batch = launcher.bind_batch(configured, data, geom_material=tables['geom_material'])
    out = material_response_step.assemble(configured, batch)
    output = loader.get_data(configured, out)
    output.update({name: getattr(out, name).copy() for name in contract.BINDING.writes})
    return output


def _trace(nenv, dtype, seed=2978, alternate=False):
    scene, source = initialize(nenv, dtype, seed)
    model = loader.put_model(scene).cast(dtype)
    record = tables = None
    for frame in frames(nenv, dtype, seed):
        record = _draw(model, source, frame.selected, record, dtype)
        source['counts'] = record['counts']
        previous = tables
        tables = _install(model, record, frame.slots, previous, dtype)
        output = _output(scene, model, frame, tables, alternate and frame.name == 'tie')
        yield scene, frame, dict(record=record, tables=tables, previous=previous, output=output)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_response(nenv, dtype):
    trace = {}
    for scene, frame, observed in _trace(nenv, dtype):
        check_frame(scene, frame, **observed)
        trace[frame.name] = observed['output']
    initial, fixed, switch = (trace[key] for key in ('initial', 'fixed', 'switch'))
    for name in ('contact_geom', 'contact_pos', 'contact_dist', 'normal_velocity'):
        np.testing.assert_array_equal(initial[name], fixed[name])
    for name in ('contact_friction', 'restitution_target', 'efc_aref'):
        assert not np.array_equal(initial[name][0], fixed[name][0]), name
        np.testing.assert_array_equal(switch[name], trace['hold'][name])
    assert switch['contact_geom'][0, 0, 1] != fixed['contact_geom'][0, 0, 1]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_alternate_tie(dtype):
    scene, frame, observed = next(item for item in _trace(1, dtype, 517, True) if item[1].name == 'tie')
    if dtype == np.float32:
        check_frame(scene, frame, **observed)
    else:
        with pytest.raises(AssertionError, match='C contact order'):
            check_frame(scene, frame, **observed)


@pytest.mark.parametrize('fault,field', [('cached', 'contact_friction'), ('swapped', 'geom_friction'),
                                         ('unselected', 'geom_solref'), ('late', 'efc_aref'),
                                         ('counter', 'counts'), ('target', 'restitution_target')])
def test_reject_wrong_frame(fault, field):
    trace = _trace(7, np.float32, 731)
    _, _, old = next(trace)
    scene, frame, observed = next(trace)
    check_frame(scene, frame, **observed)
    tables, output = observed['tables'], observed['output']
    if fault == 'cached':
        observed['output'] = _output(scene, loader.put_model(scene).cast(np.float32), frame, old['tables'])
    elif fault == 'swapped':
        for name in (*FIELDS, 'geom_material'):
            tables[name][0, [0, 1]] = tables[name][0, [1, 0]]
    elif fault == 'unselected':
        tables[field][3] = tables[field][0]
    elif fault == 'counter':
        observed['record'][field][0] -= np.uint64(1)
    else:
        output[field][0] = old['output'][field][0]
    with pytest.raises(AssertionError, match=field):
        check_frame(scene, frame, **observed)
