"""Replay the first contact after each independent material draw."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.material.contact_material_step import reference as contact_material_step
from tests.support.cases.contact_material_randomization_reference import contact_material_randomization
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.io.randomization.test_randomize_step import _word

FIELDS = ('geom_friction', 'geom_solref', 'geom_solimp')
WIDTH = 17
equal = np.testing.assert_array_equal


def randomized_contact_case(size, dtype, seed=1342):
    """Shared plane/sphere, stable addresses and two independently selectable streams."""
    scene = mujoco.MjModel.from_xml_string('''<mujoco><option fricmix="geometric"/>
        <worldbody><geom type="plane" size="2 2 .1" friction=".3 .02 .005"
            solref=".02 .7" solimp=".4 .8 .01 .3 2"/>
        <body><freejoint/><geom size=".125" friction=".7 .04 .002"
            solref=".04 1" solimp=".6 .7 .02 .5 3"/></body></worldbody></mujoco>''')
    model = loader.put_model(scene).cast(dtype)
    rows = np.arange(size, dtype=np.uint32)
    speed = np.resize(np.array([-2, -.125, 0, .5, -1, -3, -1.5], dtype), size)
    height = np.where(rows % 7 == 4, .25, .0625).astype(dtype)
    states = []
    for position, velocity in zip(height, speed, strict=True):
        state = mujoco.MjData(scene)
        state.qpos[2], state.qvel[2] = position, velocity
        mujoco.mj_forward(scene, state)
        states.append(state)
    data = contact_assemble.run(model, loader.put_data(scene, states, model, dtype))
    base = np.concatenate([getattr(model, name) for name in FIELDS], axis=1)
    span = np.array([.5, .03, .006, .01, .3, .1, .08, .02, .2, 1], dtype)
    lower = np.column_stack((base[:, :3], np.array([[.1, .25], [.3, .375]], dtype)))
    upper = lower + np.array([*span[:3], .6, .375], dtype)
    source = dict(seed=seed, env_ids=rows[::-1] * 1031 + 71, episodes=rows % 5,
                  counts=np.resize(np.array([2**64 - 8, 31, 2**32 - 1], np.uint64), size))
    both = np.ones((size, 2), bool)
    partial = np.column_stack((rows % 4 < 2, rows % 2 == 1))
    return dict(model=model, data=data, speed=speed, active=height < .125, enabled=rows % 7 != 5,
                source=source, base=base, span=span, bounds=np.stack((lower, upper), axis=-1),
                selections=(both, partial, partial[:, ::-1], ~both, ~both, both))


def _draw(case, side, selected, previous):
    dtype = case['base'].dtype
    source = case['source'].copy()
    if previous is not None:
        source['counts'] = previous['counts']
    material = {name: getattr(case['model'], name)[side:side + 1] for name in FIELDS}
    offsets = np.stack((np.zeros_like(case['span']), case['span']), axis=-1)
    fixed = np.zeros((1, 3), dtype)
    return randomize_step(
        **source, channel=51 + side, selected=selected, current=previous,
        material=dict(**material, group=np.array([0])),
        inertia=dict(body_mass=np.zeros(1, dtype), body_ipos=fixed, reference=fixed,
                     body_inertia=np.zeros((1, 3, 3), dtype)),
        ranges=dict(material_offset=offsets[None], mass_scale=np.ones((1, 2), dtype),
                    shape_scale=np.ones((1, 3, 2), dtype), com_offset=np.zeros((1, 3, 2), dtype)))


def first_contact(case, sides, bounce, reverse, rule):
    """Use one unbatched Model per parameter row, then consume the sole slot in batch."""
    model, data = case['model'], case['data']
    params = []
    for row in sides:
        arrays = dict(zip(FIELDS, np.split(row, [3, 5], axis=1), strict=True))
        params.append(make_contact_params(replace(model, arrays={**model.arrays, **arrays})))
    data = data.replace(**{'contact_' + field: np.stack([getattr(item, field) for item in params])
                           for field in ('friction', 'solref', 'solimp')})
    if reverse:
        data = data.replace(contact_geom=data.contact_geom[..., ::-1], contact_frame=-data.contact_frame)
    return contact_material_step.run(model, data, geom_material=bounce, restitution_rule=rule,
                                     enabled=case['enabled'][:, None])


def randomized_contact_trace(case, rule='product'):
    """Share friction draws; use two fixed-inertia words for the separate bounce port."""
    size = len(case['speed'])
    dtype = case['base'].dtype
    records = [None, None]
    tables = {name: np.zeros((size, *shape), dtype) for name, shape in
              [('group', (2, 5)), ('geom', (2, 5)), ('pair', (1, 7))]}
    for index, selected in enumerate(case['selections']):
        records = [_draw(case, side, selected[:, side], records[side]) for side in range(2)]
        values = np.concatenate([np.concatenate([record[name] for name in FIELDS], axis=2)
                                 for record in records], axis=1)
        words = np.stack([record['words'][:, [0, 1, 2, 10, 11]] for record in records], axis=1)
        bits = 24 if dtype == np.float32 else 32
        samples = (words >> (32 - bits)).astype(dtype) * dtype.type(2**-bits)
        reverse = index == 2
        pair = np.array([[1, 0] if reverse else [0, 1]])
        tables, committed = contact_material_randomization(
            tables, group=np.arange(2), pair_geom=pair, ranges=case['bounds'], samples=samples,
            selected=selected, restitution_rule=rule, fricmix=1)
        assignment = [1, 0] if index == 4 else [0, 1]
        sides = values[:, assignment]
        bounce = tables['geom'][:, assignment, 3:]
        result = first_contact(case, sides, bounce, reverse, rule)
        yield dict(records=records, sides=sides, bounce=bounce, tables=tables, committed=committed, result=result)


def check_randomized_contact(case, trace, rule='product'):
    """Reconstruct each side from its last selected Philox address, never from the trace."""
    dtype = case['base'].dtype
    size = len(case['speed'])
    counts = np.tile(case['source']['counts'], (2, 1))
    words = np.zeros((2, size, WIDTH), np.uint32)
    maximum = 0.

    def check(name, actual, expected):
        nonlocal maximum
        assert actual.dtype == dtype and actual.shape == expected.shape, name
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, f'{name}: {ratio}'
        maximum = max(maximum, ratio)

    previous = None
    for index, (frame, selected) in enumerate(zip(trace, case['selections'], strict=True)):
        equal(frame['committed'], selected.any(axis=1), strict=True)
        for side, record in enumerate(frame['records']):
            mask = selected[:, side]
            source = dict(case['source'], counts=counts[side], channel=51 + side)
            for row in np.flatnonzero(mask):
                words[side, row] = [_word(source, row, column) for column in range(WIDTH)]
            counts[side, mask] += np.uint64(WIDTH)
            equal(record['env_ids'], source['env_ids'], strict=True)
            equal(record['applied'], mask, strict=True)
            equal(record['counts'], counts[side], strict=True)
            equal(record['history_start'], counts[side] - np.uint64(WIDTH), strict=True)
            equal(record['words'], words[side], strict=True)
            if previous is not None:
                for name in FIELDS:
                    equal(record[name][~mask], previous['records'][side][name][~mask], strict=True)
        if previous is not None:
            held = ~selected.any(axis=1)
            for name, table in frame['tables'].items():
                equal(table[held], previous['tables'][name][held], strict=True)
        previous = frame
        raw = words.transpose(1, 0, 2)
        unit = (raw >> 8) / 2**24 if dtype == np.float32 else raw / 2**32
        sides = case['base'].astype(float) + unit[..., :10] * case['span']
        check('sides', frame['sides'], sides[:, ::-1] if index == 4 else sides)
        low, high = case['bounds'].astype(float).transpose(2, 0, 1)
        geom = low + (high - low) * unit[..., [0, 1, 2, 10, 11]]
        check('bounce', frame['bounce'], (geom[:, ::-1] if index == 4 else geom)[..., 3:])
        for name in ('group', 'geom'):
            check(name, frame['tables'][name], geom)
        left, right = geom.transpose(1, 0, 2)
        coefficient = left[:, 3] * right[:, 3] if rule == 'product' else (left[:, 3] + right[:, 3]) / 2
        threshold = np.maximum(left[:, 4], right[:, 4])
        friction = np.sqrt(left[:, :3] * right[:, :3])[:, [0, 0, 1, 2, 2]]
        check('pair', frame['tables']['pair'][:, 0], np.column_stack((friction, coefficient, threshold)))
        result = frame['result']
        active = case['active']
        equal(result['active'], active[:, None], strict=True)
        equal(result['contact_cand'][:, 0], np.where(active, 0, -1))
        equal(result['pair_id'], -1)
        order = [1, 0] if index == 2 else [0, 1]
        equal(result['contact_geom'][:, 0], np.where(active[:, None], order, -1))
        mixed = (sides[:, 0] + sides[:, 1]) / 2
        friction = np.sqrt(sides[:, 0, :3] * sides[:, 1, :3])[:, [0, 0, 1, 2, 2]]
        expected = dict(contact_friction=friction, contact_solref=mixed[:, 3:5], contact_solimp=mixed[:, 5:])
        testing.assert_fields({name: result[name][active, 0] for name in expected},
                              {name: value[active] for name, value in expected.items()},
                              'contact_assemble', dtype=dtype)
        speed = case['speed'].astype(float)
        target = np.where(active & case['enabled'] & (speed < -threshold), -speed * coefficient, 0.)
        for name, value in dict(restitution=coefficient, threshold=threshold, normal_velocity=speed,
                                restitution_target=target).items():
            check(name, result[name][:, 0], np.where(active, value, 0.))
        equal(result['restitution_target'][target == 0], 0)
        for name, value in result.items():
            if name not in ('contact_geom', 'contact_cand', 'pair_id'):
                equal(value[~active], 0)
    return maximum


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rule', ['product', 'mean'])
def test_first_contact(size, dtype, rule):
    case = randomized_contact_case(size, dtype)
    check_randomized_contact(case, randomized_contact_trace(case, rule), rule)


@pytest.mark.parametrize('size', [7, 129])
@pytest.mark.parametrize('fault', ['stale', 'wrong_env'])
def test_reject_wrong_consumption(size, fault):
    case = randomized_contact_case(size, np.float32)
    trace = list(randomized_contact_trace(case))
    check_randomized_contact(case, trace)
    last = trace[-1]
    if fault == 'stale':
        stale = last['sides'].copy()
        stale[0, 0] = trace[-3]['sides'][0, 0]
        last['result'] = first_contact(case, stale, last['bounce'], False, 'product')
        field = 'contact_friction'
    else:
        bounce = last['bounce'].copy()
        bounce[[0, -1], 1] = bounce[[-1, 0], 1]
        last['result'] = first_contact(case, last['sides'], bounce, False, 'product')
        field = 'restitution:'
    with pytest.raises(AssertionError, match=field):
        check_randomized_contact(case, trace)
