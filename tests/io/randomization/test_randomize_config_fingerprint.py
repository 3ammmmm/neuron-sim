"""A randomization configuration has a content fingerprint, and checkpoints of two separate Sims agree on it."""

import numpy as np
import pytest

from neuron_sim.io.archive.archive_restore_transaction import model_digest
from neuron_sim.io.checkpoint.checkpoint_step_extension import _contract, restore_state, save_state
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING, RandomizeConfig
from neuron_sim.runtime.step_extension import StepExtension, enable, read_state
from neuron_sim.sim import Sim
from tests.io.randomization.test_randomize_step_adapter_behaviour import _config, _inputs

SLIDER = '''<mujoco><option><flag constraint="disable"/></option><worldbody>
<body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody></mujoco>'''


def _rebuilt(case, **changes):
    """A new configuration from fresh copies of ``case``'s arrays, with some entries replaced."""
    groups = {group: {name: np.array(value, copy=True) for name, value in case[group].items()}
              for group in ('material', 'inertia', 'ranges')}
    for path, value in changes.items():
        if path in ('seed', 'channel'):
            continue
        group, name = path.split('__')
        groups[group][name] = value
    return RandomizeConfig(material=groups['material'], inertia=groups['inertia'], ranges=groups['ranges'],
                           seed=changes.get('seed', case['seed']), channel=changes.get('channel', case['channel']))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_equal_configurations_have_equal_fingerprints(dtype):
    case = _inputs(dtype)
    first, second = _config(case), _rebuilt(case)
    assert first is not second
    digest = first.fingerprint()
    assert isinstance(digest, bytes) and len(digest) == 32
    assert digest == second.fingerprint() == first.fingerprint()


def test_fingerprint_does_not_follow_the_source_arrays():
    case = _inputs()
    config = _config(case)
    before = config.fingerprint()
    case['inertia']['body_mass'][1] += 1
    case['ranges']['mass_scale'][1, 1] += 1
    assert config.fingerprint() == before


def _changes(case):
    material, inertia, ranges = case['material'], case['inertia'], case['ranges']
    wider = ranges['mass_scale'].copy()
    wider[1, 1] += 0.5
    heavier = inertia['body_mass'].copy()
    heavier[1] *= 2
    friction = material['geom_friction'].copy()
    friction[0, 0] += 0.125
    offsets = ranges['material_offset'].copy()
    offsets[0, 0, 1] += 0.25
    group = np.array([0, 0, 1], material['group'].dtype)
    assert not np.array_equal(group, material['group'])
    moved = inertia['reference'].copy()
    moved[1, 2] += 1
    return {
        'seed': case['seed'] ^ 1,
        'channel': case['channel'] ^ 1,
        'ranges__mass_scale': wider,
        'ranges__material_offset': offsets,
        'inertia__body_mass': heavier,
        'inertia__reference': moved,
        'inertia__fixed': np.array([True, False]),
        'material__geom_friction': friction,
        'material__group': group,
        'material__min_timeconst': np.asarray(0.25, inertia['body_mass'].dtype),
    }


@pytest.mark.parametrize('name', list(_changes(_inputs())))
def test_any_change_changes_the_fingerprint(name):
    case = _inputs()
    value = _changes(case)[name]
    assert _rebuilt(case, **{name: value}).fingerprint() != _config(case).fingerprint()


def test_precision_changes_the_fingerprint():
    narrow, wide = _config(_inputs(np.float32)), _config(_inputs(np.float64))
    assert narrow.fingerprint() != wide.fingerprint()


def _randomized(case, size):
    """A slider batch carrying the record of one draw of ``case``'s configuration, built from fresh arrays."""
    config = _rebuilt(case)
    record = randomize_step(**case)
    sim = Sim(SLIDER, size)
    declaration = StepExtension(BINDING, 'pre_step', config.fields, static_config=(('randomize_config', config),))
    enable(sim, declaration, **config.pack(record), randomize_selected=case['selected'],
           randomize_apply=case['apply'])
    return sim, config


def test_checkpoint_digest_is_equal_for_two_separate_sims():
    case = _inputs(size=7)
    left, left_config = _randomized(case, 7)
    right, right_config = _randomized(case, 7)
    assert left_config is not right_config
    assert left._model.stat['randomize_config'] is not right._model.stat['randomize_config']
    assert model_digest(_contract(left)[0]) == model_digest(_contract(right)[0])
    assert _contract(left)[0].stat['randomize_config'].tobytes() == left_config.fingerprint()


def test_checkpoint_digest_follows_the_configuration():
    case = _inputs(size=7)
    left, _ = _randomized(case, 7)
    other = dict(case, seed=case['seed'] ^ 1)
    right, _ = _randomized(other, 7)
    assert model_digest(_contract(left)[0]) != model_digest(_contract(right)[0])


def test_contract_leaves_the_sim_model_alone():
    case = _inputs(size=7)
    sim, config = _randomized(case, 7)
    _contract(sim)
    assert sim._model.stat['randomize_config'] is config


def test_checkpoint_restores_into_a_separately_built_sim(tmp_path):
    case = _inputs(size=7)
    source, _ = _randomized(case, 7)
    source.write(qpos=np.linspace(0, 1, 7, dtype=source.dtype)[:, None])
    path = tmp_path / 'randomized'
    save_state(source, path)
    target, _ = _randomized(case, 7)
    target.write(qpos=np.full((7, 1), -1, target.dtype))
    restore_state(target, path)
    expected = source.read(*STATE_FIELDS) | read_state(source)
    actual = target.read(*STATE_FIELDS) | read_state(target)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].tobytes() == value.tobytes(), name
