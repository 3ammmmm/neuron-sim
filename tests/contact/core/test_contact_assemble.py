# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: batched C references.
"""Exercise collision dispatch through fixed-slot outputs, in the reference and in the kernel.
"""

from collections import Counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from neuron_sim.contact.core.contact_assemble import static
from neuron_sim.ops import registry
from neuron_sim.runtime import flags, launcher, loader
from neuron_sim.runtime.launcher import MissingSegment
from tests.support import fixtures as testing


@pytest.fixture(scope="module", params=("humanoid", "boxstack"))
def assembled(request):
    from tests.support.kernel_contract_checks import fixture

    model = request.param
    converted, snapshot = fixture("broadphase", model, nenv=1, seed=42)
    result = contact_assemble.run(converted, snapshot)
    assert result.cand_dist.shape[1] > 0
    return model, {name: getattr(result, name) for name in contact_assemble.BINDING.writes}


@pytest.mark.simulator
def test_complete_write_set(assembled):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    model, expected = assembled
    assert_kernel_fields("contact_assemble", model, expected, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ("cand_dist", "cand_pos", "cand_frame"))
def test_rejects_candidate_error(assembled, field):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    model, expected = assembled
    actual = expected.copy()
    actual[field] = expected[field].copy()
    slot = expected["cand_dist"][0].argmin()
    actual[field][0, slot:slot + 1].flat[0] += 1.0
    with pytest.raises(AssertionError, match=rf"^{field}: .* > "):
        assert_kernel_fields("contact_assemble", model, actual, expected)


SEGMENT = 'contact_assemble'
MODELS = ('humanoid', 'boxstack')


@pytest.mark.simulator
def test_shared_contract():
    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    assert assembly.BINDING is numpy_ref.BINDING is static.BINDING
    assert len(static.BINDING.writes) == 19
    assert static.STAGES == ('mj_kinematics',)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_reference(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 1, 42)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


def _plane(count, cap=None, kind='capsule'):
    setting = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    bodies = ''.join(f'<body pos="{index} 0 .12"><freejoint/><geom type="{kind}" size=".1 .2" '
                     'contype="2" conaffinity="1"/></body>' for index in range(count))
    source = mujoco.MjModel.from_xml_string(f'<mujoco>{setting}<worldbody><geom type="plane" size="1 1 .1" '
                                            f'contype="1" conaffinity="2"/>{bodies}</worldbody></mujoco>')
    snapshot = mujoco.MjData(source)
    mujoco.mj_kinematics(source, snapshot)
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32).replace(
        geom_xpos=snapshot.geom_xpos[None].astype(np.float32),
        geom_xmat=snapshot.geom_xmat.reshape(1, -1, 3, 3).astype(np.float32))
    return model, data.replace(flags=data.flags + 1, overflow_count=data.overflow_count + 3)


def _check_plane(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    writes = static.BINDING.writes
    _testing.assert_kernel_fields(SEGMENT, 'humanoid', {key: getattr(actual, key) for key in writes},
                                  {key: getattr(expected, key) for key in writes})


@pytest.mark.simulator
@pytest.mark.parametrize('count,cap', [(3, 1), (350, None)])
def test_public_launches(count, cap):
    import nki.framework._simulate as backend

    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    model, data = _plane(count, cap)
    plan = assembly.build(model)
    candidates = ('broadphase', 'narrowphase_plane_capsule')
    compact = ('contact_compact',) if cap is not None else ('_contact_compact',)
    regions = (candidates + compact,) if cap is not None else (candidates, compact)
    assert plan.info == regions
    expected = numpy_ref.run(model, data)
    with patch.object(backend, 'simulate_kernel', wraps=backend.simulate_kernel) as launch:
        actual = launcher.run_segment(model, data, SEGMENT, device='sim')
    record = launcher.last_run()
    functions = [call.args[0] for call in launch.call_args_list]
    assert functions == [leaf.function.func for leaf in plan.steps]
    assert record['steps'] == [dict(kernel='+'.join(region), kernel_module=ops.label(SEGMENT, 'kernel'),
                                    executed='simulator',
                                    instructions=dict(leaf.instructions), sbuf_peak=leaf.sbuf_peak)
                               for region, leaf in zip(regions, plan.steps, strict=True)]
    assert record['instructions'] == plan.instructions and record['sbuf_peak'] == plan.sbuf_peak
    _check_plane(actual, expected)
    if cap is not None:
        assert actual.ncon.item() == cap
        assert actual.flags.item() == (1 | 1 << flags.bit('CONTACT_OVERFLOW'))
        assert actual.overflow_count[0, flags.counter_index('contact_overflow')] == 3 + count - cap
    else:
        assert actual.ncon.item() == 350


@pytest.mark.simulator
def test_wider_group_split():
    import nki.framework._simulate as backend

    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    model, data = _plane(85)
    plan = assembly.build(model, 4)
    expected = numpy_ref.run(model, data)
    with patch.object(backend, 'simulate_kernel', wraps=backend.simulate_kernel) as launch:
        actual = plan.simulate(data)
    assert launch.call_count == len(plan.info) == 2
    _check_plane(actual, expected)


@pytest.mark.simulator
def test_split_finishes_each_batch(monkeypatch):
    import nki.framework._simulate as backend

    from neuron_sim.contact.core.contact_assemble import kernel as assembly
    from neuron_sim.runtime import conv as _conv

    model, sample = _plane(3)
    monkeypatch.setattr(_conv, 'CAPACITY', 1600)
    plan = assembly.build(model)
    assert plan.info == (('broadphase', 'narrowphase_plane_capsule'), ('contact_compact',))
    data = loader.make_data(model, 129, np.float32)
    data.geom_xpos[:] = sample.geom_xpos
    data.geom_xmat[:] = sample.geom_xmat
    data.geom_xpos[-1, 1:, 2] += 2
    expected = numpy_ref.run(model, data)
    with patch.object(backend, 'simulate_kernel', wraps=backend.simulate_kernel) as launch:
        actual = launcher.run_segment(model, data, SEGMENT, device='sim')
    assert [call.args[0] for call in launch.call_args_list] == [leaf.function.func for leaf in plan.steps] * 2
    record = launcher.last_run()
    assert [step['kernel'] for step in record['steps']] == ['+'.join(region) for region in plan.info] * 2
    assert record['instructions'] == {key: 2 * value for key, value in plan.instructions.items()}
    assert record['sbuf_peak'] == plan.sbuf_peak
    assert actual.ncon[0] == 3 and actual.ncon[-1] == 0
    _check_plane(actual, expected)


@pytest.mark.simulator
def test_empty():
    import nki.framework._simulate as backend

    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    model, data = _plane(0)
    plan = assembly.build(model)
    assert not plan.info
    with patch.object(backend, 'simulate_kernel', wraps=backend.simulate_kernel) as launch:
        assert launcher.run_segment(model, data, SEGMENT, device='sim') is data
    launch.assert_not_called()
    assert launcher.last_run()['steps'] == []


@pytest.mark.simulator
def test_missing(monkeypatch):
    model, data = _plane(1, kind='sphere')
    monkeypatch.setitem(registry._PROVIDED, ('kernel', 'narrowphase_plane_sphere'), None)
    with pytest.raises(MissingSegment, match=r'plane_sphere.*\(0, 1\)'):
        launcher.run_segment(model, data, SEGMENT, device='sim')
    assert launcher.last_run() is None


@pytest.mark.simulator
def test_unfit_child():
    from neuron_sim.contact.core.contact_assemble import kernel as assembly
    from neuron_sim.runtime import conv as _conv

    model, _ = _plane(85)
    with pytest.raises(_conv.CapacityError, match='candidates=170.*212984'):
        assembly.build(model, 16)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'pendula'])
def test_contact_sets(name, dtype):
    mjm = testing.model(name)
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, testing.states(mjm, 8), 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    result = contact_assemble.run(model, data)
    references = testing.staged(mjm, poses, 'mj_collision')
    np.testing.assert_array_equal(result.ncon, [ref.ncon for ref in references])
    assert result.ncon.any() == (name != 'pendula')
    for env, ref in enumerate(references):
        active = result.contact_cand[env] >= 0
        pairs = result.contact_geom[env, active]
        assert Counter(map(tuple, np.sort(pairs))) == Counter(map(tuple, np.sort(ref.contact.geom)))


def test_ncon():
    mjm = testing.model('constraints/constraints.xml')
    model = loader.put_model(mjm)
    poses = testing.staged(mjm, testing.states(mjm, 1), 'mj_kinematics')
    result = contact_assemble.run(model, loader.put_data(mjm, poses, model))
    np.testing.assert_array_equal(result.contact_dim[0], [1] * 4 + [3] * 28 + [4] * 4 + [6] * 4)


@pytest.mark.parametrize('disabled', [False, True], ids=['no_pairs', 'disable_contact'])
def test_empty_layout(disabled):
    if disabled:
        mjm = testing.model('constraints/constraints.xml')
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    else:
        mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".2"/></worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 7)
    assert data.contact_dim.shape == (7, 0)
    assert contact_assemble.run(model, data) is data


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_top_k_contacts(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <worldbody><geom type="plane" size="2 2 .1"/>
        <body pos="0 0 .16"><freejoint/><geom size=".2"/></body>
        <body pos=".22 0 .12"><freejoint/><geom size=".2"/></body>
        <body pos=".9 0 .1"><freejoint/><geom size=".2"/></body>
      </worldbody></mujoco>''')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 2)
    for source in sources:
        source.qpos[:] = mjm.qpos0
    sources[1].qpos[2::7] += 1
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    data = data.replace(flags=data.flags + 1, overflow_count=data.overflow_count + 3)
    result = contact_assemble.run(model, data)
    full, sparse = testing.staged(mjm, poses, 'mj_collision')
    assert (full.ncon, sparse.ncon) == (4, 1)
    np.testing.assert_array_equal(result.ncon, [2, 1])
    expected_counts = np.full_like(data.overflow_count, 3)
    expected_counts[0, flags.counter_index('contact_overflow')] += 2
    np.testing.assert_array_equal(result.overflow_count, expected_counts)
    np.testing.assert_array_equal(result.flags, [1 | (1 << flags.bit('CONTACT_OVERFLOW')), 1])
    for env, ref in enumerate((full, sparse)):
        slots = np.flatnonzero(result.contact_cand[env] >= 0)
        slots = slots[np.argsort(result.contact_dist[env, slots])]
        expected = np.argsort(ref.contact.dist)[:2]
        fields = ('dist', 'pos', 'geom')
        testing.assert_fields({f'contact_{key}': getattr(result, f'contact_{key}')[env, slots] for key in fields},
                              {f'contact_{key}': getattr(ref.contact, key)[expected] for key in fields},
                              'contact_assemble', dtype=dtype)
    assert np.all(data.flags == 1) and np.all(data.overflow_count == 3)


def test_missing_family(monkeypatch):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
        <body><freejoint/><geom size=".2"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    monkeypatch.setitem(registry._PROVIDED, ('reference', 'narrowphase_plane_sphere'), None)
    with pytest.raises(MissingSegment, match=r'plane_sphere.*\(0, 1\)'):
        contact_assemble.run(model, loader.make_data(model, 1))
