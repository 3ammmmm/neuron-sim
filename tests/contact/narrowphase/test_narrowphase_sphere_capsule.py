"""Sphere-capsule contacts: the kernel against the reference, then MuJoCo C and analytic separated gaps.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import static
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import reference as numpy_ref
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import reference as segment
from tests.support import compiled

KERNEL_SEGMENT = static.BINDING.segment


def _fields(data):
    return {name: getattr(data, name) for name in static.BINDING.writes}


@pytest.mark.simulator
@pytest.mark.parametrize('height', [.25, .57, -.57, 0.], ids=['middle', 'upper', 'lower', 'on_axis'])
def test_candidates_and_contacts(height):
    from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
        <geom type="capsule" size=".1 .5"/><body><freejoint/><geom size=".05" euler="0 90 0"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(source)
    states = [mujoco.MjData(source) for _ in range(2)]
    for state, radial in zip(states, [0. if height == 0. else .06, .5], strict=True):
        state.qpos[:3] = (radial, 0., height)
        mujoco.mj_kinematics(source, state)
    data = loader.put_data(source, states, model, np.float32)
    family, _ = static.tables(model)
    other = np.ones(data.cand_dist.shape[1], bool)
    other[family.slots] = False
    assert other.any()
    data.cand_dist[:, other] = -.02
    data.cand_pos[:, other] = 12
    data.cand_frame[:, other] = 13
    data.pair_hit[1] = True
    data.pair_hit[:, family.pairs] = False
    original_hit = data.pair_hit.copy()
    expected = numpy_ref.run(model, data)
    assert expected.cand_dist[0, family.slots].item() < 0 < expected.cand_dist[1, family.slots].item()
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    _testing.assert_kernel_fields(KERNEL_SEGMENT, '*', _fields(actual), _fields(expected))
    radial = np.array([state.qpos[0] for state in states])
    gap = np.hypot(radial, max(abs(height) - .5, 0.)) - .15
    _testing.assert_kernel_fields(KERNEL_SEGMENT, '*', {'cand_dist': actual.cand_dist[:, family.slots]},
                                  {'cand_dist': gap.astype(np.float32)[:, None]})
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(getattr(actual, name)[:, other], getattr(data, name)[:, other])
    np.testing.assert_array_equal(actual.pair_hit, original_hit)
    np.testing.assert_array_equal(data.pair_hit, original_hit)


@pytest.mark.simulator
def test_empty_family():
    from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import kernel

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom size=".2"/>
        <body><freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 1, np.float32)
    for index, field in enumerate(_fields(data).values(), 1):
        field.fill(index)
    assert static.tables(model) is None
    result = kernel.build(model).simulate(data)
    for name, field in _fields(result).items():
        np.testing.assert_array_equal(field, getattr(data, name))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 4)])
def test_arm(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(KERNEL_SEGMENT, 'arm', nenv, group, 110)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(KERNEL_SEGMENT, 'arm')


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(KERNEL_SEGMENT, 'arm', group) > 0


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(KERNEL_SEGMENT, 'arm') > 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_fields(tmp_path):
    from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _testing.fixture(KERNEL_SEGMENT, 'arm', 7, 110)
    family, (spheres, capsules) = static.tables(model)
    data.geom_xpos[0, spheres[0]] = data.geom_xpos[0, capsules[0]]
    data.pair_hit[1::2] = True
    expected = numpy_ref.run(model, data)
    assert expected.cand_dist[0, family.slots.start] < 0 and expected.ncon[0] > 0
    built = kernel.build(model)
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = _fields(expected)
    got = {key: value.reshape(128, *want[key].shape[1:])[:data.nenv]
           for key, value in zip(built.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(KERNEL_SEGMENT, 'arm', got, want)
    _fields(built.simulate(data))


REFERENCE_SEGMENT = 'narrowphase_sphere_capsule'


def scene(world):
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case,center', [('sphere_cap', '0 .3 0'), ('side', '.1 0 .25'),
                                         ('upper', '.06 0 .57'), ('lower', '-.06 0 -.57'),
                                         ('on_axis', '0 0 .25')])
def test_c_contact(case, center, dtype):
    capsule = ('size=".1" fromto="0 -.5 .14 0 .5 .14"' if case == 'sphere_cap' else 'size=".1 .5"')
    angle = 90 if case == 'on_axis' else 0
    mjm = scene(f'<body><freejoint/><geom pos="{center}" size=".05" euler="0 {angle} 0"/></body>'
                f'<body><freejoint/><geom type="capsule" {capsule}/></body>')
    model = loader.put_model(mjm)
    source, = testing.states(mjm, 1)
    source.qpos[:] = mjm.qpos0
    poses = testing.staged(mjm, [source], 'mj_kinematics')
    data = loader.put_data(mjm, poses, model, dtype)
    result = segment.run(model, data)
    reference, = testing.staged(mjm, poses, 'mj_collision')
    assert reference.ncon == result.ncon[0] == 1
    contact = reference.contact
    testing.assert_fields(vars(result), dict(contact_dist=contact.dist[None], contact_pos=contact.pos[None],
                                             contact_frame=contact.frame.reshape(1, 1, 3, 3),
                                             contact_geom=contact.geom[None]), REFERENCE_SEGMENT, dtype=dtype)
    assert result.pair_hit is data.pair_hit


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_four_environments(dtype):
    mjm = scene('<geom type="capsule" size=".25 .5"/><geom type="capsule" pos="2 0 0" size=".5 .25"/>'
                '<geom type="plane" size="3 3 .1"/><body><freejoint/><geom size=".25"/></body>')
    model = loader.put_model(mjm)
    sources = testing.states(mjm, 4)
    offsets = np.array([.125, .5, 1., 1.5])
    for source, offset in zip(sources, offsets, strict=True):
        source.qpos[:] = mjm.qpos0
        source.qpos[0] = offset
    data = loader.put_data(mjm, testing.staged(mjm, sources, 'mj_kinematics'), model, dtype)
    layout = make_contact_layout(model)
    family = next(fam for fam in layout.families if fam.name == 'sphere_capsule')
    capsules = layout.pair_geom[family.pairs, 1]
    want_dist = np.abs(offsets[:, None] - mjm.geom_pos[capsules, 0]) - .25 - mjm.geom_size[capsules, 0]
    other = np.ones(layout.ncand, bool)
    other[family.slots] = False
    assert other.any() and not data.pair_hit.any()
    fields = ('cand_dist', 'cand_pos', 'cand_frame')
    before = {name: getattr(data, name).copy() for name in fields}
    candidates = segment.candidates(model, data)
    for name in fields:
        np.testing.assert_array_equal(getattr(data, name), before[name])
        np.testing.assert_array_equal(getattr(candidates, name)[:, other], before[name][:, other])
    assert candidates.ncon is data.ncon
    testing.assert_fields(dict(contact_dist=candidates.cand_dist[:, family.slots]),
                          dict(contact_dist=want_dist), REFERENCE_SEGMENT, dtype=dtype)
    np.testing.assert_array_equal(segment.run(model, data).ncon, [1, 0, 0, 1])


def test_absent_family():
    model = loader.put_model(scene('<geom size=".2"/><body><freejoint/><geom size=".1"/></body>'))
    data = loader.make_data(model, 1)
    assert segment.candidates(model, data) is data
    assert segment.run(model, data) is data
