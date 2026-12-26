"""Height-field capsule contacts on Trainium, from small fields to a fine field that needs the pair limit.

The kernel runs on the chip with one and two environments per partition. Scenes below the 50-contact pair
limit compare every written field with the reference. Scenes above it compare the kept prisms with the
reference's prisms before the limit: the kept set must be one MuJoCo's deepest-then-farthest traversal can
choose (ties in float32 may pick either), and every kept record must match its prism.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.narrowphase_hfield_capsule import reference as numpy_ref
from neuron_sim.contact.hfield.narrowphase_hfield_capsule import static
from neuron_sim.runtime import loader
from tests.contact.hfield import test_narrowphase_hfield_capsule as capsule
from tests.support import fixtures as testing
from tests.support.contact import hfield_pair_limit

pytestmark = pytest.mark.chip

SEGMENT = capsule.SEGMENT
GROUPS = [1, 2]
MIXED = (capsule.BOUNDARY, capsule.FAR, capsule.INSIDE, (1.94, 1.52, .55), capsule.BOUNDARY)
CROWDED = ((.07, .13, .55), capsule.FAR)
TRUNCATED = (capsule.BOUNDARY, capsule.INSIDE, capsule.FAR)

# A flat 33x33 field (cells of 1/32) and a capsule along x, pressed .02 into it. The part below the surface
# is about .32 long and .08 wide: three or four rows of about 11 cells, two prisms a cell, so more than 50
# prisms touch, while the 12x12 window (288 slots) keeps the kernel within SBUF. A half-degree pitch and a
# y offset off the grid line keep the prism depths distinct.
FINE_XML = '''<mujoco><asset><hfield name="fine" nrow="33" ncol="33" size=".5 .5 .1 .1"/></asset>
  <worldbody><geom name="ground" type="hfield" hfield="fine"/>
    <body name="rod"><freejoint/><geom name="rod" type="capsule" size=".05 .12" euler="0 90 0"/></body>
  </worldbody></mujoco>'''
FINE_DEPTH = .02
FINE_PITCH = np.radians(.5)


def _tile(positions, nenv):
    return [positions[index % len(positions)] for index in range(nenv)]


def _mixed(nenv):
    model, data, _ = capsule._scene(np.float32, _tile(MIXED, nenv), rotated=True)
    return model, data


def _fine(nenv, seed=3):
    """The fine field with nenv capsule poses; returns the model, the kernel inputs and MuJoCo C's states."""
    mjm = mujoco.MjModel.from_xml_string(FINE_XML)
    rng = np.random.default_rng(seed)
    sources = []
    for _ in range(nenv):
        source = mujoco.MjData(mjm)
        pitch = rng.choice((-1., 1.)) * FINE_PITCH
        radius = mjm.geom_size[1, 0]
        source.qpos[:3] = rng.uniform(-.1, .1), rng.uniform(.002, .008), radius - FINE_DEPTH
        source.qpos[3:7] = np.cos(pitch / 2), 0., np.sin(pitch / 2), 0.
        sources.append(source)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, poses, model, np.float32)
    refs = testing.staged(mjm, poses, 'mj_collision')
    # The poses stop at mj_kinematics, so no broadphase has marked the pair: put_data leaves pair_hit false and
    # compaction would drop every candidate. Mark it where MuJoCo C's collision finds the pair touching.
    data.pair_hit[:] = np.array([[ref.ncon > 0] for ref in refs])
    return model, data, refs


def _outputs(model, data, group):
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel
    from tests.support import kernel_contract_checks as _testing

    return _testing._outputs(model, data, kernel.build(model, group), device='trn')


def _padding(monkeypatch, inputs):
    """check_padding on an inline scene: inputs(nenv) gives (model, data) for 1, 7 and 129 environments."""
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setattr(_testing, 'fixture', lambda _segment, _model, nenv, _seed: inputs(nenv))
    _testing.check_padding(SEGMENT, '*', device='trn')


def _check_limited(model, data, got):
    """Compare a scene above the pair limit with the capsule reference (hfield_pair_limit.check_limited)."""
    (interval,) = static.tables(model)[1]
    return hfield_pair_limit.check_limited(numpy_ref, SEGMENT, interval, model, data, got)


@pytest.mark.parametrize('group', GROUPS)
def test_mixed(group, monkeypatch):
    model, data, refs = capsule._scene(np.float32, list(MIXED), rotated=True)
    actual = _outputs(model, data, group)
    capsule._compare(actual, numpy_ref.run(model, data))
    counts = np.asarray(actual['ncon']).ravel()
    assert counts[0] > 1 and not counts[1]
    capsule._contacts(actual, refs, monkeypatch)


@pytest.mark.parametrize('group', GROUPS)
def test_truncation(group):
    model, data, refs = capsule._scene(np.float32, list(TRUNCATED), cap=1)
    actual = _outputs(model, data, group)
    capsule._compare(actual, numpy_ref.run(model, data))
    assert refs[0].ncon > 1
    np.testing.assert_array_equal(np.asarray(actual['ncon']).ravel(), [1, 1, 0])


@pytest.mark.parametrize('group', GROUPS)
def test_slope(group, monkeypatch):
    model, data, refs = capsule._slope()
    capsule._check_slope(_outputs(model, data, group), numpy_ref.run(model, data), refs, monkeypatch)


@pytest.mark.parametrize('group', GROUPS)
def test_crowded(group):
    model, data, refs = capsule._scene(np.float32, list(CROWDED), crowded=True)
    assert refs[0].ncon == mujoco.mjMAXCONPAIR and not refs[1].ncon
    _check_limited(model, data, _outputs(model, data, group))


@pytest.mark.parametrize('group', GROUPS)
def test_fine_field_fits(group):
    from neuron_sim.contact.hfield.narrowphase_hfield_capsule import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model, _, _ = _fine(1)
    built = kernel.build(model, group)
    assert built.sbuf_peak <= _conv.CAPACITY, _testing.instruction_report(built)


@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 2)])
def test_fine_field(nenv, group):
    model, data, refs = _fine(nenv)
    assert all(ref.ncon == mujoco.mjMAXCONPAIR for ref in refs)
    got = _outputs(model, data, group)
    assert (np.asarray(got['ncon']) <= mujoco.mjMAXCONPAIR).all()
    assert _check_limited(model, data, got) == nenv


def test_mixed_padding(monkeypatch):
    _padding(monkeypatch, _mixed)


def test_fine_field_padding(monkeypatch):
    _padding(monkeypatch, lambda nenv: _fine(nenv)[:2])
