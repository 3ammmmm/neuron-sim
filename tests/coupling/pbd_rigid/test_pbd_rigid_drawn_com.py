"""The pbd-rigid link next to per-environment body records.

A centre-of-mass pass (any ``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) draws the mass,
inertia and centre of mass per environment. On ``"cpu"`` and ``"simulator"`` the link's step reads those records
(``pbd_rigid_step.with_records``, added in the coupling attachment's ``compose``): each body turns about its
record centre of mass, the anchors stay where they were placed on the body, and a body the given values let move
takes the record mass and inertia. The trainium program packs the model's body constants and is refused next to
the records.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import static as pbd_rigid_exchange
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.io.randomization.randomize_com_entry.static import BINDING as RANDOMIZE_COM
from neuron_sim.runtime import plan

RECORDS = RANDOMIZE_COM.reads[-3:]


def _end(points):
    return points[:, 0] > points[:, 0].max() - 1e-6


def _scene(options=()):
    """A free box with the +x edge of a PBD sheet tied to it (PBD attach=, the pbd-rigid link)."""
    scene = ns.Scene(dt=2e-3, integrator='euler', options=list(options))
    scene.add_box((0.1, 0.1, 0.1), name='crate', pos=(0.2, 0.0, 0.5), mass=1.0)
    scene.add_deformable('pbd', nd.Sheet((0.3, 0.3)), name='sheet', pos=(0.0, 0.0, 0.5), resolution=0.1,
                         material=nd.PbdCloth(areal_density=1.0, stretch_compliance=0.1, area_compliance=1.0,
                                              bend_compliance=1.0, iterations=4),
                         attach=[(_end, 'crate')])
    return scene


def _stepped(options=(), steps=20, speed=0.0):
    """``qpos`` after ``steps`` steps, the box starting at ``speed`` (m/s) along +x."""
    scene = _scene(options)
    scene.build(nenv=2, device='cpu')
    if speed:
        qvel = scene.sim.read('qvel')['qvel']
        qvel[:, 0] = speed
        scene.sim.write(qvel=qvel)
    scene.step(steps)
    return scene.sim.read('qpos')['qpos']


def _step_item(model):
    return next(item for item in plan.declarations(model) if isinstance(item, pbd_rigid_step._Coupled))


def test_plain_link_builds_and_steps():
    scene = _scene()
    scene.build(nenv=2, device='cpu')
    scene.step(2)
    assert _step_item(scene.sim._model).implementation is None


def test_drawn_body_records_build_and_step():
    scene = _scene([ns.randomize.Options(mass=(0.5, 2.0), com=((-0.02, 0.02), (0.0, 0.0), (0.0, 0.0)))])
    scene.build(nenv=2, device='cpu')
    item = _step_item(scene.sim._model)
    assert set(RECORDS) <= set(item.binding.reads)
    assert item.implementation is not None and item.implementation.host
    scene.step(4)
    assert np.isfinite(scene.sim.read('qpos')['qpos']).all()


@pytest.mark.simulator
def test_drawn_body_records_step_on_the_simulator():
    scene = _scene([ns.randomize.Options(com=((-0.02, 0.02), (0.0, 0.0), (0.0, 0.0)))])
    scene.build(nenv=2, device='sim')
    scene.step(2)
    assert np.isfinite(scene.sim.read('qpos')['qpos']).all()


def test_records_equal_to_the_model_change_nothing():
    """Records that repeat the model's values (unit mass scale, no centre-of-mass offset) give the plain motion."""
    plain = _stepped()
    same = _stepped([ns.randomize.Options(mass=(1.0, 1.0))])
    assert_allclose(same, plain, rtol=1e-4, atol=1e-5)


def test_record_mass_reaches_the_ties():
    # At rest the box and the sheet fall together under gravity and the ties carry no load, so no mass shows.
    # Moving off along +x, the box drags the sheet: the ties pull back on it and the record mass sets how much
    # that slows the box.
    plain = _stepped(speed=0.5)
    heavy = _stepped([ns.randomize.Options(mass=(3.0, 3.0))], speed=0.5)
    assert np.abs(heavy - plain).max() > 1e-6


def _sim(device, items):
    return SimpleNamespace(_device=device, _model=SimpleNamespace(stat={plan.EXTENSION_KEY: tuple(items)}))


def _coupled():
    return pbd_rigid_step._Coupled(pbd_rigid_step.BINDING, 'integrated', (), bodies=(1,), rigid_id=(1,),
                                   iterations=1)


def test_with_records_adds_the_ports_once():
    com = plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos')
    item = pbd_rigid_step.with_records(_coupled(), (com,))
    assert item.binding.reads[-3:] == RECORDS
    assert item.implementation.binding == item.binding and item.implementation.host
    assert pbd_rigid_step.with_records(item, (com,)) is item
    plain = _coupled()
    assert pbd_rigid_step.with_records(plain, ()) is plain


def test_with_records_reads_renamed_records_from_their_fields():
    com = plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos', stored_as=((RECORDS[0], 'other_' + RECORDS[0]),))
    item = pbd_rigid_step.with_records(_coupled(), (com,))
    assert dict(item.stored_as) == {RECORDS[0]: 'other_' + RECORDS[0]}


@pytest.mark.parametrize('device', ['reference', 'sim'])
def test_records_are_followed_off_trainium(device):
    com = plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos')
    pbd_rigid_step._refuse_com_pass(_sim(device, (com, pbd_rigid_step.with_records(_coupled(), (com,)))))
    with pytest.raises(UnsupportedSettingError, match='pbd-rigid'):
        pbd_rigid_step._refuse_com_pass(_sim(device, (com, _coupled())))
    pbd_rigid_step._refuse_com_pass(_sim(device, (_coupled(),)))


def test_trainium_is_refused_next_to_records():
    com = plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos')
    with pytest.raises(UnsupportedSettingError, match='pbd-rigid'):
        pbd_rigid_step._refuse_com_pass(_sim('trn', (com,)))
    pbd_rigid_step._refuse_com_pass(_sim('trn', ()))


def test_record_mobility_keeps_locked_bodies_locked():
    given = dict(body_inv_mass=np.float32([[1.0, 0.0]]), inv_inertia=np.zeros((1, 2, 3, 3), np.float32))
    given['inv_inertia'][0, 0] = np.eye(3)
    mass = np.float32([[2.0, 4.0]])
    central = np.broadcast_to(np.diag(np.float32([1.0, 2.0, 4.0])), (1, 2, 3, 3))
    result = pbd_rigid_step._record_mobility(given, mass, central)
    assert_allclose(result['body_inv_mass'], [[0.5, 0.0]])
    assert_allclose(result['inv_inertia'][0, 0], np.diag([1.0, 0.5, 0.25]), atol=1e-6)
    assert_array_equal(result['inv_inertia'][0, 1], 0)
    assert result['body_inv_mass'].dtype == np.float32 and result['inv_inertia'].dtype == np.float32


def test_history_anchors_move_to_the_record_centre_of_mass():
    links = 2
    old = pbd_rigid_exchange.History(*(np.zeros((links,)) for _ in pbd_rigid_exchange.History._fields))
    old = old._replace(rigid_id=np.uint64([5, 9]), local_anchor=np.ones((1, links, 3), np.float32))
    shift = np.float32([[[0.1, 0.0, 0.0]]])
    moved = pbd_rigid_step._shift_history(old, shift, np.uint64([5]))
    assert_allclose(moved.local_anchor[0, 0], [0.9, 1.0, 1.0])
    assert_array_equal(moved.local_anchor[0, 1], 1.0)
