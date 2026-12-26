"""tgs_restart as sim.tool with Options(method="tgs", tgs_exit=True): the kept exit, save and restore."""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.render.solver import Options as RenderOptions
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs import tgs_restart
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped

MOTION = {'xpos', 'xquat', 'cvel'}
SPHERE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .1"><freejoint/><geom size=".1" mass="1" condim="1"/></body>
  </worldbody></mujoco>'''
SPHERE_QPOS = np.array([[0, 0, .09375, 1, 0, 0, 0]])
SPHERE_QVEL = np.array([[1, 0, -1, 0, 0, 0]], np.float64)


def test_tgs_restart_save():
    sim = stepped(Options(method='tgs', tgs_exit=True, **SETTINGS))
    state, args = entry()
    trace = tgs_contact_joint(**args)
    check_commit(sim, *committed(state, trace))
    expected = state.temporal_exit(trace)
    solver = sim.solver('solver')
    kept = solver.read()
    for name, value in (('tgs_exit_entry', expected.entry), ('tgs_exit_end', expected.end),
                        ('tgs_exit_xpos', expected.xpos), ('tgs_exit_xquat', expected.xquat),
                        ('tgs_exit_cvel', expected.cvel), ('tgs_exit_path_xpos', trace.xpos),
                        ('tgs_exit_path_linear', trace.linear)):
        assert_allclose(kept[name], value, rtol=1e-6, atol=1e-9, err_msg=name)

    archive = sim.tool('tgs_restart')
    assert archive.keys() == MOTION | set(solver.fields)
    data = SimpleNamespace(nenv=1, dtype=np.dtype(np.float64), **kept)
    direct = tgs_restart.save(sim._model, data, expected, substeps=SETTINGS['substeps'])
    for name, value in direct.items():
        if name in MOTION:
            assert_allclose(archive[name], value, rtol=1e-6, atol=1e-9, err_msg=name)
        else:
            assert_array_equal(archive[name], value, strict=True, err_msg=name)


def test_tgs_restart_restore():
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    sim = stepped(options, SPHERE, SPHERE_QPOS, SPHERE_QVEL)
    archive = sim.tool('tgs_restart')
    frame = sim.read('qpos', 'qvel')
    sim.step()
    restored = sim.tool('tgs_restart', archive=archive)
    back = sim.read('qpos', 'qvel')
    assert_array_equal(back['qpos'][:, :3], archive['xpos'][:, 1])
    assert_array_equal(back['qvel'][:, :3], archive['cvel'][:, 1, 3:])
    for name in ('qpos', 'qvel'):
        assert_array_equal(back[name], frame[name], strict=True)
    kept = sim.solver('solver').read(*restored)
    for name in restored:
        assert_array_equal(kept[name], archive[name], strict=True, err_msg=name)

    sim.step()
    continued = stepped(options, SPHERE, SPHERE_QPOS, SPHERE_QVEL, steps=2)
    final, wanted = sim.read('qpos', 'qvel'), continued.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(final[name], wanted[name], strict=True)


def test_tgs_restart_refusals():
    plain = stepped(Options(method='tgs', **SETTINGS))
    with pytest.raises(ValueError, match='tgs_exit=True'):
        plain.tool('tgs_restart')
    fresh = Sim(SPHERE, 1, 'reference', np.float64, options=(Options(method='tgs', tgs_exit=True, **SETTINGS),))
    with pytest.raises(ValueError, match='no TGS step'):
        fresh.tool('tgs_restart')
    with pytest.raises(ValueError, match='method="tgs"'):
        Options(tgs_exit=True)


@pytest.mark.simulator
def test_tgs_restart_restore_refused_on_the_simulator():
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    sim = Sim(SPHERE, 1, 'sim', options=(options,))
    sim.reset(qpos=SPHERE_QPOS.astype(np.float32), qvel=SPHERE_QVEL.astype(np.float32))
    sim.step()
    archive = sim.tool('tgs_restart')
    assert archive.keys() == MOTION | set(sim.solver('solver').fields)
    frame = sim.read('qpos', 'qvel')
    with pytest.raises(NotImplementedError, match='device "cpu" only'):
        sim.tool('tgs_restart', archive=archive)
    after = sim.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(after[name], frame[name], strict=True)


def test_tgs_restart_restore_keeps_the_render_inputs():
    """With the texture chain, restore keeps the current raster_uv and restores the motion as without it."""
    xml = SPHERE.replace('<worldbody>', '<worldbody><camera pos="0 0 3" resolution="4 3"/>')
    uv = np.random.default_rng(3).uniform(0, 1, (1, 1, 3, 4, 2))
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    results = []
    for extra in ((), (RenderOptions(texture=uv),)):
        sim = Sim(xml, 1, 'reference', np.float64, options=(options, *extra))
        sim.reset(qpos=SPHERE_QPOS, qvel=SPHERE_QVEL)
        sim.step()
        archive = sim.tool('tgs_restart')
        sim.step()
        before = np.array(sim._data.raster_uv) if extra else None
        restored = sim.tool('tgs_restart', archive=archive)
        if extra:
            assert_array_equal(sim._data.raster_uv, before, strict=True)
        results.append((sim.read('qpos', 'qvel'), restored))
    (plain, plain_state), (textured, textured_state) = results
    for name in ('qpos', 'qvel'):
        assert_array_equal(textured[name], plain[name], strict=True)
    assert textured_state.keys() == plain_state.keys()
    for name, value in plain_state.items():
        assert_array_equal(textured_state[name], value, strict=True, err_msg=name)


def test_tgs_restart_failed_restore_leaves_the_sim_unchanged():
    """The reassembly writes qpos and qvel before its check; a restore that raises puts the Sim back."""
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    sim = stepped(options, SPHERE, SPHERE_QPOS, SPHERE_QVEL)
    archive = sim.tool('tgs_restart')
    sim.step()
    before = sim.read('qpos', 'qvel', 'xpos') | sim.solver('solver').read()
    last = sim.__dict__.get('_last_run')
    accounting = sim.accounting()
    # The world body never moves, so no reassembly can reproduce this archive.
    broken = {name: value.copy() for name, value in archive.items()}
    broken['xpos'][:, 0] += 1
    with pytest.raises(ValueError, match='reassembly changed xpos'):
        sim.tool('tgs_restart', archive=broken)
    after = sim.read('qpos', 'qvel', 'xpos') | sim.solver('solver').read()
    assert after.keys() == before.keys()
    for name, value in before.items():
        assert_array_equal(after[name], value, strict=True, err_msg=name)
    assert sim.__dict__.get('_last_run') is last
    # The reassembly forward reset and refilled the accounting; the failed restore puts the step's back.
    assert sim.accounting() == accounting


def test_tgs_restart_refuses_an_archive_of_another_kind_or_batch():
    """Bytes, an archive of another batch size or another precision: a clear error, and the Sim unchanged."""
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    sim = stepped(options, SPHERE, SPHERE_QPOS, SPHERE_QVEL)
    archive = sim.tool('tgs_restart')
    before = sim.read('qpos', 'qvel')
    with pytest.raises(ValueError, match='mapping returned by save'):
        sim.tool('tgs_restart', archive=b'PK\x03\x04')
    with pytest.raises(ValueError, match='mapping returned by save'):
        tgs_restart.restore(sim._model, [archive], lambda *motion: None)
    for nenv in (1, 3):
        other = stepped(options, SPHERE, np.repeat(SPHERE_QPOS, nenv, axis=0), np.repeat(SPHERE_QVEL, nenv, axis=0))
        saved = other.tool('tgs_restart')
        target = stepped(options, SPHERE, np.repeat(SPHERE_QPOS, 2, axis=0), np.repeat(SPHERE_QVEL, 2, axis=0))
        with pytest.raises(ValueError, match=f'{nenv} environments in float64; this Sim has 2 in float64'):
            target.tool('tgs_restart', archive=saved)
    narrow = {name: value.astype(np.float32) if value.dtype == np.float64 else value
              for name, value in archive.items()}
    with pytest.raises(ValueError, match='1 environments in float32; this Sim has 1 in float64'):
        sim.tool('tgs_restart', archive=narrow)
    after = sim.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(after[name], before[name], strict=True)


def test_tgs_restart_restore_with_a_record_centre_of_mass():
    """The step commits with each environment's record centre of mass; restore maps the archive back with it."""
    ipos = np.array([[[0.0, 0.0, 0.0], [0.02, -0.01, 0.015]], [[0.0, 0.0, 0.0], [-0.015, 0.02, 0.01]]])
    options = (Options(method='tgs', tgs_exit=True, **SETTINGS), ns.rigid.Options(body_override={'body_ipos': ipos}))
    qpos, qvel = np.repeat(SPHERE_QPOS, 2, axis=0), np.repeat(SPHERE_QVEL, 2, axis=0)
    qvel[1, 3:] = [0.5, -0.25, 1.0]
    sim = Sim(SPHERE, 2, 'reference', np.float64, options=options)
    sim.reset(qpos=qpos, qvel=qvel)
    sim.step()
    archive = sim.tool('tgs_restart')
    frame = sim.read('qpos', 'qvel')
    sim.step()
    sim.tool('tgs_restart', archive=archive)
    back = sim.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(back[name], frame[name], rtol=0, atol=1e-12, err_msg=name)


def test_tgs_restart_save_names_the_rows_with_an_incomplete_clock():
    """After a partial reset the reset rows hold a zero clock; save names them."""
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    qpos, qvel = np.repeat(SPHERE_QPOS, 2, axis=0), np.repeat(SPHERE_QVEL, 2, axis=0)
    sim = stepped(options, SPHERE, qpos, qvel)
    sim.reset([1], qpos=SPHERE_QPOS, qvel=SPHERE_QVEL)
    with pytest.raises(ValueError, match=r'incomplete TGS clock in environments \[1\]'):
        sim.tool('tgs_restart')


OFF_CENTRE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .2"><freejoint/><geom size=".1" pos=".03 -.02 .01" mass="1" condim="1"/></body>
  </worldbody></mujoco>'''


def test_tgs_restart_restore_of_a_spinning_off_centre_body():
    """The default path (model centre of mass, off the body origin) with a spinning body: the reassembly
    rounds in the last bits, and restore still accepts it and puts back the saved frame."""
    options = Options(method='tgs', tgs_exit=True, **SETTINGS)
    qpos = np.array([[0, 0, .2, 1, 0, 0, 0], [.1, -.05, .25, .9, .1, -.3, .2]])
    qpos[1, 3:] /= np.linalg.norm(qpos[1, 3:])
    qvel = np.array([[.5, 0, -.25, 1.0, -2.0, .75], [-.25, .5, 0, -.5, .25, 3.0]])
    sim = Sim(OFF_CENTRE, 2, 'reference', np.float64, options=options)
    sim.reset(qpos=qpos, qvel=qvel)
    sim.step()
    archive = sim.tool('tgs_restart')
    frame = sim.read('qpos', 'qvel')
    sim.step()
    sim.tool('tgs_restart', archive=archive)
    back = sim.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(back[name], frame[name], rtol=0, atol=1e-12, err_msg=name)
