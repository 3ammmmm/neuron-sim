"""The model digest of a checkpoint describes static configuration objects, not where they sit in memory.

A file saved from one Sim restores into a Sim built anew from the same model and the same Options.
"""

import threading
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.archive.archive_restore_transaction import model_digest
from neuron_sim.io.checkpoint import checkpoint_step_extension as checkpoint
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Clutches, Options
from tests.solver.pgs.test_pgs_solve import MIXED, scene

QPOS = np.array([[-.5, .25], [.1, -.2]])
QVEL = np.array([[-1., 1.5], [.5, 0.]])
CLUTCH = ('pgs_clutch_impulse', 'pgs_clutch_connected', 'pgs_clutch_engagement')


def _options(ratio=2.):
    return Options(method='pgs', clutches=Clutches([[0, 1]], ratio=ratio, torque_limit=3., engagement=.75))


def _built(source, ratio=2.):
    """A Sim built from ``source`` with its own model object and its own clutch hooks."""
    return Sim(source, len(QPOS), 'reference', np.float64, options=(_options(ratio),))


def test_restore_into_a_new_sim_with_pgs_clutches(tmp_path):
    source, _ = scene(MIXED)
    saved = _built(source)
    saved.reset(qpos=QPOS, qvel=QVEL)
    saved.step(3)
    path = tmp_path / 'state.bin'
    saved.save(path)

    fresh = _built(source)
    assert fresh._model is not saved._model
    fresh.restore(path)
    for name, value in saved.read('time', 'qpos', 'qvel', 'qacc_warmstart').items():
        assert_array_equal(fresh.read(name)[name], value)
    for name, value in saved.solver('solver').read(*CLUTCH).items():
        assert_array_equal(fresh.solver('solver').read(name)[name], value)
    saved.step()
    fresh.step()
    assert_array_equal(fresh.read('qpos')['qpos'], saved.read('qpos')['qpos'])


def test_restored_rows_keep_the_constraint_row_keys_of_a_reset(tmp_path):
    """The row keys are not in the file and no step writes them: restore, set_state and fork give the reset value.

    MIXED has a joint limit and a friction-loss row, which the PGS step reads by their stored keys.
    """
    source, _ = scene(MIXED)
    saved = _built(source)
    saved.reset(qpos=QPOS, qvel=QVEL)
    keys = saved.read('efc_type', 'efc_id')
    saved.step(3)
    path = tmp_path / 'state.bin'
    saved.save(path)

    restored = _built(source)
    restored.restore(path)
    some = _built(source)
    some.reset(qpos=QPOS[::-1], qvel=QVEL[::-1])
    some.restore(path, selected=np.array([False, True]))
    snapshot = _built(source)
    snapshot.set_state(saved.get_state())
    forked = _built(source).fork(path)
    saved.step()
    for sim in (restored, some, snapshot, forked):
        for name, value in keys.items():
            assert_array_equal(sim.read(name)[name], value)
        sim.step()
    for sim in (restored, snapshot, forked):
        assert_array_equal(sim.read('qpos')['qpos'], saved.read('qpos')['qpos'])
    assert_array_equal(some.read('qpos')['qpos'][1], saved.read('qpos')['qpos'][1])


def test_digest_is_the_same_for_equal_options_and_differs_for_others():
    source, _ = scene(MIXED)
    first, second, other = (_built(source, ratio) for ratio in (2., 2., 1.5))
    digest = model_digest(checkpoint._contract(first)[0])
    assert digest == model_digest(checkpoint._contract(second)[0])
    assert digest != model_digest(checkpoint._contract(other)[0])


def test_a_file_with_other_options_is_refused(tmp_path):
    source, _ = scene(MIXED)
    path = tmp_path / 'state.bin'
    _built(source).save(path)
    with pytest.raises(ValueError, match='incompatible archive header'):
        _built(source, ratio=1.5).restore(path)


def _step(model, data, *, beta):
    return model, data, beta


def test_stable_describes_values_not_addresses():
    hooks = (('inserts', 'pgs_clutch', partial(_step, beta=np.array([.5]))),)
    print_ = checkpoint._stable('hooks', hooks)
    assert print_.shape == (32,) and print_.dtype == np.uint8
    assert_array_equal(checkpoint._stable('hooks', deepcopy(hooks)), print_)
    changed = (('inserts', 'pgs_clutch', partial(_step, beta=np.array([.25]))),)
    assert not np.array_equal(checkpoint._stable('hooks', changed), print_)
    # Numbers, text and numeric arrays keep their own bytes, so earlier digests do not change.
    for value in (1.5, np.arange(3), 'pgs', ('a', 'b'), (1, 2)):
        assert checkpoint._stable('plain', value) is None
    # A ragged nesting is described instead of failing in numpy.
    assert checkpoint._stable('ragged', ((1, 2), (3,))).shape == (32,)


def test_a_value_with_no_stable_description_is_refused():
    with pytest.raises(ValueError, match="static configuration 'lock' cannot be saved"):
        checkpoint._stable('lock', (threading.Lock(),))
    loop = {}
    loop['self'] = loop
    with pytest.raises(ValueError, match='refers to itself'):
        checkpoint._stable('loop', loop)
