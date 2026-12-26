"""inverse as a query: ``sim.query`` against MuJoCo's inverse dynamics at the stepped state, state unchanged."""

import mujoco
import numpy as np
import pytest

from neuron_sim import rigid
from neuron_sim.sim import Sim
from neuron_sim.types import DisableBit
from tests.support import fixtures as testing

STATE = ('qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'time')


def loaded(mjm, nenv, device, dtype=np.float32, seed=0):
    """A Sim holding ``testing.states`` of ``mjm``, one per environment."""
    sim = Sim(mjm, nenv, device, dtype)
    sources = testing.states(mjm, nenv, seed=seed)
    sim.write(**{name: np.stack([np.asarray(getattr(source, name), dtype) for source in sources]) for name in STATE})
    return sim


def mujoco_inverse(mjm, sim, qacc):
    state = sim.read('qpos', 'qvel', 'act', 'ctrl')
    result = []
    for env, accel in enumerate(qacc):
        data = mujoco.MjData(mjm)
        for name, value in state.items():
            getattr(data, name)[:] = value[env]
        data.qacc[:] = accel
        mujoco.mj_inverse(mjm, data)
        result.append(data.qfrc_inverse.copy())
    return np.stack(result)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_inverse_query(device):
    mjm = testing.model('pendula')
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    sim = loaded(mjm, 7, device, seed=1069)
    sim.attach(rigid.Options())
    sim.step(3)
    names = (*STATE, 'qacc', 'xpos', 'M', 'qfrc_bias', 'qfrc_inverse')
    before = sim.read(*names)
    qacc = np.random.default_rng(7).normal(size=before['qacc'].shape).astype(np.float32)
    actual = sim.query('inverse', qacc=qacc)
    testing.assert_fields({'qfrc_inverse': actual}, {'qfrc_inverse': mujoco_inverse(mjm, sim, qacc)},
                          'inverse', model='pendula', dtype=np.float32)
    np.testing.assert_array_equal(sim.query('inverse'), sim.query('inverse', qacc=before['qacc']))
    for name, value in sim.read(*names).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_inverse_rejects_layout():
    mjm = testing.model('pendula')
    sim = loaded(mjm, 2, 'reference')
    with pytest.raises(TypeError):
        sim.query('inverse', qacc=np.zeros((2, mjm.nv)))
    with pytest.raises(ValueError):
        sim.query('inverse', qacc=np.zeros((3, mjm.nv), np.float32))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator),
                                    pytest.param('trn', marks=pytest.mark.chip)])
def test_a_nonfinite_row_stays_in_its_environment(device):
    """One environment's qacc is NaN: its row of the result is not finite, every other row is answered."""
    mjm = testing.model('pendula')
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    sim = loaded(mjm, 4, device, seed=1069)
    sim.attach(rigid.Options())
    sim.step(2)
    qacc = np.random.default_rng(11).normal(size=(4, mjm.nv)).astype(np.float32)
    qacc[2, 0] = np.nan
    actual = sim.query('inverse', qacc=qacc)
    assert not np.isfinite(actual[2]).all()
    keep = [0, 1, 3]
    testing.assert_fields({'qfrc_inverse': actual[keep]}, {'qfrc_inverse': mujoco_inverse(mjm, sim, np.nan_to_num(qacc))[keep]},
                          'inverse', model='pendula', dtype=np.float32)
