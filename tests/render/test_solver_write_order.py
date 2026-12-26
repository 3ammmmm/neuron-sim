"""A render write that refuses one input stores none: ``raster_uv`` is not stored when ``geom_matid`` is refused,
and ``geom_matid`` is not stored when ``raster_uv`` is."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render import solver as render_solver

NENV, NGEOM, NMAT = 2, 3, 4


class _Sim:
    """The part of a Sim that ``Solver.write`` uses for the texture inputs; it records what is stored."""

    def __init__(self):
        self._data = SimpleNamespace()
        self._model = SimpleNamespace(nmat=NMAT)
        self.stored = []

    def _env_ids(self, env_ids, explain=False):
        return np.arange(NENV) if env_ids is None else np.asarray(env_ids)

    def _values(self, ids, fields, explain=False):
        value = fields['geom_matid']
        if not isinstance(value, np.ndarray) or value.dtype != np.int32:
            raise TypeError('geom_matid must be a NumPy array with dtype int32')
        if value.shape != (len(ids), NGEOM):
            raise ValueError(f'geom_matid must have shape {(len(ids), NGEOM)}, got {value.shape}')
        return {'geom_matid': value.copy()}

    def write(self, env_ids=None, **fields):
        self._values(self._env_ids(env_ids), fields)
        self.stored.extend(fields)


@pytest.fixture
def handle(monkeypatch):
    sim = _Sim()

    def write_uv(target, value):
        if value.dtype != np.float32:
            raise TypeError('raster_uv must be a NumPy array with dtype float32')
        target.stored.append('raster_uv')

    monkeypatch.setattr(render_solver.step_texture, 'write_uv', write_uv)
    solver = object.__new__(render_solver.Solver)
    solver.__dict__.update(_sim=sim, fields={'raster_uv': None, 'geom_matid': None})
    return solver


UV = np.zeros((NENV, 1, 2, 2, 2), np.float32)


@pytest.mark.parametrize('matid, error', [
    (np.full((NENV, NGEOM), NMAT, np.int32), ValueError),          # out of [-1, nmat)
    (np.zeros((NENV, NGEOM), np.int64), TypeError),                 # wrong dtype
    (np.zeros((NENV, NGEOM + 1), np.int32), ValueError),            # wrong shape
])
def test_raster_uv_is_not_stored_when_geom_matid_is_refused(handle, matid, error):
    with pytest.raises(error):
        handle.write(raster_uv=UV, geom_matid=matid)
    assert handle._sim.stored == []


def test_geom_matid_is_not_stored_when_raster_uv_is_refused(handle):
    with pytest.raises(TypeError):
        handle.write(raster_uv=UV.astype(np.float64), geom_matid=np.zeros((NENV, NGEOM), np.int32))
    assert handle._sim.stored == []


def test_a_good_call_stores_both(handle):
    handle.write(raster_uv=UV, geom_matid=np.full((NENV, NGEOM), -1, np.int32))
    assert handle._sim.stored == ['raster_uv', 'geom_matid']
