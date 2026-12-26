"""``_resample.write`` on a model whose wide step keeps its bucket order (``mpm_rebucket``): a write that changes
``particle_id`` is refused before anything is written; one that keeps it passes through."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.wiring import _resample


def _frame(bricks):
    written = []
    solver = SimpleNamespace(_bricks=bricks, write=lambda **fields: written.append(fields))
    ids = np.broadcast_to(np.arange(4, dtype=np.int32), (2, 4)).copy()
    mass = np.ones((2, 4), np.float32)
    return _resample.Frame(solver, {'particle_id': ids, 'particle_mass': mass}, None, (), 'mpm_cell_resample'), written


def test_new_identities_refused_with_rebucket():
    current, written = _frame(object())
    ids = current.fields['particle_id'].copy()
    ids[0, 3] = 4
    with pytest.raises(NotImplementedError, match='mpm_cell_resample: .*mpm_rebucket'):
        _resample.write(current, particle_id=ids, particle_mass=current.fields['particle_mass'])
    assert not written


def test_unchanged_identities_pass_with_rebucket():
    current, written = _frame(object())
    _resample.write(current, particle_id=current.fields['particle_id'].copy(),
                    particle_mass=current.fields['particle_mass'] * 2)
    assert len(written) == 1 and set(written[0]) == {'particle_id', 'particle_mass'}


def test_new_identities_written_without_rebucket():
    current, written = _frame(None)
    ids = current.fields['particle_id'].copy()
    ids[0, 3] = 4
    _resample.write(current, particle_id=ids)
    assert len(written) == 1
    assert written[0]['particle_id'][0, 3] == 4
