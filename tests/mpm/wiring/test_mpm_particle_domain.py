"""``Options(transfer='mpm_particle_domain')``: finite particle boxes under the stages of the advance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values
from tests.mpm.wiring.test_mpm_domain_transfer import _geometry, _wide_run, _wide_values

HALF_WIDTH = np.broadcast_to(np.array([.25, .125, .25], np.float32), (2, 3, 3)).copy()
GRAVITY = np.array([0, 0, -1], np.float32)
SLOTS = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient')


def _domain(values, grid_velocity, stress=None, volume=None, nneighbor=27):
    """The operator on each environment of ``values``; slot fields padded to ``nneighbor`` slots."""
    transfer = ops.reference('mpm_particle_domain')
    geometry = _geometry(values)
    if stress is None:
        stress = np.zeros_like(values['deformation_gradient'])
    if volume is None:
        volume = values['reference_volume'] * values['volume_ratio']
    rows = []
    for row in range(len(values['particle_valid'])):
        part = slice(row, row + 1)
        rows.append(transfer(values['particle_position'][part], HALF_WIDTH[part], values['particle_mass'][part],
                             values['particle_velocity'][part], np.ascontiguousarray(volume[part]), stress[part],
                             values['particle_valid'][part], *geometry[row], grid_velocity[part]))
    fields = {}
    for name in type(rows[0])._fields:
        parts = [getattr(result, name) for result in rows]
        if name in SLOTS:
            fill = -1 if name == 'node_index' else 0
            parts = [np.pad(part, [(0, 0), (0, 0), (0, nneighbor - part.shape[2])] + [(0, 0)] * (part.ndim - 3),
                            constant_values=fill) for part in parts]
        fields[name] = np.concatenate(parts)
    return fields


def test_mpm_particle_domain_slots():
    values = _wide_values(27)
    result = _wide_run(27, values, transfer='mpm_particle_domain', added={'half_width': HALF_WIDTH.copy()})
    zero = np.zeros_like(values['grid_momentum'])
    deposit = _domain(values, zero)
    for name in (*SLOTS, 'grid_mass', 'grid_momentum'):
        assert_array_equal(result[name], deposit[name], err_msg=name)
    active = deposit['neighbor_valid'].any(axis=-1)
    assert active.any() and not active.all()
    _, tau, _, force, _ = ops.reference('mpm_stress_scatter')(
        values['deformation_gradient'], values['reference_volume'], values['lame_lambda'], values['shear_modulus'],
        deposit['node_index'], deposit['weight_gradient'], active, deposit['neighbor_valid'],
        values['grid_mass'].shape[1])
    assert_array_equal(result['grid_force'], force)
    ratio = np.linalg.det(values['deformation_gradient'].astype(np.float64))
    cauchy = (tau / ratio[..., None, None]).astype(np.float32)
    own = _domain(values, zero, cauchy, (values['reference_volume'] * ratio).astype(np.float32))
    assert_allclose(own['grid_force'], force, rtol=1e-5, atol=1e-6)
    free = ops.reference('mpm_grid_update')(deposit['grid_mass'], deposit['grid_momentum'],
                                            force + values['external_force'], GRAVITY, DT)
    assert_array_equal(result['grid_velocity'], free)
    gathered = _domain(values, free)['particle_velocity_new']
    assert_array_equal(result['particle_velocity_new'], gathered)
    assert_array_equal(result['particle_velocity'],
                       np.where(active[..., None], gathered, values['particle_velocity']))
    assert_array_equal(result['particle_position'], ops.reference('mpm_particle_advection')(
        values['particle_position'], gathered, DT, active))
    assert_array_equal(result['half_width'], HALF_WIDTH)


def test_mpm_particle_domain_box_wider_than_slots():
    sim = _sim()
    sim.attach(ns.mpm.Options(state=_values(), transfer='mpm_particle_domain', added={'half_width': HALF_WIDTH.copy()}))
    with pytest.raises(ValueError, match='mpm_nneighbor = 8'):
        sim.step()


def test_mpm_particle_domain_point_limit():
    """Zero half widths give the trilinear stencil: the step of the default PIC transfer.

    The default deposit leaves a base-cell stencil on inactive particles, the box transfer
    leaves -1 and zeros, so the stencil fields are compared on active particles only.
    """
    values = _values()
    plain = _run(values)
    boxes = _run(values, transfer='mpm_particle_domain', added={'half_width': np.zeros_like(HALF_WIDTH)})
    active = plain['neighbor_valid'].any(axis=-1)
    assert active.any() and not active.all()
    assert_array_equal(boxes['neighbor_valid'].any(axis=-1), active)
    for name, value in plain.items():
        if name in ('node_index', 'weight', 'weight_gradient'):
            assert_array_equal(boxes[name][active], value[active], err_msg=name)
        else:
            assert_array_equal(boxes[name], value, err_msg=name)
