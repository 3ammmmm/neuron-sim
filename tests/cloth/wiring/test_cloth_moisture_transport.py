"""cloth_moisture_transport as a term: water crosses the shared edge and the swelling force enters the step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(capacity=.5, dry_mass=.1, conductance=2., alpha_warp=.1, alpha_weft=.05, warp=4., weft=3.,
                 shear=1.)
USE = ops.Use('cloth_moisture_transport', **CONSTANTS)
FIELDS = {'cloth_face_water': np.array([.2, 0.], np.float32)}


def expected(state, model):
    water = state['cloth_face_water'].copy()
    force = np.zeros_like(state['position'])
    values = dict(CONSTANTS)
    capacity, dry_mass, conductance = values.pop('capacity'), values.pop('dry_mass'), values.pop('conductance')
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        order = state['face_id'][row]
        material = np.empty_like(water[row:row + 1])
        material[0, order] = state['cloth_face_water'][row]
        result = ops.reference('cloth_moisture_transport')(
            case.face_uv(case.PANEL_UV, model, np.arange(model.nface)), state['position'][live],
            model.binding.initial.faces, material, capacity, dry_mass, conductance, case.DT, **values,
            fixed=state['fixed'][live], current_faces=state['faces'][row], face_id=order[None],
            boundary=state['boundary'][row:row + 1])
        water[row], force[live] = result.water[0, order], result.node_force
    return {'cloth_face_water': water, 'cloth_applied_force': force}


def test_cloth_moisture_transport_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_before_term(model, snapshot, USE, lambda state: expected(state, model),
                                               uv=case.PANEL_UV, fields=FIELDS)
    assert not np.array_equal(called['cloth_face_water'], before['cloth_face_water'])
    assert np.allclose(called['cloth_face_water'].sum(axis=1), before['cloth_face_water'].sum(axis=1))
