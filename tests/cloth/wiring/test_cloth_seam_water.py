"""cloth_seam_water as a term: water crosses a stitch that overload damages and the wet membrane pushes the
nodes before each step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

PAIRS = np.array([[1, 3]])
CONSTANTS = dict(pairs=PAIRS, density=.5, capacity=.1, conductance=.2, damage_rate=.5, alpha_warp=.1,
                 alpha_weft=.05, warp=4., weft=3., shear=1.)
USE = ops.Use('cloth_seam_water', **CONSTANTS)
FIELDS = {'cloth_water': np.array([.05, .04, .02, 0.], np.float32), 'cloth_stitch_damage': .25}


def expected(state, model):
    water, damage = state['cloth_water'].copy(), state['cloth_stitch_damage'].copy()
    force = np.zeros_like(state['position'])
    values = dict(CONSTANTS)
    pairs = values.pop('pairs')
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_seam_water')(
            case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['position'][live], state['faces'][row],
            case.slot_of(state, row, pairs), values['density'], values['capacity'], state['cloth_water'][live],
            values['conductance'], case.DT, values['alpha_warp'], values['alpha_weft'], values['warp'],
            values['weft'], values['shear'], damage=state['cloth_stitch_damage'][row:row + 1],
            damage_rate=values['damage_rate'], fixed=state['fixed'][live])
        water[row, :count], damage[row], force[live] = result.water[0], result.damage[0], result.node_force
    return {'cloth_water': water, 'cloth_stitch_damage': damage, 'cloth_applied_force': force}


def test_cloth_seam_water_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_before_term(model, snapshot, USE, lambda state: expected(state, model),
                                               uv=case.PANEL_UV, fields=FIELDS)
    assert before['cloth_stitch_damage'].shape == (snapshot.nenv, len(PAIRS))
    assert not np.array_equal(called['cloth_water'], before['cloth_water'])
    assert (called['cloth_stitch_damage'] > before['cloth_stitch_damage']).all()
