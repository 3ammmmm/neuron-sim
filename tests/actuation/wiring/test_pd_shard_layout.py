import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.actuation.pd import pd_shard_layout as layout
from tests.actuation.wiring.test_implicit_pd_restart import _pd_sim


def test_pd_shard_layout_tool():
    sim = _pd_sim(5)
    ids = np.arange(5, dtype=np.uint32) * 17 + 41
    shard_rows = {8: [4, 1], 3: [0, 2, 3]}
    shards = sim.tool('pd_shard_layout', shard_rows=shard_rows, env_ids=ids)
    solver = sim.solver('actuation')
    state = {name for name in (*layout.FRAME, *layout.HISTORY) if name in solver.fields}
    current = {**sim.read(*(name for name in (*layout.FRAME, *layout.HISTORY) if name not in state)),
               **solver.read(*state)}
    assert set(shards) == {8, 3}
    for key, rows in shard_rows.items():
        part = shards[key]
        assert_array_equal(part.global_rows, rows)
        assert_array_equal(part.env_ids, ids[rows], strict=True)
        for name in layout.FRAME:
            assert_array_equal(part.inputs[name], current[name][rows], strict=True, err_msg=name)
        for name in layout.HISTORY:
            assert_array_equal(part.history[name], current[name][rows], strict=True, err_msg=name)
    model = sim._model.cast(np.float32)
    frame = dict(env_ids=ids, shard_rows=shard_rows,
                 inputs={**{name: current[name] for name in layout.FRAME},
                         'model_version': np.zeros(5, np.uint64), 'model_valid': np.zeros(5, bool)},
                 history={'env_ids': ids, **{name: current[name] for name in layout.HISTORY}})
    layout.validate(shards, model, **frame)
