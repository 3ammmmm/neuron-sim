"""Matrix-engine exchange ops: the host layout and schedules, the host models, the emitted ops and their values.

Tests without a marker check ``static`` and ``reference`` with NumPy alone. Simulator tests check what the
emitters record and run each op in the NKI simulator against its host model.
"""

import numpy as np
import pytest

from neuron_sim.runtime import layout
from neuron_sim.runtime.exchange_ops import reference, static

BLOCK = 128
NONE = static.NONE


def physical(values, partitions=BLOCK, env=0, rows=None, fill=0.0):
    """One environment's items packed into a ``(128, 1, rows, width)`` tile of one group."""
    return static.pack(values, partitions, env, rows=rows, fill=fill)[:, None]


def index_tile(targets, partitions=BLOCK, env=0, rows=None):
    """The ``(128, 1, rows, k)`` index tile of local target numbers (``targets`` ``(count, k)``, -1 for none)."""
    table = static.index_table(np.asarray(targets).reshape(len(targets), -1), partitions)
    return physical(table, partitions, env, rows=rows, fill=NONE)


def mesh(rng, items, nodes, missing=0.1):
    """Random targets of ``items`` items into ``nodes`` nodes, a share ``missing`` without a target."""
    targets = rng.integers(0, nodes, items)
    targets[rng.random(items) < missing] = -1
    return targets


# Layout and schedules


def test_slots_layout():
    """Item k of environment e with P partitions sits at partition e*P + k % P, row k // P."""
    np.testing.assert_array_equal(static.slots(300), np.arange(300))
    where = static.slots(70, 32, 3)
    assert where[:3].tolist() == [96, 97, 98] and where[32] == BLOCK + 96 and where[69] == 2 * BLOCK + 96 + 5
    assert static.rows_for(0) == 0 and static.rows_for(129) == 2 and static.rows_for(65, 64) == 2
    for bad in (0, 48, 256, 2.0):
        with pytest.raises(ValueError):
            static.check_partitions(bad)
    with pytest.raises(ValueError):
        static.slots(10, 64, 2)


def test_pack_round_trip():
    """Two environments share one block; each unpacks to its own items and padding keeps the fill."""
    rng = np.random.default_rng(1)
    first, second = rng.standard_normal((100, 3)), rng.standard_normal((70, 3))
    block = static.pack(first, 64, 0, rows=2, fill=NONE)
    static.pack(second, 64, 1, out=block)
    np.testing.assert_array_equal(static.unpack(block, 100, 64, 0), first.astype(np.float32))
    np.testing.assert_array_equal(static.unpack(block, 70, 64, 1), second.astype(np.float32))
    assert (block[36:64, 1] == NONE).all()                               # env 0 fills row 1 up to partition 35
    with pytest.raises(ValueError):
        static.pack(first, 64, 0, rows=1)
    with pytest.raises(ValueError, match='rows is 3'):
        static.pack(second, 64, 1, rows=3, out=block)


@pytest.mark.parametrize('partitions', [2, 64, 128])
def test_layout_matches_the_runtime_wide_tile(partitions):
    """The exchange slot layout is the runtime's "wide" placement: same partition and row for every item, and a
    wide index field with fill NONE is exactly the packed index tile, padding included."""
    envs, count = BLOCK // partitions, 10
    rng = np.random.default_rng(20)
    values = rng.standard_normal((envs, count, 2)).astype(np.float32)
    stored = layout.Placement(partitions, 'wide').spread(values)
    assert stored.shape == (BLOCK, static.rows_for(count, partitions), 2)
    for env in range(envs):
        np.testing.assert_array_equal(static.unpack(stored, count, partitions, env), values[env])
    table = static.index_table(rng.integers(-1, count, (count, 1)), partitions)
    want = np.full((BLOCK, static.rows_for(count, partitions), 1), NONE, np.float32)
    for env in range(envs):
        static.pack(table, partitions, env, out=want)
    item = layout.Placement(partitions, 'wide', NONE)
    np.testing.assert_array_equal(item.spread(np.broadcast_to(table, (envs, count, 1))), want)


def test_index_table():
    """Targets map to local slots, the slots of environment 0; a negative target gives NONE."""
    targets = np.array([[0, 5], [-1, 64], [65, -3]])
    table = static.index_table(targets, 64)
    assert table.dtype == np.float32 and table.shape == (3, 2)
    assert table.tolist() == [[0., 5.], [NONE, 128.], [129., NONE]]
    np.testing.assert_array_equal(static.index_table(targets[:, :1]), [[0.], [NONE], [65.]])
    with pytest.raises(ValueError):
        static.index_table(np.array([0.5]))


@pytest.mark.parametrize('partitions', [1, 4, 64, 128])
def test_env_base(partitions):
    """Each partition's environment base plus a local slot is the slot of that environment."""
    base = static.env_base(partitions)
    assert base.dtype == np.float32 and base.shape == (BLOCK,)
    for env in range(BLOCK // partitions):
        owned = slice(env * partitions, (env + 1) * partitions)
        assert (base[owned] == env * partitions).all()
        local = static.slots(2 * partitions + 1, partitions)
        np.testing.assert_array_equal(local + env * partitions, static.slots(2 * partitions + 1, partitions, env))
    assert NONE + base.max() < 0


def test_schedules_match_brute_force():
    """gather_schedule and scatter_schedule list exactly the block pairs some item meets, sorted."""
    rng = np.random.default_rng(2)
    targets = rng.integers(-1, 300, (450, 4))
    index = index_tile(targets)
    item_rows, source_rows = index.shape[2], static.rows_for(300)
    pairs = {(item // BLOCK, node // BLOCK) for item, row in enumerate(targets) for node in row if node >= 0}
    gathered = static.gather_schedule(index, source_rows)
    scattered = static.scatter_schedule(index, source_rows)
    assert len(gathered) == item_rows and len(scattered) == source_rows
    assert {(t, s) for t, entry in enumerate(gathered) for s in entry} == pairs
    assert {(s, t) for t, entry in enumerate(scattered) for s in entry} == pairs
    assert all(list(entry) == sorted(entry) for entry in (*gathered, *scattered))
    # Slots past the target tile and NONE are ignored.
    clipped = static.gather_schedule(index, 1)
    assert all(entry in ((), (0,)) for entry in clipped)


def test_check_schedule():
    assert static.check_schedule(None, 2, 3) == ((0, 1, 2), (0, 1, 2))
    assert static.check_schedule([[np.int64(1)], []], 2, 3) == ((1,), ())
    for bad in ([(0,)], [(0,), (3,)], [(0, 0), ()], [(0.0,), ()], [(True,), ()]):
        with pytest.raises(ValueError):
            static.check_schedule(bad, 2, 3)


# Host models


def test_gather_model_indexes():
    """The gather model reads the source item at each slot, 0 for none, in every group."""
    rng = np.random.default_rng(3)
    targets = [mesh(rng, 450, 300) for _ in range(2)]
    values = [rng.standard_normal((300, 3)).astype(np.float32) for _ in range(2)]
    nodes = np.concatenate([physical(v) for v in values], axis=1)
    index = np.concatenate([index_tile(t) for t in targets], axis=1)
    got = reference.gather(nodes, index)
    scheduled = reference.gather(nodes, index, static.gather_schedule(index, nodes.shape[2]))
    np.testing.assert_array_equal(scheduled, got)
    for g in range(2):
        want = np.where(targets[g][:, None] >= 0, values[g][np.maximum(targets[g], 0)], 0)
        np.testing.assert_array_equal(static.unpack(got[:, g], 450), want)
    # A block the schedule leaves out contributes nothing.
    dropped = reference.gather(nodes, index, [()] + [tuple(range(3))] * 3)
    assert not dropped[:, :, 0].any()
    np.testing.assert_array_equal(dropped[:, :, 1:], got[:, :, 1:])


def test_gather_model_partitions():
    """Two environments of 64 partitions in one group each read only their own nodes."""
    rng = np.random.default_rng(4)
    sizes = ((100, 150), (70, 90))
    nodes = np.zeros((BLOCK, 2, 1), np.float32)
    index = np.full((BLOCK, 3, 1), NONE, np.float32)
    values, targets = [], []
    for env, (count, items) in enumerate(sizes):
        values.append(rng.standard_normal((count, 1)).astype(np.float32))
        targets.append(mesh(rng, items, count))
        static.pack(values[-1], 64, env, out=nodes)
        static.pack(static.index_table(targets[-1][:, None], 64), 64, env, out=index)
    got = reference.gather(nodes[:, None], index[:, None], partitions=64)[:, 0]
    for env, (_, items) in enumerate(sizes):
        want = np.where(targets[env][:, None] >= 0, values[env][np.maximum(targets[env], 0)], 0)
        np.testing.assert_array_equal(static.unpack(got, items, 64, env), want)


def test_scatter_model_matches_add_at():
    """With small integer values every order gives the same sums: the model equals np.add.at."""
    rng = np.random.default_rng(5)
    corners = rng.integers(-1, 150, (200, 4))
    values = rng.integers(-8, 9, (200, 4, 3)).astype(np.float32)
    terms = [(physical(values[:, j]), index_tile(corners[:, j])) for j in range(4)]
    dst = physical(rng.integers(-8, 9, (150, 3)).astype(np.float32))
    want = np.zeros((150, 3), np.float64)
    for j in range(4):
        live = corners[:, j] >= 0
        np.add.at(want, corners[live, j], values[live, j])
    got = reference.scatter(dst, terms)
    np.testing.assert_array_equal(static.unpack(got[:, 0], 150), want)
    added = reference.scatter(dst, terms, add=True)
    np.testing.assert_array_equal(static.unpack(added[:, 0], 150), want + static.unpack(dst[:, 0], 150))
    index = np.concatenate([index for _, index in terms], axis=3)
    schedule = static.scatter_schedule(index, dst.shape[2])
    np.testing.assert_array_equal(reference.scatter(dst, terms, schedule), got)


def test_padding_copies_stay_in_their_partitions():
    """The last launch pads with copies of environment 0: with local slots a copy scatters into its own
    partitions only, so environment 0's sums are those of a launch without the copy."""
    rng = np.random.default_rng(21)
    corners = rng.integers(-1, 40, (90, 1))
    values = rng.integers(-8, 9, (90, 3)).astype(np.float32)
    rows, node_rows = static.rows_for(90, 32), static.rows_for(40, 32)
    alone_items, alone_index = (np.zeros((BLOCK, 1, rows, w), np.float32) for w in (3, 1))
    alone_index[:] = NONE
    static.pack(values, 32, 0, out=alone_items[:, 0])
    static.pack(static.index_table(corners, 32), 32, 0, out=alone_index[:, 0])
    padded_items, padded_index = alone_items.copy(), alone_index.copy()
    for env in (1, 2, 3):                                                   # copies of environment 0
        static.pack(values, 32, env, out=padded_items[:, 0])
        static.pack(static.index_table(corners, 32), 32, env, out=padded_index[:, 0])
    dst = np.zeros((BLOCK, 1, node_rows, 3), np.float32)
    alone = reference.scatter(dst, [(alone_items, alone_index)], partitions=32)
    padded = reference.scatter(dst, [(padded_items, padded_index)], partitions=32)
    want = np.zeros((40, 3))
    live = corners[:, 0] >= 0
    np.add.at(want, corners[live, 0], values[live])
    for env in range(4):
        np.testing.assert_array_equal(static.unpack(padded[:, 0], 40, 32, env), want)
    np.testing.assert_array_equal(static.unpack(alone[:, 0], 40, 32, 0), want)
    assert not static.unpack(alone[:, 0], 40, 32, 1).any()
    # Without the base (P = 128 read of a P = 32 table) the copies would add into environment 0's nodes.
    wrong = reference.scatter(dst, [(padded_items, padded_index)])
    assert not np.array_equal(static.unpack(wrong[:, 0], 40, 32, 0), want)


def test_scatter_model_order():
    """Inside one matmul partitions add in ascending order; across matmuls the schedule sets the order."""
    items = np.zeros((BLOCK, 1, 3, 1), np.float32)
    index = np.full((BLOCK, 1, 3, 1), NONE, np.float32)
    items[:3, 0, 0, 0] = (1., 1e8, -1e8)
    index[:3, 0, 0, 0] = 0.
    dst = np.zeros((BLOCK, 1, 1, 1), np.float32)
    assert reference.scatter(dst, [(items, index)])[0, 0, 0, 0] == 0.   # (1 + 1e8) rounds to 1e8 in float32
    items[:3, 0, 0, 0] = (1e8, 0., 0.)
    items[0, 0, 1:, 0] = (1., -1e8)
    index[0, 0, 1:, 0] = 0.
    in_order = reference.scatter(dst, [(items, index)], [(0, 1, 2)])[0, 0, 0, 0]
    swapped = reference.scatter(dst, [(items, index)], [(0, 2, 1)])[0, 0, 0, 0]
    assert in_order == 0. and swapped == 1.                              # (1e8 + 1) - 1e8 is 0; (1e8 - 1e8) + 1 is 1


def test_nonfinite_poisons_model_block():
    """One NaN source gives NaN, in its column only, to every item of each item block whose schedule visits the
    NaN's block, whatever the item reads; cleaning removes it."""
    rng = np.random.default_rng(6)
    targets = mesh(rng, 300, 256, missing=0.)
    targets[2 * BLOCK:] = rng.integers(BLOCK, 2 * BLOCK, 300 - 2 * BLOCK)  # item block 2 reads node block 1 only
    values = rng.standard_normal((256, 2)).astype(np.float32)
    values[7, 1] = np.nan
    nodes, index = physical(values), index_tile(targets)
    schedule = static.gather_schedule(index, 2)
    assert schedule == ((0, 1), (0, 1), (1,))
    got = static.unpack(reference.gather(nodes, index, schedule)[:, 0], 300)
    assert np.isnan(got[:2 * BLOCK, 1]).all() and np.isfinite(got[:, 0]).all()
    np.testing.assert_array_equal(got[2 * BLOCK:], values[targets[2 * BLOCK:]])
    cleaned, bad = reference.clean(nodes)
    assert static.unpack(bad[:, 0], 256)[:, 0].tolist() == [float(k == 7) for k in range(256)]
    assert np.isfinite(reference.gather(cleaned, index)).all()


def test_nonfinite_leaks_across_environments_until_cleaned():
    """With 64 partitions two environments share every block: a NaN in environment 0 reaches environment 1's
    items through the 0/1 matmul; cleaning the source first keeps environment 1 exact."""
    rng = np.random.default_rng(22)
    nodes = np.zeros((BLOCK, 1, 2, 2), np.float32)
    index = np.full((BLOCK, 1, 2, 1), NONE, np.float32)
    values, targets = [], []
    for env in (0, 1):
        values.append(rng.standard_normal((100, 2)).astype(np.float32))
        targets.append(mesh(rng, 120, 100, missing=0.))
        static.pack(values[-1], 64, env, out=nodes[:, 0])
        static.pack(static.index_table(targets[-1][:, None], 64), 64, env, out=index[:, 0])
    nodes[3, 0, 0, 1] = np.nan                                           # environment 0, node 3
    raw = reference.gather(nodes, index, partitions=64)
    assert np.isnan(static.unpack(raw[:, 0], 120, 64, 1)[:, 1]).any()
    cleaned, bad = reference.clean(nodes)
    got = reference.gather(cleaned, index, partitions=64)
    np.testing.assert_array_equal(static.unpack(got[:, 0], 120, 64, 1), values[1][targets[1]])
    flags = reference.partition_or(bad.max(axis=2, keepdims=True), 64)[:, 0, 0, 0]
    assert flags[:64].all() and not flags[64:].any()


def test_clean_model():
    values = np.array([[1., np.nan, -0.], [np.inf, 2., 3.], [-np.inf, -0., 4.]], np.float32)
    cleaned, bad = reference.clean(physical(values))
    got = static.unpack(cleaned[:, 0], 3)
    np.testing.assert_array_equal(got, [[1., 0., 0.], [0., 2., 3.], [0., 0., 4.]])
    assert np.signbit(got[0, 2]) and np.signbit(got[2, 1]) and not np.signbit(got[0, 1])
    assert static.unpack(bad[:, 0], 3)[:, 0].tolist() == [1., 1., 1.]
    assert bad[3:].max() == 0.


@pytest.mark.parametrize('partitions', [128, 32, 1])
def test_partition_or_model(partitions):
    flag = np.zeros((BLOCK, 2, 3, 1), np.float32)
    flag[5, 0, 2, 0] = flag[100, 1, 0, 0] = 1.
    got = reference.partition_or(flag, partitions)[:, :, 0, 0]
    for g, hit in ((0, 5), (1, 100)):
        owner = np.arange(BLOCK) // partitions
        np.testing.assert_array_equal(got[:, g], (owner == hit // partitions).astype(np.float32))


def test_onehot_model():
    index = np.full((BLOCK, 1, 2, 1), NONE, np.float32)
    index[:4, 0, 0, 0] = (0., 127., 128., 300.)
    hot = reference.onehot(index, 1)
    assert hot.shape == (BLOCK, 1, 2, BLOCK)
    assert np.argwhere(hot).tolist() == [[2, 0, 0, 0]]
    assert np.argwhere(reference.onehot(index, 2)).tolist() == [[3, 0, 0, 44]]
    local = np.full((BLOCK, 1, 1, 1), NONE, np.float32)
    local[[0, 70], 0, 0, 0] = (1., 129.)                                 # environments 0 and 1 of 64 partitions
    assert np.argwhere(reference.onehot(local, 0, 64)).tolist() == [[0, 0, 0, 1]]
    assert np.argwhere(reference.onehot(local, 1, 64)).tolist() == [[70, 0, 0, 65]]


# Emission


def _context(G=1, partitions=BLOCK):
    """A context; with G > 1 it has one partition per environment, so pass ``partitions`` to the ops."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv

    return conv.Context(G) if G > 1 else conv.Context(1, partitions=partitions)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_gather_emission(group):
    """One op; the instructions the schedule implies; the scratch tiles are released."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    cx = _context(group)
    nodes, index, dst = cx.temp(3, 3), cx.temp(4, 1), cx.temp(4, 3)
    schedule = ((0, 2), (), (1,), (0, 1, 2))
    live, before = cx.live, dict(cx.instructions)
    assert exchange.emit_gather(cx, dst, nodes, index, schedule, partitions=BLOCK) is dst
    after = dict(cx.instructions)
    assert cx.live == live
    assert after['Tensor'] - before['Tensor'] == group * 2 * 6
    assert after['Vector'] - before['Vector'] == group * (2 * 6 + 4)
    assert after['GpSimd'] - before['GpSimd'] == 1
    op, dest, left, right = cx.ops[-1]
    assert (op, dest, left[:2], right) == ('xo_gather', dst.ref(), (nodes.ref(), index.ref()), schedule)
    assert exchange.sbuf_bound(cx) == cx.peak + exchange.IDENTITY_BYTES


@pytest.mark.simulator
@pytest.mark.parametrize('add', [False, True])
def test_scatter_emission(add):
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    cx = _context(2)
    values, corners, dst = cx.temp(2, 12), cx.temp(2, 4), cx.temp(3, 3)
    terms = [(values.cols(3 * j, 3), corners.cols(j)) for j in range(4)]
    schedule = ((0, 1), (), (1,))
    live, before = cx.live, dict(cx.instructions)
    exchange.emit_scatter(cx, dst, terms, schedule, add=add, partitions=BLOCK)
    after = dict(cx.instructions)
    assert cx.live == live
    assert after['Tensor'] - before['Tensor'] == 2 * 4 * 3
    assert after['Vector'] - before['Vector'] == 2 * (4 * 3 + (2 if add else 3))
    op, dest, left, right = cx.ops[-1]
    assert (op, dest, right) == ('xo_scatter', dst.ref(), (schedule, add))
    assert left[0] == tuple((items.ref(), index.ref()) for items, index in terms)
    assert exchange.sbuf_bound(cx) == cx.peak


@pytest.mark.simulator
def test_shift_emission():
    """With P < 128 each op loads the environment base once and shifts its lanes: one DMA, one Vector per group
    (one per row and group for the one-hot); P = 128 records no shift."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    cx = _context(partitions=32)
    nodes, index, dst = cx.temp(3, 3), cx.temp(4, 1), cx.temp(4, 3)
    live, before = cx.live, dict(cx.instructions)
    exchange.emit_gather(cx, dst, nodes, index, ((0,), (), (1,), (2,)))
    after = dict(cx.instructions)
    assert cx.live == live
    assert (after['DMA'] - before['DMA'], after['Vector'] - before['Vector']) == (1, 2 * 3 + 4 + 1)
    assert cx.ops[-1][2][5][1] == 32
    before = dict(cx.instructions)
    exchange.emit_scatter(cx, nodes, [(dst, index)], ((0, 1), (), (3,)), partitions=BLOCK)
    after = dict(cx.instructions)
    assert after['DMA'] == before['DMA'] and cx.ops[-1][2][3] is None
    before = dict(cx.instructions)
    hot = exchange.emit_onehot(cx, index, 1)
    after = dict(cx.instructions)
    assert (after['DMA'] - before['DMA'], after['Vector'] - before['Vector']) == (1, 1 + 4)
    assert cx.ops[-1][3][0] == 1 and cx.ops[-1][3][1][1] == 32
    cx.release(hot)
    assert cx.live == live


@pytest.mark.simulator
def test_index_ports():
    """A wide index port must pad with NONE; replicated and compact index ports are refused; P = 1 passes."""
    from neuron_sim.runtime import conv
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    def kernel(P, tiles, fills):
        return conv.Kernel('test_exchange', ('corners', 'nodes'), ('force',), 1, {'Vector': 1}, 64, None, (),
                           partitions=P, port_tiles=tiles, port_fills=fills)

    good = kernel(4, {'corners': 'wide', 'nodes': 'wide', 'force': 'wide'}, {'corners': NONE})
    assert exchange.check_index_ports(good, ('corners',)) is good
    assert good.placement('corners') == layout.Placement(4, 'wide', NONE)
    assert exchange.check_index_ports(kernel(1, {}, {}), ('corners',))
    for tiles, fills in (({'corners': 'wide'}, {}), ({'corners': 'wide'}, {'corners': 0.}), ({}, {}),
                         ({'corners': 'compact'}, {})):
        with pytest.raises(ValueError, match='test_exchange: index port corners'):
            exchange.check_index_ports(kernel(4, tiles, fills), ('corners',))


@pytest.mark.simulator
def test_clean_and_or_emission():
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    cx = _context(2)
    values = cx.temp(3, 5)
    live = cx.live
    clean, bad = exchange.emit_clean(cx, values)
    assert clean.shape == (3, 5) and bad.shape == (3, 1)
    assert cx.live - live == 4 * 2 * (3 * 5 + 3)
    live, before = cx.live, dict(cx.instructions)
    flag = exchange.emit_partition_or(cx, bad, 32)
    after = dict(cx.instructions)
    assert flag.shape == (1, 1) and cx.live - live == 4 * 2
    assert (after['Tensor'] - before['Tensor'], after['Vector'] - before['Vector'], after['DMA'] - before['DMA']) \
        == (2, 3, 1)
    assert [op[0] for op in cx.ops] == ['xo_clean', 'xo_or'] and cx.ops[-1][3] == 32
    np.testing.assert_array_equal(exchange.block_mask(32).sum(axis=0), 32.)


@pytest.mark.simulator
def test_refusals():
    import nki.language as nl

    from neuron_sim.runtime.exchange_ops import kernel as exchange

    cx = _context()
    nodes, index, dst = cx.temp(2, 3), cx.temp(2, 1), cx.temp(2, 3)
    wide, wide_dst = cx.temp(2, 513), cx.temp(2, 513)
    with pytest.raises(ValueError, match='above 512'):
        exchange.emit_gather(cx, wide_dst, wide, index)
    with pytest.raises(ValueError, match='share a slot'):
        exchange.emit_gather(cx, nodes, nodes, index)
    with pytest.raises(ValueError, match='entries'):
        exchange.emit_gather(cx, dst, nodes, index, ((0,),))
    with pytest.raises(ValueError, match='float32'):
        exchange.emit_gather(cx, dst, nodes, cx.temp(2, 1, nl.int32))
    with pytest.raises(ValueError, match='one column'):
        exchange.emit_scatter(cx, dst, [(nodes, nodes)])
    with pytest.raises(ValueError, match='at least one term'):
        exchange.emit_scatter(cx, dst, [])
    with pytest.raises(ValueError, match='divide'):
        exchange.emit_partition_or(cx, index, 48)
    with pytest.raises(ValueError, match='block'):
        exchange.emit_onehot(cx, index, -1)
    with pytest.raises(TypeError, match='items must be a conv.Tile'):
        exchange.emit_scatter(cx, dst, [(np.zeros((2, 3)), index)])
    with pytest.raises(ValueError, match='divide'):
        exchange.emit_gather(cx, dst, nodes, index, partitions=48)


# Values in the NKI simulator


def simulate(cx, inputs, outputs):
    """Lower ``cx`` with ``exchange_ops.kernel.execute_ops`` in one kernel and run it in the NKI simulator.

    ``inputs``: ``(tile, physical array)`` pairs DMAed into their whole slots; ``outputs``: whole tiles read back.
    Returns the outputs as a tuple of arrays.
    """
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime.exchange_ops import kernel as exchange
    from tests.support import kernel_contract_checks as checks

    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    for tile in (*(tile for tile, _ in inputs), *outputs):
        assert tile.ref()[1:] == (0, shapes[tile.slot][2], 0, shapes[tile.slot][3]), 'whole tiles only'
    sources = tuple(tile.slot for tile, _ in inputs)
    results = tuple(tile.slot for tile in outputs)
    arrays = tuple(np.ascontiguousarray(array, np.float32).reshape(shapes[tile.slot]) for tile, array in inputs)

    def body(args):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]
        for slot, arg in zip(sources, args, strict=True):
            nisa.dma_copy(dst=slots[slot], src=arg)
        exchange.execute_ops(slots, ops)
        out = []
        for slot in results:
            tensor = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tensor, src=slots[slot])
            out.append(tensor)
        return out[0] if len(out) == 1 else tuple(out)

    if len(sources) == 1:
        @nki.jit
        def kernel(a):
            return body((a,))
    elif len(sources) == 2:
        @nki.jit
        def kernel(a, b):
            return body((a, b))
    elif len(sources) == 3:
        @nki.jit
        def kernel(a, b, c):
            return body((a, b, c))
    else:
        raise ValueError('one to three inputs')
    with checks.simulator_only():
        got = nki.simulate(kernel)(*arrays)
    return got if isinstance(got, tuple) else (got,)


@pytest.mark.simulator
@pytest.mark.parametrize('block', [0, 2])
def test_onehot_simulator(block):
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(10)
    index = rng.integers(-1, 3 * BLOCK, (BLOCK, 2, 3, 1)).astype(np.float32)
    index[index < 0] = NONE
    cx = _context(2)
    source = cx.temp(3, 1)
    hot = exchange.emit_onehot(cx, source, block, BLOCK)
    got, = simulate(cx, [(source, index)], [hot])
    np.testing.assert_array_equal(got, reference.onehot(index, block))


@pytest.mark.simulator
@pytest.mark.parametrize('partitions', [64, 1])
def test_onehot_simulator_partitions(partitions):
    """Local slots plus each partition's environment base, as the host model adds them."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(18)
    index = rng.integers(-1, 3 * BLOCK, (BLOCK, 1, 3, 1)).astype(np.float32)
    index[index < 0] = NONE
    cx = _context(partitions=partitions)
    source = cx.temp(3, 1)
    hot = exchange.emit_onehot(cx, source, 1)
    got, = simulate(cx, [(source, index)], [hot])
    np.testing.assert_array_equal(got, reference.onehot(index, 1, partitions))


@pytest.mark.simulator
@pytest.mark.parametrize('scheduled', [False, True])
def test_gather_simulator(scheduled):
    """The gather equals its host model and direct indexing, bit for bit, in two groups."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(11)
    targets = [mesh(rng, 450, 300) for _ in range(2)]
    for group_targets in targets:
        group_targets[3 * BLOCK:] = -1                                   # item block 3 reads nothing: a memset
    values = [rng.standard_normal((300, 3)).astype(np.float32) for _ in range(2)]
    nodes = np.concatenate([physical(v) for v in values], axis=1)
    index = np.concatenate([index_tile(t) for t in targets], axis=1)
    schedule = static.gather_schedule(index, 3) if scheduled else None
    cx = _context(2)
    nodes_t, index_t, dst = cx.temp(3, 3), cx.temp(4, 1), cx.temp(4, 3)
    exchange.emit_gather(cx, dst, nodes_t, index_t, schedule, BLOCK)
    got, = simulate(cx, [(nodes_t, nodes), (index_t, index)], [dst])
    np.testing.assert_array_equal(got, reference.gather(nodes, index, schedule))
    for g in range(2):
        want = np.where(targets[g][:, None] >= 0, values[g][np.maximum(targets[g], 0)], 0)
        np.testing.assert_array_equal(static.unpack(got[:, g], 450), want)


@pytest.mark.simulator
def test_gather_simulator_partitions():
    """Two environments of 64 partitions in one group: each reads its own nodes only."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(12)
    nodes = np.zeros((BLOCK, 2, 2), np.float32)
    index = np.full((BLOCK, 3, 1), NONE, np.float32)
    for env, (count, items) in enumerate(((100, 150), (70, 90))):
        static.pack(rng.standard_normal((count, 2)), 64, env, out=nodes)
        static.pack(static.index_table(mesh(rng, items, count)[:, None], 64), 64, env, out=index)
    cx = _context(partitions=64)
    nodes_t, index_t, dst = cx.temp(2, 2), cx.temp(3, 1), cx.temp(3, 2)
    exchange.emit_gather(cx, dst, nodes_t, index_t, static.gather_schedule(index, 2))
    got, = simulate(cx, [(nodes_t, nodes[:, None]), (index_t, index[:, None])], [dst])
    np.testing.assert_array_equal(got, reference.gather(nodes[:, None], index[:, None], partitions=64))


@pytest.mark.simulator
def test_scatter_simulator_padding_copies():
    """32 partitions per environment, environments 1-3 copies of environment 0 as in a padded launch: integer
    sums are exact and every copy scatters into its own nodes only."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(19)
    corners = rng.integers(-1, 70, (100, 4))
    values = rng.integers(-8, 9, (100, 12)).astype(np.float32)
    items, index = np.zeros((BLOCK, 1, 4, 12), np.float32), np.full((BLOCK, 1, 4, 4), NONE, np.float32)
    for env in range(4):
        static.pack(values, 32, env, out=items[:, 0])
        static.pack(static.index_table(corners, 32), 32, env, out=index[:, 0])
    cx = _context(partitions=32)
    items_t, index_t, dst = cx.temp(4, 12), cx.temp(4, 4), cx.temp(3, 3)
    exchange.emit_scatter(cx, dst, [(items_t.cols(3 * j, 3), index_t.cols(j)) for j in range(4)],
                          static.scatter_schedule(index, 3))
    got, = simulate(cx, [(items_t, items), (index_t, index)], [dst])
    terms = [(items[..., 3 * j:3 * j + 3], index[..., j:j + 1]) for j in range(4)]
    want = reference.scatter(np.zeros((BLOCK, 1, 3, 3), np.float32), terms, static.scatter_schedule(index, 3),
                             partitions=32)
    np.testing.assert_array_equal(got, want)
    sums = np.zeros((70, 3))
    for j in range(4):
        live = corners[:, j] >= 0
        np.add.at(sums, corners[live, j], values[live, 3 * j:3 * j + 3])
    for env in range(4):
        np.testing.assert_array_equal(static.unpack(got[:, 0], 70, 32, env), sums)


@pytest.mark.simulator
@pytest.mark.parametrize('add', [False, True])
def test_scatter_simulator_corners(add):
    """Four corner terms into nodes, from column slices of one tile: small integers, so sums are exact."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(13)
    corners = rng.integers(-1, 200, (200, 4))
    values = rng.integers(-8, 9, (200, 12)).astype(np.float32)
    start = rng.integers(-8, 9, (200, 3)).astype(np.float32)
    values_p, corners_p, start_p = physical(values), index_tile(corners), physical(start)
    schedule = static.scatter_schedule(corners_p, 2)
    cx = _context()
    values_t, corners_t, dst = cx.temp(2, 12), cx.temp(2, 4), cx.temp(2, 3)
    terms = [(values_t.cols(3 * j, 3), corners_t.cols(j)) for j in range(4)]
    exchange.emit_scatter(cx, dst, terms, schedule, add=add)
    inputs = [(values_t, values_p), (corners_t, corners_p)] + ([(dst, start_p)] if add else [])
    got, = simulate(cx, inputs, [dst])
    host_terms = [(values_p[..., 3 * j:3 * j + 3], corners_p[..., j:j + 1]) for j in range(4)]
    np.testing.assert_array_equal(got, reference.scatter(start_p, host_terms, schedule, add=add))


@pytest.mark.simulator
def test_scatter_simulator_general():
    """Random values, many items per node: the scatter agrees with its host model to float32 rounding, and
    exactly where each node receives at most two items per matmul."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(14)
    targets = mesh(rng, 500, 60, missing=0.)
    values = rng.standard_normal((500, 5)).astype(np.float32)
    items_p, index_p = physical(values), index_tile(targets)
    dst_p = np.zeros((BLOCK, 1, 1, 5), np.float32)
    cx = _context()
    items_t, index_t, dst = cx.temp(4, 5), cx.temp(4, 1), cx.temp(1, 5)
    exchange.emit_scatter(cx, dst, [(items_t, index_t)])
    got, = simulate(cx, [(items_t, items_p), (index_t, index_p)], [dst])
    want = reference.scatter(dst_p, [(items_p, index_p)])
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    per_block = np.zeros((4, 60), int)
    np.add.at(per_block, (np.arange(500) // BLOCK, targets), 1)
    few = (per_block <= 2).all(axis=0)
    np.testing.assert_array_equal(static.unpack(got[:, 0], 60)[few], static.unpack(want[:, 0], 60)[few])


@pytest.mark.simulator
def test_clean_simulator():
    """Non-finite entries become 0, finite ones keep their bits, and the flag marks the items."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(15)
    values = rng.standard_normal((BLOCK, 2, 3, 5)).astype(np.float32)
    values.reshape(-1)[rng.choice(values.size, 40, replace=False)] = np.nan
    values[0, 0, 0, :3] = (np.inf, -np.inf, -0.)
    cx = _context(2)
    source = cx.temp(3, 5)
    clean, bad = exchange.emit_clean(cx, source)
    got_clean, got_bad = simulate(cx, [(source, values)], [clean, bad])
    want_clean, want_bad = reference.clean(values)
    assert got_clean.tobytes() == want_clean.tobytes()
    np.testing.assert_array_equal(got_bad, want_bad)


@pytest.mark.simulator
@pytest.mark.parametrize('partitions', [128, 64, 16, 1])
def test_partition_or_simulator(partitions):
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(16)
    flag = (rng.random((BLOCK, 2, 3, 1)) < 0.01).astype(np.float32)
    flag[:, 1] = 0.
    flag[77, 1, 2, 0] = 1.
    cx = _context(2)
    source = cx.temp(3, 1)
    out = exchange.emit_partition_or(cx, source, partitions)
    got, = simulate(cx, [(source, flag)], [out])
    np.testing.assert_array_equal(got, reference.partition_or(flag, partitions))


@pytest.mark.simulator
def test_poisoned_and_cleaned_gather_simulator():
    """A NaN source poisons its block as the host model says; after emit_clean the gather is finite and exact."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng = np.random.default_rng(17)
    targets = mesh(rng, 300, 256, missing=0.)
    values = rng.standard_normal((256, 2)).astype(np.float32)
    values[7, 1] = np.nan
    nodes, index = physical(values), index_tile(targets)
    cx = _context()
    nodes_t, index_t = cx.temp(2, 2), cx.temp(3, 1)
    raw = cx.temp(3, 2)
    exchange.emit_gather(cx, raw, nodes_t, index_t)
    clean, bad = exchange.emit_clean(cx, nodes_t)
    cleaned = cx.temp(3, 2)
    exchange.emit_gather(cx, cleaned, clean, index_t)
    got_raw, got_clean, got_bad = simulate(cx, [(nodes_t, nodes), (index_t, index)], [raw, cleaned, bad])
    np.testing.assert_array_equal(got_raw, reference.gather(nodes, index))
    host_clean, host_bad = reference.clean(nodes)
    np.testing.assert_array_equal(got_bad, host_bad)
    np.testing.assert_array_equal(got_clean, reference.gather(host_clean, index))
    assert np.isfinite(got_clean).all()
