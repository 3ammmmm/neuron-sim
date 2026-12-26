"""Continuous casts against the position-stage snapshot of a sliding fixture."""

import mujoco
import numpy as np

from neuron_sim.contact.convex_ccd.shape_query.host import extension
from neuron_sim.contact.convex_ccd.shape_query.static import BINDING
from tests.contact.convex_ccd.test_shape_query import SHAPES

MOTION = ('qpos', 'qvel', 'time', 'qacc', 'qacc_warmstart')


def source(kind):
    return f'''<mujoco><option timestep=".5" gravity="0 0 0"/>
    <default><geom contype="0" conaffinity="0"/></default>
    <asset><mesh name="diamond" vertex=".25 0 0 -.25 0 0 0 .125 0 0 -.125 0 0 0 .1875 0 0 -.1875"/></asset>
    <worldbody><geom {SHAPES[kind]} pos="0 0 8"/>
    <body><joint type="slide" axis="1 0 0"/>
    <geom size=".25" pos=".25 0 0" mass=".25"/><geom size=".25" pos="-.25 0 0" mass=".25"/>
    <geom type="box" size=".00390625 .125 .1875" pos=".375 3 0" mass=".5"/>
    </body></worldbody></mujoco>'''


def cases(capability, seed):
    if capability != BINDING.segment:
        raise ValueError(capability)
    rng = np.random.default_rng(seed)
    for kind in SHAPES:
        xml = source(kind)
        scene = Reference(kind, xml)
        size = 8
        pos = rng.integers(-4, 5, (size, 1)).astype(np.float32) / 16
        vel = rng.choice([-1, 1], (size, 1)).astype(np.float32) / 16
        inputs = dict(qpos=pos, qvel=vel, time=np.zeros(size, np.float32))
        frames = []
        for index in range(4):
            patterns = np.array([[-2, 0, 4], [2, 0, -4], [-2, 3, 256], [2, 3, -256],
                                 [-.5, 0, -4], [.5, 0, 0], [-2, 0, -4], [2, 0, 0]], np.float32)
            rows = np.roll(patterns, index, axis=0)
            start = np.zeros((size, 3), np.float32)
            start[:, :2] = rows[:, :2]
            start[:, :1] += pos + index * vel / 2
            displacement = np.zeros_like(start)
            displacement[:, 0] = rows[:, 2]
            rotation = np.tile(scene.rotation, (size, 1, 1)).astype(np.float32)
            frames.append(dict(start=start, rotation=rotation, displacement=displacement))
        yield dict(name=kind, capability=capability, source=xml, nenv=size, inputs=inputs, frames=frames,
                   segments=[BINDING.segment], models={}, extensions=(extension(0),),
                   outputs=[*BINDING.writes, *MOTION], reference=scene)


class Reference:
    def __init__(self, kind, xml):
        self.kind = kind
        self.mjm = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(self.mjm)
        mujoco.mj_fwdPosition(self.mjm, data)
        self.rotation = data.geom_xmat[0].reshape(3, 3).copy()
        if kind == 'capsule':
            self.rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])

    def candidates(self, data, start, move):
        extent = dict(sphere=.125, capsule=.375, box=.25, convex=.25)[self.kind]
        hits = {}
        for target in range(1, self.mjm.ngeom):
            center = data.geom_xpos[target]
            delta = center[0] - start[0]
            reach = extent + self.mjm.geom_size[target, 0]
            speed = move[0]
            inside = np.clip(delta / speed, 0., 1.) if speed else 0.

            def distance(time, geom=target):
                data.geom_xpos[0] = start + time * move
                return mujoco.mj_geomDistance(self.mjm, data, 0, geom, 100., None)

            intersects = center[1] == start[1] and abs(delta - speed * inside) <= reach
            assert (distance(inside) <= 0) == intersects
            if not intersects:
                continue
            if distance(0.) <= 0:
                assert abs(delta) <= reach
                hits[target] = 0.
                continue
            if target == 3:
                assert distance(1.) > 0
            low, high = 0., inside
            for _ in range(52):
                mid = (low + high) / 2
                if distance(mid) > 0:
                    low = mid
                else:
                    high = mid
            analytic = (abs(delta) - reach) / abs(speed)
            assert abs(high - analytic) < 1.e-12, (self.kind, target, high, analytic)
            hits[target] = high
        return hits

    def query(self, entry, dtype, *, selected=None):
        data = mujoco.MjData(self.mjm)
        start, rotation, move = (entry[name].astype(dtype) for name in BINDING.reads[2:])
        size = len(start)
        geom = np.full(size, -1, np.int32)
        fraction = np.full(size, -1., dtype)
        point, normal = np.zeros_like(start), np.zeros_like(start)
        overlaps = np.full((size, self.mjm.ngeom), -1, np.int32)
        for row, pos in enumerate(entry['qpos']):
            data.qpos[:] = pos.astype(dtype)
            mujoco.mj_fwdPosition(self.mjm, data)
            data.geom_xpos[:] = data.geom_xpos.astype(dtype)
            data.geom_xmat[:] = data.geom_xmat.astype(dtype)
            data.geom_xmat[0] = rotation[row].ravel()
            times = self.candidates(data, start[row].astype(float), move[row].astype(float))
            for identity, time in times.items():
                if time == 0:
                    overlaps[row, identity] = identity
            if not times:
                continue
            first = min(times.values())
            tied = [idx for idx, time in times.items() if time == first]
            identity = min(tied)
            if dtype == np.float32 and selected is not None and selected[row] in tied:
                identity = selected[row]
            geom[row], fraction[row] = identity, first
            center = data.geom_xpos[identity]
            sign = 1 if start[row, 0] >= center[0] else -1
            normal[row, 0] = sign
            point[row] = center
            point[row, 0] += sign * self.mjm.geom_size[identity, 0]
            if identity == 3 and self.kind == 'box':
                point[row, 1:] -= self.mjm.geom_size[identity, 1:]
        return dict(hit=geom >= 0, fraction=fraction, geom=geom, point=point, normal=normal, overlaps=overlaps,
                    count=(overlaps >= 0).sum(axis=1, dtype=np.int32))

    def __call__(self, entry):
        expected = self.query(entry, np.float32)
        expected.update(qpos=entry['qpos'] + .5 * entry['qvel'], qvel=entry['qvel'], time=entry['time'] + .5,
                        qacc=np.zeros_like(entry['qvel']), qacc_warmstart=np.zeros_like(entry['qvel']))
        rules = {name: dict(kind='float' if name in ('point', 'normal', 'fraction') else 'exact') for name in expected}
        return expected, rules
