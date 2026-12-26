"""USD restart fixtures; independent SI MJCF stepped by MuJoCo C.

MuJoCo src/engine/engine_forward.c.
"""

from functools import partial

import mujoco
import numpy as np

from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd

from tests.support.mujoco_reference import metrics
TABLE = metrics.Tolerances.load()
KEYS = ('/West/Pin:transZ', '/East/Pin:transZ', '/Rotor/Pin:rotY')
FIELDS = ('qpos', 'qvel', 'time', 'qacc_warmstart', 'qfrc_applied')
CUTS = (1, 4)
MJCF = '''<mujoco>
  <option timestep="0.0078125" gravity="0 0 -8" solver="CG" iterations="10" ls_iterations="4">
    <flag island="disable"/>
  </option>
  <worldbody>
    <body name="/West/Ball" pos="-2 0 0">
      <joint name="/West/Pin:transZ" type="slide" axis="0 0 1" range="-.5 .75"/>
      <geom size=".25" mass="2"/>
    </body>
    <body name="/East/Ball" pos="2 0 0">
      <joint name="/East/Pin:transZ" type="slide" axis="0 0 1" range="-.25 .5"/>
      <geom size=".375" mass="4"/>
    </body>
    <body name="/Rotor/Ball">
      <joint name="/Rotor/Pin:rotY" axis="0 1 0" range="-45 90"/>
      <geom size=".5" mass="5"/>
    </body>
  </worldbody>
</mujoco>'''


def scene(unit):
    scale = {'cm': 100, 'm': 1}[unit]
    header = f'''#usda 1.0
    (metersPerUnit = {1 / scale} upAxis = "Z")
    def PhysicsScene "World" {{
        float physics:gravityMagnitude = {8 * scale}
        int physics:timeStepsPerSecond = 128
    }}'''

    def group(name, offset, radius, mass, low, high, rotary=False):
        kind, axis, factor = ('Revolute', 'Y', 1) if rotary else ('Prismatic', 'Z', scale)
        return f'''
        def Xform "{name}" {{
            def Sphere "Ball" (apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]) {{
                double radius = {radius * scale}
                float physics:mass = {mass}
                double3 xformOp:translate = ({offset * scale},0,0)
                token[] xformOpOrder = ["xformOp:translate"]
            }}
            def Physics{kind}Joint "Pin" {{
                rel physics:body1 = </{name}/Ball>
                token physics:axis = "{axis}"
                float physics:lowerLimit = {low * factor}
                float physics:upperLimit = {high * factor}
            }}
        }}'''

    groups = [group('West', -2, .25, 2, -.5, .75), group('East', 2, .375, 4, -.25, .5),
              group('Rotor', 0, .5, 5, -45, 90, True)]
    return header + ''.join(groups if unit == 'cm' else groups[1:] + groups[:1])


def addresses(model):
    assert model.njnt == model.nq == model.nv == len(KEYS)
    ids = [model.joint(key).id for key in KEYS]
    return model.jnt_qposadr[ids], model.jnt_dofadr[ids]


def check_scene(model):
    reference = mujoco.MjModel.from_xml_string(MJCF)
    assert model.opt.timestep == reference.opt.timestep
    np.testing.assert_array_equal(model.opt.gravity, reference.opt.gravity)
    for key in KEYS:
        joint, target = model.joint(key), reference.joint(key)
        for field in ('type', 'axis', 'limited', 'range'):
            np.testing.assert_array_equal(getattr(joint, field), getattr(target, field), err_msg=f'{key} {field}')
        body, expected = model.body(joint.bodyid[0]), reference.body(target.bodyid[0])
        assert body.name == expected.name
        for field in ('pos', 'mass', 'inertia'):
            np.testing.assert_array_equal(getattr(body, field), getattr(expected, field), err_msg=f'{key} {field}')
    return reference


def reorder(model, state, *, to_native=False):
    """Default direction: compiled layout to KEYS order."""
    positions, dofs = addresses(model)
    if to_native:
        positions, dofs = np.argsort(positions), np.argsort(dofs)
    return {name: value.copy() if name == 'time' else value[:, positions if name == 'qpos' else dofs]
            for name, value in state.items()}


def initial(point, seed, nenv, dtype):
    rng = np.random.default_rng(seed)
    sign = (1, -1)[point]
    position = np.tile([.375, -.125, .5], (nenv, 1)) * sign
    velocity = sign * rng.integers(-16, 17, (nenv, 3)) / 32
    velocity[0, 0] = 0
    if point == 1:
        position[0, 0] = -.5
    force = sign * (rng.integers(1, 9, (nenv, 3)) + [2, 16, -12]) / 4
    return dict(qpos=position.astype(dtype), qvel=velocity.astype(dtype), qfrc_applied=force.astype(dtype),
                time=(np.arange(1, nenv + 1) / 16).astype(dtype))


def c_step(model, state):
    """One Euler step from a canonical batch, including its incoming warm start."""
    state = reorder(model, state, to_native=True)
    rows = []
    for lane, clock in enumerate(state['time']):
        data = mujoco.MjData(model)
        data.time = clock
        for key, value in state.items():
            if key != 'time':
                getattr(data, key)[:] = value[lane]
        mujoco.mj_step(model, data)
        assert not data.warning.number.any() and not data.ncon
        np.testing.assert_array_equal(data.qacc_warmstart, data.qacc)
        rows.append(data)
    return reorder(model, {key: np.stack([getattr(row, key) for row in rows]) for key in FIELDS})


def check_result(actual, expected, steps=1, *, independent=False):
    ratios = {}
    for key in FIELDS:
        got, want = actual[key], expected[key]
        assert got.shape == want.shape and np.isfinite(got).all(), key
        if key == 'qfrc_applied':
            np.testing.assert_array_equal(got, want, err_msg=key)
            continue
        segment, field, count = ('forward', 'qacc', None) if key == 'qacc_warmstart' else ('step', key, steps)
        floor, limit = TABLE.lookup(segment, field, got.dtype.name, count)
        report = metrics.check_array(key, got, want, floor, limit, got.dtype)
        if not independent:
            assert report.ok, report.line()
        ratios[key] = report.err / report.tol
    return max(ratios.values())


def check_snapshot(actual, saved):
    for key in FIELDS:
        got, want = actual[key], saved[key]
        assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes(), key


def restart(live, text, archive, nenv, device, dtype):
    saved = live.read(*FIELDS)
    assert np.all(saved['time'] > 0) and np.all(saved['qacc_warmstart'] != 0)
    save_state(live, archive)
    resumed = load_usd(text, nenv, device, dtype)
    restore_state(resumed, archive)
    check_snapshot(resumed.read(*FIELDS), saved)
    return resumed


def replay(unit, point, cut, archive, *, seed=0, nenv=7, device='reference', dtype=np.float32):
    if cut < 1:
        raise ValueError('checkpoint requires at least one step')
    text = scene(unit)
    model = compile_usd(text)
    reference = check_scene(model)
    live = load_usd(text, nenv, device, dtype)
    trajectory = initial(point, seed, nenv, dtype)
    live.write(**reorder(model, trajectory, to_native=True))
    trajectory['qacc_warmstart'] = np.zeros_like(trajectory['qvel'])
    check_snapshot(reorder(model, live.read(*FIELDS)), trajectory)
    active = live
    peaks = dict(replay=0., independent=0.)
    frames = []
    for step in range(1, cut + 3):
        entry = reorder(model, active.read(*FIELDS))
        expected = c_step(reference, entry)
        trajectory = c_step(reference, trajectory)
        active.step(1)
        assert not any(value.any() for value in active.read('flags', 'overflow_count').values())
        frame = reorder(model, active.read(*FIELDS))
        peaks['replay'] = max(peaks['replay'], check_result(frame, expected))
        peaks['independent'] = max(peaks['independent'], check_result(frame, trajectory, step, independent=True))
        frames.append(frame)
        if step == cut:
            active = restart(live, text, archive, nenv, device, dtype)
        elif step > cut:
            live.step(1)
            check_snapshot(frame, reorder(model, live.read(*FIELDS)))
    return frames, peaks


def _reference(model, inputs):
    expected = c_step(mujoco.MjModel.from_xml_string(MJCF), reorder(model, inputs))
    outputs = reorder(model, expected, to_native=True)
    outputs = {key: value.astype(np.float32) for key, value in outputs.items()}
    outputs['flags'] = np.zeros(len(inputs['time']), np.int32)
    rules = {key: dict(kind='exact' if key in ('flags', 'qfrc_applied') else 'float') for key in outputs}
    return outputs, rules


def cases(capability, seed):
    """One-step entries; replay() supplies the separate checkpoint events."""
    for unit in ('cm', 'm'):
        model = compile_usd(scene(unit))
        check_scene(model)
        for point in (0, 1):
            inputs = reorder(model, initial(point, seed, 7, np.float32), to_native=True)
            yield dict(name=f'usd_{unit}_{point}', capability=capability, source=model, nenv=7, inputs=inputs,
                       segments=['kinematics', 'integrate_euler'],
                       models=dict(kinematics='quadratic_frictionloss', integrate_euler='quadratic_frictionloss'),
                       outputs=(*FIELDS, 'flags'), reference=partial(_reference, model))
