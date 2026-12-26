"""Hand-authored SI witnesses and independent unit-mass Euler trajectories."""

from math import inf, pi

import numpy as np

CENTIMETRES = '''#usda 1.0
(metersPerUnit = 0.01)
def Scope "Rig" {
    def Xform "Left" {
        def PhysicsJoint "Pin" (apiSchemas = ["PhysicsLimitAPI:rotZ", "PhysicsLimitAPI:transX"]) {
            float limit:rotZ:physics:high = 90
            float limit:transX:physics:low = -25
            float limit:transX:physics:high = 75
        }
    }
    def PhysicsJoint "Loose" {}
    def Xform "Right" {
        def PhysicsJoint "Pin" (apiSchemas = ["PhysicsLimitAPI:transX", "PhysicsLimitAPI:rotZ"]) {
            float limit:transX:physics:low = -50
            float limit:rotZ:physics:low = -45
            float limit:rotZ:physics:high = 180
        }
    }
}'''

METRES = '''#usda 1.0
(metersPerUnit = 1)
def Scope "Rig" {
    def Xform "Right" {
        def PhysicsJoint "Pin" (apiSchemas = ["PhysicsLimitAPI:rotZ", "PhysicsLimitAPI:transX"]) {
            float limit:rotZ:physics:high = 180
            float limit:rotZ:physics:low = -45
            float limit:transX:physics:low = -0.5
        }
    }
    def PhysicsJoint "Loose" {}
    def Xform "Left" {
        def PhysicsJoint "Pin" (apiSchemas = ["PhysicsLimitAPI:transX", "PhysicsLimitAPI:rotZ"]) {
            float limit:transX:physics:high = 0.75
            float limit:transX:physics:low = -0.25
            float limit:rotZ:physics:high = 90
        }
    }
}'''

LEFT, LOOSE, RIGHT = '/Rig/Left/Pin', '/Rig/Loose', '/Rig/Right/Pin'
AXES = ('transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ')
KEYS = tuple((path, axis) for path in (LEFT, LOOSE, RIGHT) for axis in AXES)
FREE = ('free', -inf, inf)
LIMITS = {
    (LEFT, 'transX'): ('limited', -0.25, 0.75),
    (LEFT, 'rotZ'): ('upper', -inf, pi / 2),
    (RIGHT, 'transX'): ('lower', -0.5, inf),
    (RIGHT, 'rotZ'): ('limited', -pi / 4, pi),
}


def trajectory(steps):
    """Independent scalar bodies: unit mass/inertia, constant force, dt=1/16."""
    rows = np.arange(1, 4)[:, None]
    tags = np.arange(1, len(KEYS) + 1)[None, :]
    position = (tags + 20 * rows + 0.5) / 1024
    for column, key in enumerate(KEYS):
        _, low, high = LIMITS.get(key, FREE)
        if np.isfinite(high):
            position[:, column] += high / 8
        elif np.isfinite(low):
            position[:, column] += low / 8
    velocity = -(tags + 3 * rows) / 128
    force = (tags + rows) / 32
    return {
        'time': rows[:, 0] / 4 + steps / 16,
        'qpos': position + steps * velocity / 16 + steps * (steps + 1) * force / 512,
        'qvel': velocity + steps * force / 16,
        'qfrc_applied': force,
    }
