# Tutorials

Nine tutorials, to read in order. Each one is a single program you can copy, run and change.

Every tutorial runs on the reference device, `device="cpu"`, with the base install (`pip install .`, see
[Install](../install.md)). You need no Trainium instance and no extra package to follow them.
Tutorial 8 also shows the other two devices, `"simulator"` and `"trainium"`.

## The order

1. [Hello neuron-sim](01-hello.md): build a scene with a ground plane and a humanoid, give each environment
   its own start, step the batch and read the state as NumPy arrays.
2. [Look at a simulation](02-visualize.md): add cameras, render rgb, depth and segmentation images of every
   environment, save PNG files and record a video from a moving camera.
3. [Control a robot](03-control.md): drive a quadruped with PD position servos from a keyframe pose, and read
   the tracking error and the joint forces.
4. [Many environments as one learning batch](04-parallel-rl.md): wrap a scene in `ns.GymBatch`, reset some
   rows, and train a small arm-reaching policy that uses the whole batch for each update.
5. [Beyond rigid bodies](05-soft-bodies.md): hang a rigid box from a soft block with
   `scene.add_deformable`, then meet the other soft-body kinds (MPM, SPH, PBD, cloth and cables).
6. [Read sensors](06-sensors.md): read touch, contact, accelerometer and gyro sensors in every environment,
   and add noise to the readings.
7. [State, resets and randomisation](07-state-randomize.md): save, restore, copy and branch environments,
   reset chosen rows, and give each row its own masses and friction.
8. [Running on Trainium](08-trainium.md): run one batch on the device of your choice, check it against the
   reference device, and try the speed settings.
9. [Robotics tools](09-robotics.md): batched inverse kinematics, rough terrain with tiles of rising
   difficulty, and loading USD and MJCF files into a Sim.

## After the tutorials

- [Concepts](../concepts.md): how a Sim, its topics, options and operators fit together.
- [Devices](../devices.md): what runs where, topic by topic.
- The topic pages under Physics and the guides, for each feature in depth.
- [Known limits](../known-limits.md): what the engine does not do today.
