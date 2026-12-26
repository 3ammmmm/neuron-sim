"""Tutorial 4: cameras, still images (rgb, depth, segmentation) and a video from a moving camera.

A ground plane, a light, three free bodies (a box, a sphere and a capsule) that fall onto the plane, and two
cameras added with ``Scene.add_camera``: ``front`` stays where it is, ``orbit`` circles the bodies. All
cameras of a scene share one resolution (``--width`` x ``--height``).

What main() does:

1. Build the scene: plane, light, box, sphere, capsule and the two cameras.
2. Build the Sim; move the sphere sideways by a different amount in every environment (``set_pos``), so
   each environment shows a different picture.
3. Render ``front`` once with ``render(rgb=True, depth=True, segmentation=True, refresh=True)``. One call
   draws every environment at once: rgb is uint8 ``(nenv, height, width, 3)``, depth float32
   ``(nenv, height, width)`` (-1 where nothing is hit) and segmentation int32 ``(nenv, height, width)``
   (the geom id of each pixel, -1 where nothing is hit). Write the images of environments 0 and 1 as PNG
   files with ``ns.write_png``: depth as gray levels (near is white, nothing hit is black) and segmentation
   with one fixed colour per geom.
4. Record a video of environment 0: ``orbit.start_recording(env=0)``, then every step move the camera on
   its circle (``set_pose``), step, and render it (``render(refresh=True)`` shows the new pose at once).
   ``orbit.stop_recording(out / 'orbit.mp4')`` writes the video and returns its path. MP4 needs the
   optional ``imageio`` package with its ffmpeg plugin (``pip install imageio[ffmpeg]``); without it the
   frames go to the folder ``orbit_frames/`` as PNG files, and the returned path says which.
5. Write ``summary.json``: image shapes, mean colour and hit fraction per environment, the geoms seen,
   the number of video frames and the video's name.

Rendering runs on the Sim's own device, so all three devices run this tutorial. With ``--nenv 1`` only
the stills of environment 0 are written.

    python examples/tutorials/04_cameras.py
    python examples/tutorials/04_cameras.py --device simulator --nenv 8 --steps 120 --width 160 --height 120
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
DT = 0.005                   # s; a larger step than the default 0.002 so the bodies land within 60 steps
LOOKAT = (0.0, 0.0, 0.2)     # the point both cameras look at, m
ORBIT_RADIUS = 1.8           # m, horizontal distance of the orbit camera from LOOKAT
ORBIT_HEIGHT = 0.9           # m, height of the orbit camera
SPHERE_START = (0.2, 0.0, 0.5)
SPHERE_SPREAD = 0.3          # m: the sphere's sideways (y) offsets span [-SPREAD, SPREAD] over the environments
PALETTE = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
                    (145, 30, 180), (70, 240, 240), (240, 50, 230)], dtype=np.uint8)


def depth_image(depth):
    """A float depth image as uint8 gray: the nearest hit is white, the farthest dark gray, no hit black."""
    hit = depth > 0
    gray = np.zeros(depth.shape, dtype=np.uint8)
    if hit.any():
        near, far = float(depth[hit].min()), float(depth[hit].max())
        scaled = (far - depth[hit]) / (far - near) if far > near else np.ones(int(hit.sum()))
        gray[hit] = np.round(55.0 + 200.0 * scaled).astype(np.uint8)
    return gray


def segmentation_image(ids):
    """Geom ids as colours: geom g gets PALETTE[g % len(PALETTE)], pixels that see nothing are black."""
    rgb = PALETTE[np.maximum(ids, 0) % len(PALETTE)]
    rgb[ids < 0] = 0
    return rgb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=60, help='simulation steps, one video frame each')
    parser.add_argument('--width', type=int, default=128, help='image width in pixels (every camera)')
    parser.add_argument('--height', type=int, default=96, help='image height in pixels (every camera)')
    parser.add_argument('--out', default='04_cameras_out', help='folder for the PNG files, the video and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=3, suppress=True)
    size = (args.width, args.height)

    # 1. The scene: a plane, a light, three free bodies above the plane and two cameras of one resolution.
    scene = ns.Scene(dt=DT)
    scene.add_plane(rgba=(0.85, 0.85, 0.8, 1.0))
    scene.add_light('sun', direction=(0.4, 0.3, -1.0))
    scene.add_box((0.2, 0.2, 0.2), name='box', pos=(-0.3, 0.35, 0.35), rgba=(0.8, 0.3, 0.2, 1.0))
    sphere = scene.add_sphere(0.1, name='sphere', pos=SPHERE_START, rgba=(0.2, 0.5, 0.9, 1.0))
    tilt = (np.cos(np.pi / 8), np.sin(np.pi / 8), 0.0, 0.0)              # 45 degrees about x
    scene.add_capsule(0.06, 0.2, name='capsule', pos=(-0.3, -0.35, 0.5), quat=tilt, rgba=(0.3, 0.8, 0.3, 1.0))
    front = scene.add_camera('front', pos=(1.5, 0.0, 0.8), lookat=LOOKAT, resolution=size)
    orbit = scene.add_camera('orbit', pos=(ORBIT_RADIUS, 0.0, ORBIT_HEIGHT), lookat=LOOKAT, resolution=size)

    # 2. Build, then give every environment its own sphere position.
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    offsets = np.linspace(-SPHERE_SPREAD, SPHERE_SPREAD, args.nenv) if args.nenv > 1 else np.zeros(1)
    start = np.tile(SPHERE_START, (args.nenv, 1))
    start[:, 1] += offsets
    sphere.set_pos(start, zero_velocity=True)

    # 3. Stills of the front camera; refresh=True runs forward() so the images show the moved spheres.
    images = front.render(rgb=True, depth=True, segmentation=True, refresh=True)
    rgb, depth, segmentation = images['rgb'], images['depth'], images['segmentation']
    print('front images:', {key: (value.shape, str(value.dtype)) for key, value in images.items()})
    for env in range(min(2, args.nenv)):
        ns.write_png(out / f'front_rgb_env{env}.png', rgb[env])
        ns.write_png(out / f'front_depth_env{env}.png', depth_image(depth[env]))
        ns.write_png(out / f'front_seg_env{env}.png', segmentation_image(segmentation[env]))
    mean_rgb = rgb.reshape(args.nenv, -1, 3).mean(axis=1)
    hit_fraction = (depth > 0).reshape(args.nenv, -1).mean(axis=1)
    seen = sorted(int(geom) for geom in np.unique(segmentation[0]) if geom >= 0)
    names = {geom: sim.mjmodel.geom(geom).name for geom in seen}
    print('mean rgb per env:', mean_rgb)
    print('fraction of pixels that hit a geom, per env:', hit_fraction)
    print('geoms seen in env 0:', names)

    # 4. A video of environment 0 from the orbit camera, moved on its circle every step.
    orbit.start_recording(env=0)
    for step in range(args.steps):
        angle = 2.0 * np.pi * step / args.steps
        place = (LOOKAT[0] + ORBIT_RADIUS * np.cos(angle), LOOKAT[1] + ORBIT_RADIUS * np.sin(angle), ORBIT_HEIGHT)
        orbit.set_pose(pos=place, lookat=LOOKAT)
        sim.step()
        orbit.render(rgb=True, env_ids=[0], refresh=True)      # each render adds one frame to the recording
    video = orbit.stop_recording(out / 'orbit.mp4', fps=30)
    print(f'video: {video.name} ({args.steps} frames)')

    # 5. The summary.
    summary = dict(example='tutorials/04_cameras.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   width=args.width, height=args.height,
                   image_shapes={key: list(value.shape) for key, value in images.items()},
                   mean_rgb=mean_rgb.tolist(), hit_fraction=hit_fraction.tolist(),
                   geoms_seen_env0={str(geom): name for geom, name in names.items()},
                   sphere_height=sphere.get_pos()[:, 2].tolist(),
                   frames=args.steps, video=video.name)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
