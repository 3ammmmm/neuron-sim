"""Raster lighting: every step publishes an image lit by the scene's own lights; record it as a video.

The scene has a plane, a box, a sphere and a capsule falling onto it, a spot light and a directional
light, and one camera. ``ns.render.Options(lighting=True)`` makes every ``sim.step`` render the camera
and light the frame with the scene's lights (diffuse and specular, no shadows, no head light). The
results are batch fields: ``raster_rgb`` (linear float colours, not clipped, ``(nenv, ncam, height, width,
3)``), ``raster_depth``, ``raster_geomid`` and ``raster_normal``. ``camera.published(...)`` reads one
camera's part of them without rendering again, with the keys, types and shapes of ``camera.render()``:
``rgb`` is ``ns.to_rgb8`` of ``raster_rgb`` (clipped to 0..1, scaled to 0..255, rounded), ``segmentation``
the geom ids. The frame shows the poses at the start of the step.

Other render Options, one line each (see ``ns.render.Options``): ``shadows`` publishes hard shadows;
``texture`` publishes textured colours from given texture coordinates; ``poses`` publishes body and camera
poses for an outside renderer; ``terms`` adds frame effects such as fog, exposure or lens distortion;
``samples`` renders several positions per pixel and averages them; ``pathtrace`` keeps settings for
``sim.query("pathtrace")`` (see ``render/pathtrace_room.py``). ``camera.render()`` needs no Options: it
draws the camera on demand with one simple shade, the geom colour times ``0.3 + 0.7 * max(0, n . l)``, where
``l`` points towards the model's first light along that light's direction (the camera's axis in a model with
no light). It does not use the light's position, colour or kind, nor any other light.

What main() does:

1. Build the scene with the lighting Options; each environment places the sphere a little differently.
2. Run ``--steps`` steps. After each, read the published 8-bit frame of environment 0 with
   ``camera.published(env_ids=[0])`` and add it to ``lit.mp4`` with ``ns.VideoWriter`` (PNG frames in
   ``lit_frames/`` without ``imageio``).
3. Read the last published frame of every environment (``camera.published(segmentation=True)``) before
   rendering, since on trainium ``camera.render()`` writes its images into the same fields; write
   ``lit_env<e>.png`` for every environment with ``ns.write_png``, and ``camera_env<e>.png`` from
   ``camera.render()``.
4. Compare the two: the geom seen by each pixel is the same (same poses), while the colours differ,
   because the lit frame uses both lights of the scene and ``camera.render`` only the direction of the
   first one (the spot light). Print the largest byte difference and the share of pixels whose geom
   agrees.
5. Write ``summary.json``.

    python examples/render/raster_lighting.py
    python examples/render/raster_lighting.py --device simulator --nenv 8 --steps 60 --width 160 --height 120
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
SPREAD = 0.15              # m, the sphere's x offsets span [-SPREAD, SPREAD] over the environments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=30, help='simulation steps, one video frame each')
    parser.add_argument('--width', type=int, default=128, help='image width in pixels')
    parser.add_argument('--height', type=int, default=96, help='image height in pixels')
    parser.add_argument('--out', default='raster_lighting_out', help='folder for the video, images and summary')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Scene: ground, three falling shapes, two lights and a camera; the lit frame is published every step.
    scene = ns.Scene()
    scene.add_plane(rgba=(0.7, 0.7, 0.7, 1))
    scene.add_box((0.2, 0.2, 0.2), name='box', pos=(-0.3, 0.1, 0.3), rgba=(0.8, 0.3, 0.2, 1))
    sphere = scene.add_sphere(0.1, name='sphere', pos=(0.0, -0.2, 0.5), rgba=(0.2, 0.5, 0.8, 1))
    scene.add_capsule(0.06, 0.2, name='capsule', pos=(0.3, 0.15, 0.4), quat=(0.92, 0.38, 0.0, 0.0),
                      rgba=(0.3, 0.7, 0.3, 1))
    scene.add_light('spot', type='spot', pos=(0.4, -0.6, 1.6), direction=(-0.2, 0.4, -1.0),
                    diffuse=(0.9, 0.85, 0.7))
    scene.add_light('sun', type='directional', direction=(0.5, 0.3, -1.0), diffuse=(0.35, 0.35, 0.4))
    camera = scene.add_camera('front', pos=(1.4, -1.4, 1.0), lookat=(0.0, 0.0, 0.15),
                              resolution=(args.width, args.height))
    scene.add_options(ns.render.Options(lighting=True))
    sim = scene.build(nenv=args.nenv, device=args.device)
    offsets = np.linspace(-SPREAD, SPREAD, args.nenv) if args.nenv > 1 else np.zeros(1)
    sphere.set_pos(np.column_stack([offsets, np.full(args.nenv, -0.2), np.full(args.nenv, 0.5)]))

    # 2. Step and record the published lit frame of environment 0.
    video = ns.VideoWriter(out / 'lit.mp4', fps=30)
    for _ in range(args.steps):
        sim.step()
        video.add(camera.published(env_ids=[0])['rgb'][0])             # uint8, (H, W, 3)
    path = video.close()
    print(f'video of environment 0: {path.name} ({video.count} frames)')

    # 3. The last published frame of every environment, then the on-demand image of the same poses. The
    #    published fields are read first: on trainium camera.render writes its images into them.
    published = camera.published(rgb=True, segmentation=True)
    lit = published['rgb']                                              # uint8, (nenv, H, W, 3)
    lit_ids = np.asarray(published['segmentation'])
    plain = camera.render(rgb=True, segmentation=True)
    for env in range(args.nenv):
        ns.write_png(out / f'lit_env{env}.png', lit[env])
        ns.write_png(out / f'camera_env{env}.png', plain['rgb'][env])

    # 4. Same geometry, different light.
    difference = np.abs(lit.astype(np.int16) - plain['rgb'].astype(np.int16))
    largest = difference.reshape(args.nenv, -1).max(axis=1)
    agree = (lit_ids == plain['segmentation']).reshape(args.nenv, -1).mean(axis=1)
    mean_lit = lit.reshape(args.nenv, -1).mean(axis=1)
    mean_plain = plain['rgb'].reshape(args.nenv, -1).mean(axis=1)
    for env in range(args.nenv):
        print(f'environment {env}: largest byte difference {int(largest[env])}, geom ids agree on '
              f'{100 * agree[env]:.1f}% of pixels, mean byte lit {mean_lit[env]:.1f} / camera.render '
              f'{mean_plain[env]:.1f}')

    # 5. Summary.
    summary = dict(
        example='render/raster_lighting.py', device=args.device, nenv=args.nenv, steps=args.steps,
        width=args.width, height=args.height, video=path.name, frames=video.count,
        largest_byte_difference=[int(value) for value in largest],
        geomid_agreement=[float(value) for value in agree],
        mean_byte_lit=[float(value) for value in mean_lit], mean_byte_camera=[float(value) for value in mean_plain],
        sphere_height=[float(value) for value in sphere.get_pos()[:, 2]],
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
