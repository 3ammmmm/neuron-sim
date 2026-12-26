"""Time the path tracer through the public interface, save its images, and write a JSON report.

Run from the repository root:

    python -m tools.release_run.pathtrace_timing --device cpu --spp 1,4 --nenv 1 --output results/pathtrace-cpu.json
    python -m tools.release_run.pathtrace_timing --device trainium --resident both --spp 1,4,16 --nenv 1,8 \\
        --images results/pathtrace-images --output results/pathtrace-trainium.json

For every scene, environment count, resident choice and samples per pixel it builds a simulation with
``ns.render.Options(pathtrace=ns.render.PathTrace(spp=..., bounces=..., resident=...))`` (timed as
``build_s``), computes the poses (``sim.forward()``), renders every camera of every environment once with
``sim.query('pathtrace')`` (``first_frame_s``: on simulator and trainium it includes compiling and loading the
kernels) and then ``--frames`` more times (``frame_s``). The query returns host arrays, so each call has
finished when it returns.

The cpu device gives the same image with or without the resident path state, so ``resident`` is always off
there and the report says so in ``notes``.

A run that fails is recorded as ``{"scene", "device", "nenv", "spp", "resident", "error"}`` and the next run
goes on. The report is written after every run, so a stopped measurement keeps what it measured. The exit
status is 0 when every run succeeded and 1 otherwise.
"""

import argparse
import time
from pathlib import Path

import numpy as np

import neuron_sim as ns
from tools.bench import harness

__all__ = ["DEFAULT_SCENE", "DEVICES", "RESIDENT", "build_parser", "image_name", "main", "parse_args",
           "resident_choices", "run_one", "samples_per_s"]

DEVICES = ("cpu", "simulator", "trainium")
RESIDENT = ("off", "on", "both")
DEFAULT_SCENE = Path(__file__).resolve().parents[2] / "examples" / "assets" / "pathtrace_room.xml"
CPU_RESIDENT_NOTE = "resident is off on cpu: the cpu device gives the same image either way"


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.release_run.pathtrace_timing",
        description="Time the path tracer on one or more scenes and write a JSON report.")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="where the path tracer runs (default: cpu)")
    parser.add_argument("--scene", action="append", default=None, metavar="PATH",
                        help="an MJCF file to render; repeat for several (default: examples/assets/pathtrace_room.xml)")
    parser.add_argument("--nenv", type=harness.argument_type(harness.parse_counts), default="1,8",
                        help="comma list of environment counts (default: 1,8)")
    parser.add_argument("--spp", type=harness.argument_type(harness.parse_counts), default="1,4,16",
                        help="comma list of samples per pixel (default: 1,4,16)")
    parser.add_argument("--bounces", type=harness.integer_type(0), default=2,
                        help="most scattering events per path (default: 2)")
    parser.add_argument("--resident", choices=RESIDENT, default="both",
                        help="keep the path state on the device: off, on or both (default: both; always off on cpu)")
    parser.add_argument("--frames", type=harness.integer_type(1), default=3,
                        help="renders timed after the first one (default: 3)")
    parser.add_argument("--images", default=None, metavar="DIR",
                        help="write the sRGB image of environment 0 of every camera of the last render here")
    parser.add_argument("--output", required=True, metavar="FILE.json", help="where to write the JSON report")
    return parser


def parse_args(argv=None):
    """Parse the command line (``argv`` defaults to ``sys.argv[1:]``); fill in the default scene."""
    args = build_parser().parse_args(argv)
    if not args.scene:
        args.scene = [str(DEFAULT_SCENE)]
    return args


def resident_choices(text, device):
    """The ``resident`` values to run for ``--resident text`` on ``device``: a list of bools.

    ``off`` gives ``[False]``, ``on`` gives ``[True]`` and ``both`` gives ``[False, True]``. On ``cpu`` it is
    always ``[False]``. Raises ValueError for any other text.
    """
    if text not in RESIDENT:
        raise ValueError(f"resident must be one of {', '.join(RESIDENT)}, not {text!r}")
    if device == "cpu":
        return [False]
    return {"off": [False], "on": [True], "both": [False, True]}[text]


def samples_per_s(nenv, cameras, height, width, spp, seconds):
    """Path samples per second: ``nenv * cameras * height * width * spp / seconds``; None unless ``seconds > 0``."""
    if seconds is None or not seconds > 0:
        return None
    return nenv * cameras * height * width * spp / seconds


def image_name(scene, device, nenv, spp, resident, camera):
    """File name of one saved image: ``<scene stem>-<device>-n<nenv>-spp<spp>-<on|off>-cam<camera>.png``."""
    return f"{Path(scene).stem}-{device}-n{nenv}-spp{spp}-{'on' if resident else 'off'}-cam{camera}.png"


def run_one(make_sim, scene, device, nenv, spp, bounces, resident, frames, images=None):
    """Time one path traced configuration and return its record; a failure becomes an error record.

    ``make_sim`` builds the simulation (``ns.Sim`` in the script; a test passes a fake) and is called as
    ``make_sim(scene, nenv=nenv, device=device, options=(ns.render.Options(pathtrace=...),))``. ``frames`` is
    the number of renders timed after the first one. With ``images`` (a folder) the sRGB image of environment
    0 of every camera of the last render is written there with ``ns.write_png``.
    """
    notes = []
    if device == "cpu" and resident:
        resident = False
        notes.append(CPU_RESIDENT_NOTE)
    try:
        settings = ns.render.PathTrace(spp=spp, bounces=bounces, resident=resident)
        options = (ns.render.Options(pathtrace=settings),)
        start = time.perf_counter()
        sim = make_sim(str(scene), nenv=nenv, device=device, options=options)
        build_s = time.perf_counter() - start
        sim.forward()

        start = time.perf_counter()
        result = sim.query("pathtrace")
        first_frame_s = time.perf_counter() - start
        frame_s = []
        for _ in range(frames):
            start = time.perf_counter()
            result = sim.query("pathtrace")
            frame_s.append(time.perf_counter() - start)

        linear = np.asarray(result["linear"])
        srgb = np.asarray(result["srgb"])
        if linear.ndim != 5 or linear.shape[-1] != 3:
            raise ValueError(f"pathtrace returned 'linear' of shape {linear.shape}, expected (nenv, ncam, H, W, 3)")
        _, cameras, height, width, _ = linear.shape
        mean_frame_s = sum(frame_s) / len(frame_s) if frame_s else first_frame_s
        written = []
        if images is not None:
            folder = Path(images)
            folder.mkdir(parents=True, exist_ok=True)
            for camera in range(srgb.shape[1]):
                name = image_name(scene, device, nenv, spp, resident, camera)
                ns.write_png(folder / name, srgb[0, camera])
                written.append(name)
        return {
            "scene": Path(scene).name,
            "device": device,
            "nenv": nenv,
            "spp": spp,
            "bounces": bounces,
            "resident": resident,
            "cameras": int(cameras),
            "height": int(height),
            "width": int(width),
            "build_s": build_s,
            "first_frame_s": first_frame_s,
            "frames": len(frame_s),
            "frame_s": frame_s,
            "mean_frame_s": mean_frame_s,
            "min_frame_s": min(frame_s) if frame_s else first_frame_s,
            "samples_per_s": samples_per_s(nenv, int(cameras), int(height), int(width), spp, mean_frame_s),
            "finite": bool(np.all(np.isfinite(linear))),
            "mean_linear_radiance": float(np.mean(linear, dtype=np.float64)),
            "images": written,
            "notes": notes,
        }
    except Exception as error:  # noqa: BLE001 - one failed run must not stop the others
        return {"scene": Path(scene).name, "device": device, "nenv": nenv, "spp": spp, "resident": resident,
                "error": harness.failure(error)}


def _line(record):
    head = (f"{record['scene']:<24} {record['device']:<9} nenv={record['nenv']:>4} spp={record['spp']:>3} "
            f"resident={'on' if record['resident'] else 'off':<3}")
    if "error" in record:
        return f"{head}  error: {record['error']}"
    rate = record["samples_per_s"]
    rate = "n/a" if rate is None else f"{rate:,.0f}"
    return (f"{head}  build {record['build_s']:.2f} s  first frame {record['first_frame_s']:.2f} s  "
            f"frame {record['mean_frame_s']:.3f} s  {rate} samples/s")


def main(argv=None, make_sim=None):
    """Run every configuration; return 1 when any run failed, else 0. ``make_sim`` defaults to ``ns.Sim``."""
    args = parse_args(argv)
    make_sim = ns.Sim if make_sim is None else make_sim
    residents = resident_choices(args.resident, args.device)
    report = {"schema": 1, "kind": "pathtrace_timing", "environment": harness.environment(), "arguments": vars(args),
              "notes": [], "runs": []}
    if args.device == "cpu" and args.resident != "off":
        report["notes"].append(f"--resident {args.resident}: {CPU_RESIDENT_NOTE}")
    failed = False
    for scene in args.scene:
        for nenv in args.nenv:
            for resident in residents:
                for spp in args.spp:
                    record = run_one(make_sim, scene, args.device, nenv, spp, args.bounces, resident, args.frames,
                                     args.images)
                    failed = failed or "error" in record
                    report["runs"].append(record)
                    print(_line(record), flush=True)
                    harness.write_report(args.output, report)
    harness.write_report(args.output, report)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
