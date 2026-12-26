"""A NumPy reference of the engine against MuJoCo, one segment at a time.

    python -m tests.support.mujoco_reference.compare --segment rne --models pendula,humanoid --dtype float64
    python -m tests.support.mujoco_reference.compare --segment step --models humanoid --dtype float32 --steps 10
    python -m tests.support.mujoco_reference.compare --segment rne --models pendula --dtype float64 --hidden --json

Run it from the root of the engine repository (the folder that contains neuron_sim/).
Exit code: 0 pass, 1 the answer is wrong, 2 something needed is missing (engine, segment, model, tolerance).
"""

from __future__ import annotations

import argparse
import json
import sys

from tests.support.mujoco_reference import mjref  # installs the MuJoCo guard before anything else is imported

from tests.support.mujoco_reference import adapters
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments as seglib


def parser(prog, doc):
    """The argument parser shared by the command-line comparisons: segment, models, nenv, seed and output form."""
    p = argparse.ArgumentParser(prog=prog, description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segment", required=True, help="segment name, one of segments.all_public_names()")
    p.add_argument("--models", required=True,
                   help="comma-separated short model names, see index.json of the shipped models")
    p.add_argument("--nenv", type=int, default=4,
                   help="number of environments (default 4; every environment has its own state)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", action="store_true",
                   help="run the held-out cases (needs the hidden/ folder beside the tolerance tables)")
    p.add_argument("--json", action="store_true", help="print one line of JSON only")
    p.add_argument("--verbose", action="store_true", help="print the fields that pass too")
    return p


def fail_missing(tool, args, msg):
    """Exit 2 with a clear message, in the format the caller asked for."""
    if getattr(args, "json", False):
        print(json.dumps({"tool": tool, "segment": getattr(args, "segment", None), "exit": 2, "ok": False,
                          "missing": msg}, ensure_ascii=False))
    else:
        print(f"missing (exit code 2): {msg}")
    return runner.EXIT_MISSING


def main(argv=None):
    """Command line: compare one segment of the engine's NumPy reference with MuJoCo and return the exit code."""
    p = parser("compare.py", __doc__)
    p.add_argument("--dtype", required=True, choices=("float64", "float32"))
    p.add_argument("--steps", type=int, default=1,
                   help=f"only with --segment step: number of free-running steps, 1 to {seglib.MAX_FREE_STEPS}")
    args = p.parse_args(argv)
    try:
        seglib.get(args.segment)
        models = [m for m in args.models.split(",") if m]
        for m in models:
            mjref.model_files(m, hidden=args.hidden)
        if args.nenv < 1:
            raise mjref.MissingPiece("--nenv must be at least 1.")
        tols = metrics.Tolerances.load()
        adapter = adapters.EngineAdapter()
    except mjref.MissingPiece as e:
        return fail_missing("compare", args, str(e))
    rep = runner.run_comparison(adapter, args.segment, models, args.dtype, tols=tols, nenv=args.nenv, seed=args.seed,
                          device="reference", hidden=args.hidden, steps=args.steps, tool="compare")
    rep.print(as_json=args.json, verbose=args.verbose)
    return rep.exit_code


if __name__ == "__main__":
    sys.exit(main())
