"""Speed benchmark of the engine and a CPU MuJoCo baseline on the same scenes.

Run from the repository root:

    python -m tools.bench.bench --device reference --output results/reference.json
    python -m tools.bench.mujoco_baseline --output results/cpu.json

``scenes`` holds the scene table both scripts share, ``harness`` the timing protocol and the JSON output.
See ``README.md`` in this folder for the protocol and the report fields.
"""
