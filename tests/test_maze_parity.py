"""Maze parity: the Python port must reproduce the browser game's mazes exactly.

Ground truth comes from running the actual game TS through bun
(tests/dump_maze.ts). If this passes, a policy trained here navigates the
same walls a human sees at bootoshi.ai/backrooms for the same seed.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from backrooms_rl.maze import Maze

HERE = Path(__file__).parent

LEVEL_PARAMS = [
    (430, 0.55),  # lobby
    (520, 0.35),  # maintenance
    (380, 0.70),  # dark
]


def dump_js(seed: int, slab_count: int, pillar_chance: float) -> dict:
    out = subprocess.run(
        ["bun", str(HERE / "dump_maze.ts"), str(seed), str(slab_count), str(pillar_chance)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize("seed", [1234, 42, 999983, 2**31 - 1, 7])
@pytest.mark.parametrize("slabs,pillars", LEVEL_PARAMS)
def test_grid_parity(seed: int, slabs: int, pillars: float):
    js = dump_js(seed, slabs, pillars)
    py = Maze(seed, slab_count=slabs, pillar_chance=pillars)

    assert np.array_equal(py.grid, np.array(js["grid"], dtype=np.uint8)), (
        f"grid mismatch seed={seed} slabs={slabs} pillars={pillars}"
    )
    assert (py.spawn.x, py.spawn.z) == (js["spawn"]["x"], js["spawn"]["z"])
    assert (py.exit.x, py.exit.z) == (js["exit"]["x"], js["exit"]["z"]), (
        f"exit mismatch seed={seed}: py={py.exit} js={js['exit']}"
    )
    assert (py.exit_facing.x, py.exit_facing.z) == (js["exitFacing"]["x"], js["exitFacing"]["z"])
